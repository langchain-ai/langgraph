from collections.abc import Sequence
from typing import (
    Any,
    NamedTuple,
    Protocol,
    TypeVar,
    runtime_checkable,
)

from typing_extensions import Self

ERROR = "__error__"
SCHEDULED = "__scheduled__"
INTERRUPT = "__interrupt__"
RESUME = "__resume__"
TASKS = "__pregel_tasks"


class _DeltaSnapshot(NamedTuple):
    """Snapshot blob for a DeltaChannel with finite snapshot_frequency.

    Stored in checkpoint_blobs via the `EXT_DELTA_SNAPSHOT` msgpack ext code.
    The ancestor walk in `BaseCheckpointSaver.get_delta_channel_history` terminates
    when it encounters this type (any non-empty channel_values entry stops
    the walk for that channel).

    `from_checkpoint` reconstructs the channel value directly from `.value`
    without replaying writes — the snapshot IS the accumulated state.
    """

    value: Any


class _TranscriptEntry(NamedTuple):
    """One immutable entry of a transcript.

    The writer must assign `seq`. The saver must serialize `value` with its own
    serde and must store `message_id` and `run_id` as given, so readers can find
    messages and the runs that wrote them without decoding values.

    - `message_id` must be the message's stable id, a non-empty string. `seq` is
      only a slot in one transcript; `message_id` follows the message across
      transcripts.
    - `run_id` must be the run whose part of the conversation the entry is, a
      non-empty string, or `None` for an entry outside any run. It must be the
      run that appended the entry (`config["run_id"]`), except that an entry
      inserted ahead of existing entries must take the `run_id` of the entry
      before it, and a copy made by a rewrite or fork keeps its parent's (below).
    - Ignoring entries without a `run_id`, each run's entries must sit together
      in seq order: a `run_id` must not reappear after another run's entries.
      The saver must raise `ValueError` if it does. A turn starts at the lowest
      seq of the run that started it.

    A writer that rewrites or forks must copy each entry it keeps with the
    `message_id` and `run_id` it has in the parent, edited or not, so a message
    stays in the run it came from. Savers need not check this.
    """

    seq: int
    message_id: str
    run_id: str | None
    value: Any


class _TranscriptRef(NamedTuple):
    """Pointer to a transcript, stored as the checkpoint's value for a channel."""

    transcript_id: str
    head: int


class _TranscriptWrite(NamedTuple):
    """What a channel hands `put` for a transcript.

    The saver stores `entries` in the checkpoint's transaction and keeps
    `_TranscriptRef(transcript_id, head)` as the channel's value. A write carries
    exactly the entries its checkpoint adds:

    - The writer must state `base`, the head it appends after. For a transcript
      the put creates, it must be `fork_seq`, or 0 without a parent. Otherwise it
      must equal the head of the parent checkpoint's pointer to this transcript;
      a transcript the parent checkpoint does not point at can only be created.
    - `entries` have seqs `base + 1` through `head`, in order, with no gaps. A
      write with no entries has `head == base`.
    - An entry at a seq the transcript already holds raises
      `TranscriptConflictError`, whatever its content.
    - `parent_transcript_id` and `fork_seq` are set together, on the write that
      creates a fork. Later writes may omit them; if given, they must match. The
      parent must already be stored, before this put, in the same thread and
      namespace with entries through `fork_seq`.
    - Only a channel in `new_versions` may carry entries, and one put writes each
      transcript at most once.
    - A pointer on a channel not in `new_versions` carries a stored value
      forward: it must name a stored transcript with entries through `head`, and
      needs nothing from the parent checkpoint.
    - A put whose checkpoint id is already stored is a replay: its pointers must
      equal the stored ones, else `ValueError`, and its entries must be stored
      with the same `message_id` and `run_id`, else `TranscriptConflictError`.
      Their values are not compared, and nothing is stored. A retry resends the
      same put, with the same checkpoint id.

    Breaking any other rule raises `ValueError`. A rejected put stores nothing.
    A bare `_TranscriptRef` in a checkpoint is checked as a write with no entries.
    """

    transcript_id: str
    base: int
    head: int
    entries: Sequence[_TranscriptEntry] = ()
    parent_transcript_id: str | None = None
    fork_seq: int | None = None


class _Transcript(NamedTuple):
    """Entries `1..head` of a transcript, with ancestors' shared prefixes resolved.

    Reading a head past the stored entries raises `ValueError`.

    `has_later_entries` is true when the transcript holds an entry of its own
    above the requested head. A writer that loaded such a head must fork on its
    first write instead of appending.
    """

    entries: list[_TranscriptEntry]
    has_later_entries: bool


Value = TypeVar("Value", covariant=True)
Update = TypeVar("Update", contravariant=True)
C = TypeVar("C")


class ChannelProtocol(Protocol[Value, Update, C]):
    # Mirrors langgraph.channels.base.BaseChannel
    @property
    def ValueType(self) -> Any: ...

    @property
    def UpdateType(self) -> Any: ...

    def checkpoint(self) -> C | None: ...

    def from_checkpoint(self, checkpoint: C | None) -> Self: ...

    def update(self, values: Sequence[Update]) -> bool: ...

    def get(self) -> Value: ...

    def consume(self) -> bool: ...


@runtime_checkable
class SendProtocol(Protocol):
    # Mirrors langgraph.constants.Send
    node: str
    arg: Any

    def __hash__(self) -> int: ...

    def __repr__(self) -> str: ...

    def __eq__(self, value: object) -> bool: ...
