from collections.abc import Sequence
from typing import (
    Any,
    NamedTuple,
    Protocol,
    Self,
    TypeVar,
    runtime_checkable,
)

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
    serde and must store `message_id` as given, so readers can find messages
    without decoding values.

    `message_id` must be the message's stable id, a non-empty string. `seq` is
    only a slot in one transcript; `message_id` follows the message across
    transcripts. A writer that rewrites or forks must copy each entry it keeps
    with the `message_id` it has in the parent, edited or not. Savers need not
    check this.

    `search_text` is the entry's text for thread search, or `None` to leave it
    out. A saver that offers search stores it as given, so search never decodes
    values; other savers may drop it.
    """

    seq: int
    message_id: str
    value: Any
    search_text: str | None = None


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
      namespace, and the parent checkpoint must point at it with a head of at
      least `fork_seq`, so a fork shares only entries its history holds.
    - Only a channel in `new_versions` may carry entries, and one put writes each
      transcript at most once.
    - A pointer on a channel not in `new_versions` carries a stored value
      forward: it must name a stored transcript with entries through `head`, and
      needs nothing from the parent checkpoint.
    - A put whose checkpoint id is already stored is a replay: its pointers must
      equal the stored ones, else `ValueError`, and its entries must be stored
      with the same `message_id`, else `TranscriptConflictError`.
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

    `transcript_id` is the transcript that was read, even where its entries come
    from an ancestor, so a writer that loads it can keep appending to it.

    Reading a head past the stored entries raises `ValueError`.

    `has_later_entries` is true when the transcript holds an entry of its own
    above the requested head. A writer that loaded such a head must fork on its
    first write instead of appending.
    """

    transcript_id: str
    entries: list[_TranscriptEntry]
    has_later_entries: bool


Value = TypeVar("Value", covariant=True)
Update = TypeVar("Update", contravariant=True)
C = TypeVar("C")


class ChannelProtocol(Protocol[Value, Update, C]):
    """Protocol for channel state management in the checkpoint system.

    Mirrors `langgraph.channels.base.BaseChannel`. Channels hold the state
    values that are persisted in checkpoints and updated during graph execution.
    """

    @property
    def ValueType(self) -> Any:
        """The type of the value stored in the channel."""
        ...

    @property
    def UpdateType(self) -> Any:
        """The type of the update accepted by the channel."""
        ...

    def checkpoint(self) -> C | None:
        """Return the channel's current state for serialization into a checkpoint."""
        ...

    def from_checkpoint(self, checkpoint: C | None) -> Self:
        """Restore the channel from a previously saved checkpoint value.

        Args:
            checkpoint: The serialized state returned by a prior `checkpoint()` call,
                or `None` if no prior state exists.

        Returns:
            A new channel instance initialized from the given checkpoint.
        """
        ...

    def update(self, values: Sequence[Update]) -> bool:
        """Apply a sequence of updates to the channel.

        Args:
            values: The updates to apply to the channel's current value.

        Returns:
            True if the channel's value was modified, False otherwise.
        """
        ...

    def get(self) -> Value:
        """Return the current value of the channel."""
        ...

    def consume(self) -> bool:
        """Consume the channel's current value, resetting it to its empty state.

        Returns:
            True if the channel held a value that was consumed, False if it was
            already empty.
        """
        ...


@runtime_checkable
class SendProtocol(Protocol):
    """Protocol for sending messages to specific graph nodes.

    Mirrors `langgraph.constants.Send`. Used to route data to a named node
    during graph execution.
    """

    node: str
    """The name of the target node."""

    arg: Any
    """The data payload to send to the node."""

    def __hash__(self) -> int: ...

    def __repr__(self) -> str: ...

    def __eq__(self, value: object) -> bool: ...
