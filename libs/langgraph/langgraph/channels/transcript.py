from __future__ import annotations

import operator
import uuid
from collections.abc import Callable, Sequence
from copy import deepcopy
from typing import Any, Self

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.serde.types import (
    _DeltaSnapshot,
    _Transcript,
    _TranscriptEntry,
    _TranscriptRef,
    _TranscriptWrite,
)

from langgraph._internal._typing import MISSING
from langgraph.channels.base import BaseChannel
from langgraph.channels.binop import _get_overwrite
from langgraph.errors import (
    ErrorCode,
    InvalidUpdateError,
    create_error_message,
)

__all__ = ("TranscriptChannel",)


def _message_text(m: Any) -> str | None:
    """A human or AI message's text, the default `search_text`."""
    if isinstance(m, (HumanMessage, AIMessage)):
        return m.text or None
    return None


def _is_lambda(fn: object) -> bool:
    return getattr(fn, "__name__", None) == "<lambda>"


class TranscriptChannel(BaseChannel[list, Any, Any]):
    """Message list stored as an append-only transcript.

    !!! warning "Beta"

        `TranscriptChannel` is in beta and its API may change in future
        releases. It needs a checkpointer that implements `get_transcript`.

    Nodes see the same list as with `add_messages`: updates go through the
    `add_messages` reducer, and `Overwrite` replaces the list. The checkpoint
    keeps only a pointer `(transcript_id, head)`, and each message is written
    once, as one entry of the transcript:

        _TranscriptEntry(seq, message_id, value, search_text)

    - `seq` is the message's 1-based position in the list, so entries `1..head`
      are the list at that checkpoint.
    - `message_id` is the message's `id`. `add_messages` gives an id to a message
      written without one. A message that reaches the list without a non-empty
      string id, which only `Overwrite` allows, raises `InvalidUpdateError`.
    - `value` is the message as it was last written or loaded.
    - `search_text` is `search_text(value)`: by default a human or AI message's
      text, else `None`. Pass a function to choose what thread search matches,
      such as only the messages a user sees, or `None` to search nothing.

    Entries up to the head of the checkpoint the channel was loaded from, or last
    handed to `put` (see `after_put`), are stored. After each update the channel
    compares the new list with its entries by position, and at the first
    difference, index `k`:

    - No difference: nothing new is stored, but the write still makes a new
      version, as with `add_messages`.
    - `k` at or past the stored head: nothing stored changes, so the next
      checkpoint appends the entries past the stored head to the same
      transcript. Appends, and edits of messages added since the last save,
      land here.
    - `k` below the stored head: a new transcript forks off the stored one,
      sharing its first `k` entries, and the rest of the list is copied into it
      with the same `message_id`s. An edit, a `RemoveMessage`,
      `REMOVE_ALL_MESSAGES` or an `Overwrite` that changes stored messages forks.
    - The stored head has later entries (`has_later_entries`): an append forks
      too, at the stored head.

    Only writes reach the transcript. A list or message changed in place must be
    written back, as itself or as a copy. The channel keeps a deep copy of each
    message as it was last written or loaded, and a message written back counts
    as changed when it differs from that copy, including inside a field's value
    such as `tool_calls`, or when comparing them fails, as with a NumPy array in
    a field. Entries hold the copies, so a change made in place before a
    background `put` serializes them does not reach the transcript.

    A thread whose checkpoint holds a plain list, or a `DeltaChannel` snapshot,
    keeps behaving like `add_messages` for its whole life and never writes a
    transcript.

    Runs that overlap on one thread each keep their own messages. When two runs
    load the same messages and both append to them, the run whose save comes
    second moves its appends to a new transcript forked off the shared one, as
    an edit does, and goes on. Both runs finish, the thread's latest checkpoint
    is the last one either run made, and the other run's messages stay in the
    history, as with `add_messages`. `update_state` and `bulk_update_state` fork
    the same way when their save comes second.
    """

    __slots__ = (
        "_value",
        "_log",
        "_copies",
        "_plain",
        "_transcript_id",
        "_saved_id",
        "_base",
        "_has_later_entries",
        "_search_text",
    )

    _value: list[Any]
    _log: list[Any]
    _copies: dict[int, tuple[Any, Any]]
    _plain: bool
    _transcript_id: str | None
    _saved_id: str | None
    _base: int
    _has_later_entries: bool
    _search_text: Callable[[Any], str | None] | None

    def __init__(
        self,
        typ: Any,
        *,
        search_text: Callable[[Any], str | None] | None = _message_text,
    ) -> None:
        super().__init__(typ)
        self._search_text = search_text
        self._value = []
        # Nodes get `_value` and may change it in place; `_log` is the list as
        # last written, which is what the transcript stores.
        self._log = []
        # Keyed by `id(message)` for each message in `_log`: the message, which
        # keeps that id from being reused, and a deep copy of it as last written
        # or loaded. Nodes may change the message itself in place, even before a
        # background `put` serializes it, so a written message is compared with
        # the copy and `checkpoint` emits the copy.
        self._copies = {}
        self._plain = False
        self._transcript_id = None
        self._saved_id = None
        # Entries `1.._base` of `_log` are stored: in `_transcript_id`, or in
        # `_saved_id` when the channel has forked since the last save.
        self._base = 0
        self._has_later_entries = False

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TranscriptChannel):
            return False
        a, b = self._search_text, other._search_text
        # An inline lambda is a new object each time a subclass or forward
        # reference re-evaluates the annotation, so two lambdas match.
        if _is_lambda(a) and _is_lambda(b):
            return True
        return a == b

    @property
    def ValueType(self) -> Any:
        return self.typ

    @property
    def UpdateType(self) -> Any:
        return self.typ

    def copy(self) -> Self:
        new = self.__class__(self.typ, search_text=self._search_text)
        new.key = self.key
        new._value = self._value
        new._log = self._log
        new._copies = self._copies.copy()
        new._plain = self._plain
        new._transcript_id = self._transcript_id
        new._saved_id = self._saved_id
        new._base = self._base
        new._has_later_entries = self._has_later_entries
        return new

    def from_checkpoint(self, checkpoint: Any) -> Self:
        """Restore from `MISSING`, a plain list, a `DeltaChannel` snapshot, or the
        `_Transcript` the saver's `get_transcript` returned for the checkpoint's
        pointer.
        """
        new = self.__class__(self.typ, search_text=self._search_text)
        new.key = self.key
        if isinstance(checkpoint, _DeltaSnapshot):
            checkpoint = checkpoint.value
        if checkpoint is MISSING:
            return new
        if isinstance(checkpoint, list):
            new._plain = True
            new._value = checkpoint
            return new
        if isinstance(checkpoint, _TranscriptRef):
            raise TypeError(
                f"Channel '{self.key}' holds a transcript pointer; restore it from "
                "the saver's get_transcript result"
            )
        if not isinstance(checkpoint, _Transcript):
            raise TypeError(
                f"Channel '{self.key}' cannot restore from {type(checkpoint).__name__}"
            )
        new._value = [e.value for e in checkpoint.entries]
        new._log = list(new._value)
        new._copies = {id(m): (m, deepcopy(m)) for m in new._log}
        new._transcript_id = new._saved_id = checkpoint.transcript_id
        new._base = len(checkpoint.entries)
        new._has_later_entries = checkpoint.has_later_entries
        return new

    def update(self, values: Sequence[Any]) -> bool:
        if not values:
            return False
        new = _reduce(self._value if self._plain else self._log, values)
        if self._plain:
            self._value = new
            return True
        if not new and self._transcript_id is None:
            # Still empty with nothing stored: no version, so a load has no
            # history to replay.
            return False
        if not isinstance(new, list):
            raise InvalidUpdateError(
                f"Channel '{self.key}' needs a list of messages, got "
                f"{type(new).__name__}"
            )
        written = _written(values)
        k, resent = self._first_change(new)
        edited = self._first_changed_in_place(written)
        if edited is not None and (k is None or edited < k):
            k = edited
        if k is None:
            if resent:
                self._record(new, len(new), resent, written)
            self._value = new
            return True
        for m in new[k:]:
            if not (isinstance(mid := getattr(m, "id", None), str) and mid):
                raise InvalidUpdateError(
                    f"Channel '{self.key}' needs a non-empty string id on every "
                    f"message, got {m!r}"
                )
        if k < self._base or (
            self._has_later_entries and self._transcript_id == self._saved_id
        ):
            self._transcript_id = str(uuid.uuid4())
            self._base = min(k, self._base)
        elif self._transcript_id is None:
            self._transcript_id = str(uuid.uuid4())
        self._record(new, k, resent, written)
        self._value = new
        return True

    def get(self) -> list[Any]:
        return self._value

    def is_available(self) -> bool:
        return True

    def checkpoint(self) -> Any:
        """The plain list for a plain thread, else the `_TranscriptWrite` adding
        every entry its transcript does not hold yet.
        """
        if self._plain:
            return self._value
        if self._transcript_id is None:
            return MISSING
        forked = self._saved_id is not None and self._transcript_id != self._saved_id
        return _TranscriptWrite(
            transcript_id=self._transcript_id,
            base=self._base,
            head=len(self._log),
            entries=[
                _TranscriptEntry(
                    seq, m.id, m, self._search_text(m) if self._search_text else None
                )
                for seq, m in enumerate(
                    map(self._recorded, self._log[self._base :]), self._base + 1
                )
            ],
            parent_transcript_id=self._saved_id if forked else None,
            fork_seq=self._base if forked else None,
        )

    def after_put(self, ref: _TranscriptRef) -> None:
        """Record that the checkpoint holding `ref` was handed to the saver's `put`.

        Entries up to `ref.head` then count as stored: later checkpoints carry
        only the entries added after them, and a change to a stored entry forks.
        Call it before the next `update`, without waiting for `put` to return;
        the next checkpoint's parent is this one either way.

        Raises:
            ValueError: If `ref` is not the pointer `checkpoint()` gives now.
        """
        if ref != (self._transcript_id, len(self._log)):
            raise ValueError(
                f"Channel '{self.key}' points at {self._transcript_id!r} through "
                f"{len(self._log)}, not at {ref}"
            )
        if ref.transcript_id != self._saved_id:
            self._has_later_entries = False
        self._saved_id = ref.transcript_id
        self._base = ref.head

    def _record(
        self,
        new: list[Any],
        k: int,
        resent: list[tuple[int, Any, Any]],
        written: dict[int, Any],
    ) -> None:
        """Make `new` the list as last written, with its changes from `k` on."""
        copies = {}
        dropped = self._log[k:]
        # A message before `k` that replaced an equal one takes over its copy, so
        # `_log` holds the objects nodes see, and a change made to one in place
        # later is not mistaken for a write.
        for i, replaced, m in resent:
            if i < k:
                copies[id(m)] = (m, self._recorded(replaced))
                dropped.append(replaced)
        for m in new[k:]:
            recorded = self._copies.get(id(m))
            # A message carried past `k` without being written keeps its copy, so
            # a change made to it in place stays out of the transcript.
            if recorded is None or id(m) in written:
                recorded = (m, deepcopy(m))
            copies[id(m)] = recorded
        for m in dropped:
            self._copies.pop(id(m), None)
        self._copies.update(copies)
        self._log = list(new)

    def _first_change(
        self, new: list[Any]
    ) -> tuple[int | None, list[tuple[int, Any, Any]]]:
        """Index of the first position where `new` differs from `_log`, or `None`,
        and each `(index, old, new)` before it where `new` is an equal copy.
        """
        old = self._log
        resent = []
        # `add_messages` keeps the old message objects it does not replace, so an
        # identity check settles the common append case without comparing content.
        if not all(map(operator.is_, old, new)):
            for i, (a, b) in enumerate(zip(old, new)):
                if a is not b:
                    if self._differs(a, b):
                        return i, resent
                    resent.append((i, a, b))
        if len(old) == len(new):
            return None, resent
        return min(len(old), len(new)), resent

    def _first_changed_in_place(self, written: dict[int, Any]) -> int | None:
        """Position of the first entry whose message was written back changed
        since it was last written or loaded, or `None`.
        """
        changed = {
            i for i, m in written.items() if i in self._copies and self._differs(m, m)
        }
        if not changed:
            return None
        return next((i for i, m in enumerate(self._log) if id(m) in changed), None)

    def _recorded(self, m: Any) -> Any:
        """`m` as it was last written or loaded."""
        recorded = self._copies.get(id(m))
        # Missing only for a message listed twice that lost one of its positions.
        return m if recorded is None else recorded[1]

    def _differs(self, old: Any, new: Any) -> bool:
        """Whether `new` differs from `old` as it was last written or loaded."""
        before = self._recorded(old)
        if before.id != getattr(new, "id", None):
            return True
        try:
            return before != new
        except Exception:
            # A field whose `==` gives no single bool, such as a NumPy array,
            # makes a message incomparable with its copy. Storing the message
            # again is safe, since it was written; failing the step is not.
            return True


def _written(values: Sequence[Any]) -> dict[int, Any]:
    """The objects one step's writes hold, by `id`."""
    written = {}
    for value in values:
        is_overwrite, overwrite = _get_overwrite(value)
        if is_overwrite:
            value = overwrite
        for m in value if isinstance(value, list) else (value,):
            written[id(m)] = m
    return written


def _reduce(value: Any, values: Sequence[Any]) -> Any:
    """Apply one step's writes the way `BinaryOperatorAggregate(add_messages)` does."""
    # Imported here so this module does not import the graph and Pregel
    # modules, which import channels.
    from langgraph.graph.message import add_messages

    seen_overwrite = False
    for v in values:
        is_overwrite, overwrite = _get_overwrite(v)
        if is_overwrite:
            if seen_overwrite:
                msg = create_error_message(
                    message="Can receive only one Overwrite value per super-step.",
                    error_code=ErrorCode.INVALID_CONCURRENT_GRAPH_UPDATE,
                )
                raise InvalidUpdateError(msg)
            value = overwrite
            seen_overwrite = True
        elif not seen_overwrite:
            value = add_messages(value, v)
    return value
