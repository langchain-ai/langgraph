from __future__ import annotations

import copy
import logging
import operator
import threading
import uuid
from collections import OrderedDict
from collections.abc import (
    AsyncIterator,
    Callable,
    Iterable,
    Iterator,
    Mapping,
    MutableSequence,
    Sequence,
)
from dataclasses import fields, is_dataclass
from functools import cache, partial
from typing import (
    Any,
    TypeGuard,
    TypeVar,
    cast,
)
from uuid import UUID, uuid4

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AnyMessage, BaseMessage, RemoveMessage, ToolMessage
from langchain_core.messages.utils import convert_to_messages
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, LLMResult
from pydantic import BaseModel

from langgraph._internal._config import filter_to_user_tags
from langgraph._internal._constants import NS_SEP, OVERWRITE, PUSH, ROOT
from langgraph.channels.base import BaseChannel
from langgraph.channels.binop import BinaryOperatorAggregate, _get_overwrite
from langgraph.channels.delta import DeltaChannel
from langgraph.constants import START, TAG_HIDDEN, TAG_NOSTREAM
from langgraph.pregel.protocol import StreamChunk
from langgraph.types import Command, Overwrite

logger = logging.getLogger(__name__)

try:
    from langchain_core.tracers._streaming import _StreamingCallbackHandler
except ImportError:
    _StreamingCallbackHandler = object  # type: ignore

try:
    from langchain_core.tracers._streaming import _V2StreamingCallbackHandler
except ImportError:
    _V2StreamingCallbackHandler = object  # type: ignore

try:
    from langgraph.channels.transcript import TranscriptChannel
except ImportError:
    # The `langgraph-checkpoint>=4.3.0` floor predates transcript storage, and
    # without it no graph can have the channel.
    class TranscriptChannel:
        pass


T = TypeVar("T")
Meta = tuple[tuple[str, ...], dict[str, Any]]
_MAX_SUBGRAPH_SCANNED = 32


def _state_items(obj: object) -> Iterable[tuple[str, object]]:
    if isinstance(obj, dict):
        return obj.items()
    elif isinstance(obj, BaseModel):
        return [(k, getattr(obj, k)) for k in type(obj).model_fields]
    elif is_dataclass(obj) and not isinstance(obj, type):
        return [(f.name, getattr(obj, f.name)) for f in fields(obj)]
    return ()


def graph_namespace(metadata: Mapping[str, Any]) -> tuple[str, ...]:
    """Namespace of the graph a task runs in, from the task's run metadata.

    Drops the task's own segment, plus one per enclosing `@task` call: a call
    runs in its caller's graph but nests its segment under the caller's. A
    call's `langgraph_path` is `(PUSH, <caller's path>, <index>, True)`, while
    a `Send` task's ends in `False`.
    """
    checkpoint_ns = cast(str, metadata["langgraph_checkpoint_ns"])
    if NS_SEP not in checkpoint_ns:
        return ()
    ns = tuple(checkpoint_ns.split(NS_SEP))
    path = metadata.get("langgraph_path", ())
    drop = 1
    while len(path) == 4 and path[0] == PUSH and path[-1] is True:
        drop += 1
        path = path[1]
    return ns[:-drop]


class StreamMessagesHandler(BaseCallbackHandler, _StreamingCallbackHandler):
    """A callback handler that implements stream_mode=messages.

    Collects messages from:
    (1) chat model stream events; and
    (2) node outputs.
    """

    run_inline = True
    """We want this callback to run in the main thread to avoid order/locking issues."""

    def __init__(
        self,
        stream: Callable[[StreamChunk], None],
        subgraphs: bool,
        *,
        parent_ns: tuple[str, ...] | None = None,
        state_keys: Sequence[str] | None = None,
    ) -> None:
        """Configure the handler to stream messages from LLMs and nodes.

        Args:
            stream: A callable that takes a StreamChunk and emits it.
            subgraphs: Whether to emit messages from subgraphs.
            parent_ns: The namespace where the handler was created.
                We keep track of this namespace to allow calls to subgraphs that
                were explicitly requested as a stream with `messages` mode
                configured.

        Example:
            parent_ns is used to handle scenarios where the subgraph is explicitly
            streamed with `stream_mode="messages"`.

            ```python
            def parent_graph_node():
                # This node is in the parent graph.
                async for event in some_subgraph(..., stream_mode="messages"):
                    do something with event # <-- these events will be emitted
                return ...

            parent_graph.invoke(subgraphs=False)
            ```
            state_keys: If set, only messages found under these state keys are
                streamed from node inputs and outputs (#6798).
        """
        self.stream = stream
        self.subgraphs = subgraphs
        self.metadata: dict[UUID, Meta] = {}
        self.seen: set[int | str] = set()
        self._scanned: dict[str, list[Any]] = {}
        """Per root state key, a copy of the last input list prefix scanned into `seen`."""
        self._sub_scanned: OrderedDict[tuple[str, ...], dict[str, list[Any]]] = (
            OrderedDict()
        )
        """Bounded per-subgraph-namespace scanned prefixes, evicted when the subgraph finishes."""
        self._scanned_lock = threading.Lock()
        """Guards `_scanned` and `_sub_scanned`, which parallel tasks of a sync graph update from executor threads."""
        self.parent_ns = parent_ns
        self.state_keys = state_keys

    def _emit(self, meta: Meta, message: BaseMessage, *, dedupe: bool = False) -> None:
        if dedupe and message.id in self.seen:
            return
        else:
            if message.id is None:
                message.id = str(uuid4())
            self.seen.add(message.id)
            self.stream((meta[0], "messages", (message, meta[1])))

    def _emit_message(self, meta: Meta, message: BaseMessage) -> None:
        if message.id not in self.seen:
            self._emit(meta, message, dedupe=True)

    def _emit_messages(self, meta: Meta, items: Sequence[Any]) -> None:
        seen = self.seen
        for item in items:
            if isinstance(item, BaseMessage) and item.id not in seen:
                self._emit(meta, item, dedupe=True)

    def _lookup_scanned(
        self, ns: tuple[str, ...], key: str
    ) -> tuple[list[Any] | None, bool]:
        """Look up the cached prefix for `(ns, key)`, falling back to ancestor namespaces."""
        if not ns:
            return self._scanned.get(key), False
        if (sub := self._sub_scanned.get(ns)) is not None:
            self._sub_scanned.move_to_end(ns)
            if (scanned := sub.get(key)) is not None:
                return scanned, False
        parent = ns[:-1]
        while parent:
            if (sub := self._sub_scanned.get(parent)) is not None and (
                scanned := sub.get(key)
            ) is not None:
                return scanned, True
            parent = parent[:-1]
        if (scanned := self._scanned.get(key)) is not None:
            return scanned, True
        return None, False

    def _store_sub_scanned(
        self, ns: tuple[str, ...], key: str, value: list[Any]
    ) -> None:
        sub = self._sub_scanned.get(ns)
        if sub is None:
            if len(self._sub_scanned) >= _MAX_SUBGRAPH_SCANNED:
                self._sub_scanned.popitem(last=False)
            self._sub_scanned[ns] = {key: value}
        else:
            sub[key] = value
            self._sub_scanned.move_to_end(ns)

    def _delete_scanned(self, ns: tuple[str, ...], key: str) -> None:
        if not ns:
            self._scanned.pop(key, None)
        elif (sub := self._sub_scanned.get(ns)) is not None:
            sub.pop(key, None)
            if not sub:
                del self._sub_scanned[ns]

    def _evict_sub_scanned(self, meta: Meta) -> None:
        if not self._sub_scanned:
            return
        checkpoint_ns = meta[1].get("langgraph_checkpoint_ns")
        if not isinstance(checkpoint_ns, str):
            return
        task_ns = tuple(checkpoint_ns.split(NS_SEP))
        prefix_len = len(task_ns)
        with self._scanned_lock:
            self._sub_scanned.pop(task_ns, None)
            if self._sub_scanned:
                stale = [
                    sub_ns
                    for sub_ns in self._sub_scanned
                    if len(sub_ns) > prefix_len and sub_ns[:prefix_len] == task_ns
                ]
                for sub_ns in stale:
                    del self._sub_scanned[sub_ns]

    def _unseen_tail(
        self, ns: tuple[str, ...], key: str, items: list[Any]
    ) -> Sequence[Any]:
        """Return the slice of `items` after any already-scanned identity prefix."""
        with self._scanned_lock:
            scanned, _ = self._lookup_scanned(ns, key)
            if (
                scanned is not None
                and len(items) >= len(scanned)
                and all(map(operator.is_, items, scanned))
            ):
                if len(items) == len(scanned):
                    return ()
                return items[len(scanned) :]
        return items

    def _find_and_emit_messages(self, meta: Meta, response: Any) -> None:
        if response is None or isinstance(response, (str, bytes, bytearray)):
            return
        if isinstance(response, dict):
            if not response:
                return
            items_iter: Iterable[tuple[str, object]] = response.items()
        elif isinstance(response, BaseMessage):
            self._emit_message(meta, response)
            return
        elif isinstance(response, Sequence):
            self._emit_messages(meta, response)
            return
        else:
            items_iter = _state_items(response)
        ns = meta[0]
        for key, value in items_iter:
            if self.state_keys is not None and key not in self.state_keys:
                continue
            if isinstance(value, list):
                if value:
                    tail = self._unseen_tail(ns, key, value)
                    if tail:
                        self._emit_messages(meta, tail)
            elif isinstance(value, BaseMessage):
                self._emit_message(meta, value)
            elif not isinstance(value, (str, bytes, bytearray)) and isinstance(
                value, Sequence
            ):
                self._emit_messages(meta, value)

    def tap_output_aiter(
        self, run_id: UUID, output: AsyncIterator[T]
    ) -> AsyncIterator[T]:
        return output

    def tap_output_iter(self, run_id: UUID, output: Iterator[T]) -> Iterator[T]:
        return output

    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[BaseMessage]],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> Any:
        if metadata and (not tags or (TAG_NOSTREAM not in tags)):
            ns = graph_namespace(metadata)
            if not self.subgraphs and len(ns) > 0 and ns != self.parent_ns:
                return
            if (filtered_tags := filter_to_user_tags(tags)) is not None:
                metadata["tags"] = filtered_tags
            self.metadata[run_id] = (ns, metadata)

    def on_llm_new_token(
        self,
        token: str,
        *,
        chunk: ChatGenerationChunk | None = None,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        **kwargs: Any,
    ) -> Any:
        if not isinstance(chunk, ChatGenerationChunk):
            return
        if meta := self.metadata.get(run_id):
            self._emit(meta, chunk.message)

    def on_llm_end(
        self,
        response: LLMResult,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> Any:
        if meta := self.metadata.get(run_id):
            if response.generations and response.generations[0]:
                gen = response.generations[0][0]
                if isinstance(gen, ChatGeneration):
                    self._emit(meta, gen.message, dedupe=True)
        self.metadata.pop(run_id, None)

    def on_llm_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> Any:
        self.metadata.pop(run_id, None)

    def on_chain_start(
        self,
        serialized: dict[str, Any],
        inputs: dict[str, Any],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> Any:
        if (
            metadata
            and kwargs.get("name") == metadata.get("langgraph_node")
            and (not tags or TAG_HIDDEN not in tags)
        ):
            ns = graph_namespace(metadata)
            if not self.subgraphs and len(ns) > 0 and ns != self.parent_ns:
                return
            self.metadata[run_id] = (ns, metadata)
            for key, value in _state_items(inputs):
                if self.state_keys is not None and key not in self.state_keys:
                    continue
                if isinstance(value, list):
                    self._see_list(ns, key, value)
                elif isinstance(value, BaseMessage):
                    if value.id is not None:
                        self.seen.add(value.id)
                elif not isinstance(value, (str, bytes, bytearray)) and isinstance(
                    value, Sequence
                ):
                    self._see(value)

    def _see(self, items: Iterable[Any]) -> None:
        seen_add = self.seen.add
        for item in items:
            if isinstance(item, BaseMessage) and item.id is not None:
                seen_add(item.id)

    def _see_prefix(self, items: Sequence[Any]) -> int:
        """Add message ids in `items` to `seen` and return the cacheable prefix length."""
        seen_add = self.seen.add
        prefix_end = len(items)
        for i, item in enumerate(items):
            if isinstance(item, BaseMessage):
                msg_id = item.id
                if msg_id:
                    seen_add(msg_id)
                else:
                    if msg_id is not None:
                        seen_add(msg_id)
                    if prefix_end == len(items):
                        prefix_end = i
        return prefix_end

    def _see_list(self, ns: tuple[str, ...], key: str, items: list[Any]) -> None:
        """Add the ids of the messages in a node's input list to `seen`.

        Successive nodes usually get the same list, or a new list that starts
        with the same objects plus a few appended messages. When `items`
        starts with the objects of the last list scanned for `(ns, key)` (or an
        ancestor namespace), only the items after them are scanned; otherwise
        all of `items` is. The comparison is by identity against a copy taken at
        scan time, so a list changed in place is scanned again.

        The copy stops before the first message with a missing or empty id: a
        reducer may give that same object an id later (a message sent into a
        subgraph, say), so it and everything after it are scanned again next
        time. Child namespaces that match an ancestor's exact prefix reuse it
        without copying.
        """
        if not items:
            if (not ns and key in self._scanned) or (ns and ns in self._sub_scanned):
                with self._scanned_lock:
                    self._delete_scanned(ns, key)
            return
        with self._scanned_lock:
            scanned, from_parent = self._lookup_scanned(ns, key)
            if (
                scanned is not None
                and len(items) >= len(scanned)
                and all(map(operator.is_, items, scanned))
            ):
                n = len(scanned)
                if len(items) == n:
                    return
                new = items[n:]
                cacheable = self._see_prefix(new)
                if not cacheable:
                    return
                tail = new if cacheable == len(new) else new[:cacheable]
                if from_parent:
                    self._store_sub_scanned(ns, key, scanned + tail)
                else:
                    scanned.extend(tail)
            else:
                cacheable = self._see_prefix(items)
                if cacheable:
                    copied = (
                        list(items) if cacheable == len(items) else items[:cacheable]
                    )
                    if not ns:
                        self._scanned[key] = copied
                    else:
                        self._store_sub_scanned(ns, key, copied)
                else:
                    self._delete_scanned(ns, key)

    def on_chain_end(
        self,
        response: Any,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> Any:
        if meta := self.metadata.pop(run_id, None):
            try:
                if isinstance(response, dict):
                    if response:
                        self._find_and_emit_messages(meta, response)
                # Handle Command node updates
                elif isinstance(response, Command):
                    self._find_and_emit_messages(meta, response.update)
                elif isinstance(response, (str, bytes, bytearray)):
                    return
                # Handle list of Command updates
                elif isinstance(response, Sequence) and any(
                    isinstance(value, Command) for value in response
                ):
                    for value in response:
                        if isinstance(value, Command):
                            self._find_and_emit_messages(meta, value.update)
                        else:
                            self._find_and_emit_messages(meta, value)
                # Handle basic updates / streaming
                else:
                    self._find_and_emit_messages(meta, response)
            finally:
                self._evict_sub_scanned(meta)

    def on_chain_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> Any:
        if meta := self.metadata.pop(run_id, None):
            self._evict_sub_scanned(meta)


class StreamMessagesHandlerV2(StreamMessagesHandler, _V2StreamingCallbackHandler):
    """v2 variant of `StreamMessagesHandler`.

    Declaring `_V2StreamingCallbackHandler` as a base flips
    `BaseChatModel.invoke` to route through `_stream_chat_model_events`
    (firing `on_stream_event`) instead of `_stream` (firing
    `on_llm_new_token`). Inherits `on_stream_event` from the parent,
    which forwards protocol events onto the messages stream channel.

    Pregel attaches this class instead of the v1 handler only when
    `StreamingHandler` opts in via the internal
    `CONFIG_KEY_STREAM_MESSAGES_V2` config key; direct
    `graph.stream(stream_mode="messages")` callers keep the v1
    AIMessageChunk shape.
    """

    def on_llm_new_token(
        self,
        token: str,
        *,
        chunk: ChatGenerationChunk | None = None,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        **kwargs: Any,
    ) -> Any:
        """Intentional no-op — v1 chunks are not used on v2-flagged runs.

        The v2 marker already steers `invoke` to the event generator, so
        `on_llm_new_token` should not fire under normal routing. This
        override stays a pass-through (no call to `super()`) to make
        the intent explicit and to guard against any caller (e.g. a
        node that calls `model.stream()` directly, which still fires
        the v1 callback) leaking AIMessageChunks onto a v2-flagged
        messages stream.
        """
        # Intentionally empty: v2 handler does not forward v1 chunks.

    def __init__(
        self,
        stream: Callable[[StreamChunk], None],
        subgraphs: bool,
        *,
        parent_ns: tuple[str, ...] | None = None,
        state_keys: Sequence[str] | None = None,
    ) -> None:
        super().__init__(stream, subgraphs, parent_ns=parent_ns, state_keys=state_keys)
        self._streamed_run_ids: set[UUID] = set()
        self._v2_metadata: dict[UUID, Meta] = {}

    def _emit_message(self, meta: Meta, message: BaseMessage) -> None:
        """Skip `ToolMessage` from node outputs; v2 streams only emit chat messages."""
        if message.id not in self.seen and not isinstance(message, ToolMessage):
            self._emit(meta, message, dedupe=True)

    def _emit_messages(self, meta: Meta, items: Sequence[Any]) -> None:
        """Like the v1 handler, but skip `ToolMessage` from node outputs."""
        seen = self.seen
        for item in items:
            if (
                isinstance(item, BaseMessage)
                and item.id not in seen
                and not isinstance(item, ToolMessage)
            ):
                self._emit(meta, item, dedupe=True)

    def on_llm_end(
        self,
        response: LLMResult,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> Any:
        if meta := self.metadata.get(run_id):
            if response.generations and response.generations[0]:
                gen = response.generations[0][0]
                if isinstance(gen, ChatGeneration):
                    if run_id in self._streamed_run_ids:
                        if gen.message.id is None:
                            gen.message.id = str(uuid4())
                        self.seen.add(gen.message.id)
                    else:
                        self._emit(meta, gen.message, dedupe=True)
        self._streamed_run_ids.discard(run_id)
        self._v2_metadata.pop(run_id, None)
        self.metadata.pop(run_id, None)

    def on_llm_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> Any:
        self._streamed_run_ids.discard(run_id)
        self._v2_metadata.pop(run_id, None)
        super().on_llm_error(
            error,
            run_id=run_id,
            parent_run_id=parent_run_id,
            **kwargs,
        )

    def on_stream_event(
        self,
        event: dict[str, Any],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        **kwargs: Any,
    ) -> Any:
        """Forward a protocol event from `stream_events(version="v3")` as a messages stream part.

        Fires once per `MessagesData` event (`message-start`, per-block
        `content-block-*`, `message-finish`). The transformer layer
        correlates events back to a single `ChatModelStream` via
        `metadata["run_id"]` — attached here so the v1
        `stream_mode="messages"` output (which emits
        `(AIMessageChunk, metadata)` via `on_llm_new_token`) keeps its
        original metadata shape.

        Lives on the v2 handler rather than the v1 base: content-block
        events are a v2-only concept, and forwarding them only when the
        v2 handler is attached keeps the message channel's shape
        predictable for v1 callers.
        """
        v2_meta = self._v2_metadata.get(run_id)
        if v2_meta is None:
            meta = self.metadata.get(run_id)
            if meta is None:
                return
            v2_meta = (meta[0], {**meta[1], "run_id": str(run_id)})
            self._v2_metadata[run_id] = v2_meta
        if event.get("event") == "message-start":
            self._streamed_run_ids.add(run_id)
            msg_id = event.get("message_id")
            if msg_id:
                self.seen.add(msg_id)
        self.stream((v2_meta[0], "messages", (event, v2_meta[1])))


# Defined here rather than in `langgraph.graph.message`, which re-exports it:
# `ensure_message_ids` has to recognize it, and importing that module from the
# loop would be an import cycle.
REMOVE_ALL_MESSAGES = "__remove_all__"


def _flatten_and_coerce_delta_writes(writes: Sequence[Any]) -> list[AnyMessage]:
    flat: list[Any] = []
    for w in writes:
        if isinstance(w, list):
            flat.extend(w)
        else:
            flat.append(w)
    if not flat:
        return []
    if all(isinstance(m, BaseMessage) for m in flat):
        return cast("list[AnyMessage]", flat)
    return cast("list[AnyMessage]", convert_to_messages(flat))


def _messages_delta_reducer(
    state: list[AnyMessage], writes: list[list[AnyMessage]]
) -> list[AnyMessage]:
    """**Experimental.** Batch reducer for use with `DeltaChannel`.

    Processes all writes in one pass — dedup by ID, `RemoveMessage`
    tombstoning, `REMOVE_ALL_MESSAGES` reset — without calling `add_messages`.

    This reducer is batching-invariant, as required by `DeltaChannel`:
    `reducer(reducer(state, xs), ys) == reducer(state, xs + ys)`.

    Raw dict / string / tuple inputs are coerced to typed `BaseMessage`
    objects so that HTTP-driven graphs work without a separate coercion
    step. This is not full `add_messages` parity — unknown-id
    `RemoveMessage` errors, missing-id UUID assignment, and
    `BaseMessageChunk` conversion are not handled here.

    Example::

        from typing import Annotated
        from langgraph.channels.delta import DeltaChannel
        from langgraph.graph.message import _messages_delta_reducer

        class State(TypedDict):
            messages: Annotated[list, DeltaChannel(_messages_delta_reducer)]
    """
    if state and isinstance(state[0], BaseMessage):
        state_msgs = state
    else:
        state_msgs = cast("list[AnyMessage]", convert_to_messages(state))
    msgs = _flatten_and_coerce_delta_writes(writes)
    if not msgs:
        return list(state_msgs)

    for idx in range(len(msgs) - 1, -1, -1):
        m = msgs[idx]
        if isinstance(m, RemoveMessage) and m.id == REMOVE_ALL_MESSAGES:
            state_msgs = []
            msgs = msgs[idx + 1 :]
            break

    if len(msgs) * 4 < len(state_msgs):
        right_ids = {m.id for m in msgs if m.id is not None}
        index: dict[str, int] = {}
        if right_ids:
            for i, m in enumerate(state_msgs):
                if m.id in right_ids:
                    index[m.id] = i
    else:
        index = {m.id: i for i, m in enumerate(state_msgs) if m.id is not None}

    return _apply_delta_msgs(list(state_msgs), msgs, index, update_index=False)


def _apply_delta_msgs(
    result: list[AnyMessage | None],
    msgs: list[AnyMessage],
    index: dict[str, int],
    *,
    update_index: bool,
    obj_ids: set[int] | None = None,
) -> list[AnyMessage]:
    removed = False
    min_removed_idx: int | None = None
    for msg in msgs:
        mid = msg.id
        if mid is None:
            result.append(msg)
            if obj_ids is not None:
                obj_ids.add(id(msg))
        elif isinstance(msg, RemoveMessage):
            if (pos := index.pop(mid, None)) is not None:
                if obj_ids is not None:
                    obj_ids.discard(id(result[pos]))
                result[pos] = None
                removed = True
                if min_removed_idx is None or pos < min_removed_idx:
                    min_removed_idx = pos
        elif mid in index:
            pos = index[mid]
            if obj_ids is not None:
                old = result[pos]
                if old is not msg:
                    obj_ids.discard(id(old))
                    obj_ids.add(id(msg))
            result[pos] = msg
        else:
            index[mid] = len(result)
            result.append(msg)
            if obj_ids is not None:
                obj_ids.add(id(msg))

    if not removed:
        return cast("list[AnyMessage]", result)
    if update_index and min_removed_idx == len(result) - 1 and result[-1] is None:
        result.pop()
        return cast("list[AnyMessage]", result)
    final = [m for m in result if m is not None]
    if update_index:
        assert min_removed_idx is not None
        for j in range(min_removed_idx, len(final)):
            mid = final[j].id
            if mid is not None:
                index[mid] = j
    return final


def _delta_writes_match_index(
    result: list[Any],
    msgs: list[AnyMessage],
    index: dict[str, int],
    obj_ids: set[int],
) -> bool:
    pending_new: set[str] | None = None
    for msg in msgs:
        mid = msg.id
        if mid is None:
            continue
        existing_idx = index.get(mid)
        if existing_idx is not None:
            if result[existing_idx].id != mid:
                return False
        elif isinstance(msg, RemoveMessage):
            if pending_new is None or mid not in pending_new:
                return False
        elif id(msg) in obj_ids:
            return False
        else:
            if pending_new is None:
                pending_new = set()
            pending_new.add(mid)
    return True


def _messages_delta_indexed(
    state: list[AnyMessage],
    writes: Sequence[Any],
    cached: tuple[list[Any], dict[str, int], set[int]] | None = None,
) -> tuple[list[AnyMessage], dict[str, int] | None, set[int] | None]:
    """Batch delta-message merge reusing a cached `(result, index, obj_ids)` when valid."""
    msgs = _flatten_and_coerce_delta_writes(writes)
    if cached is not None:
        if not msgs:
            return cast("list[AnyMessage]", cached[0]), cached[1], cached[2]
        for idx in range(len(msgs) - 1, -1, -1):
            m = msgs[idx]
            if isinstance(m, RemoveMessage) and m.id == REMOVE_ALL_MESSAGES:
                fresh_index: dict[str, int] = {}
                fresh_obj_ids: set[int] = set()
                return (
                    _apply_delta_msgs(
                        [],
                        msgs[idx + 1 :],
                        fresh_index,
                        update_index=True,
                        obj_ids=fresh_obj_ids,
                    ),
                    fresh_index,
                    fresh_obj_ids,
                )
        result, index, obj_ids = cached
        if _delta_writes_match_index(result, msgs, index, obj_ids):
            return (
                _apply_delta_msgs(
                    result, msgs, index, update_index=True, obj_ids=obj_ids
                ),
                index,
                obj_ids,
            )

    if state and isinstance(state[0], BaseMessage):
        state_msgs = state
    else:
        state_msgs = cast("list[AnyMessage]", convert_to_messages(state))
    for idx in range(len(msgs) - 1, -1, -1):
        m = msgs[idx]
        if isinstance(m, RemoveMessage) and m.id == REMOVE_ALL_MESSAGES:
            state_msgs = []
            msgs = msgs[idx + 1 :]
            break

    index = {}
    non_none_count = 0
    for i, m in enumerate(state_msgs):
        mid = m.id
        if mid is not None:
            non_none_count += 1
            index[mid] = i
    has_dups = len(index) < non_none_count
    obj_ids = None if has_dups else {id(m) for m in state_msgs}
    final = _apply_delta_msgs(
        list(state_msgs), msgs, index, update_index=not has_dups, obj_ids=obj_ids
    )
    return final, None if has_dups else index, obj_ids


_messages_delta_reducer._langgraph_indexed_delta_reducer = _messages_delta_indexed  # type: ignore[attr-defined]


# Known role values (OpenAI-style) and type values (LangChain serialisation)
# that identify a dict as a message. Checked before coercing to BaseMessage so
# we don't accidentally touch unrelated dicts that happen to have a "role" key.
_MESSAGE_ROLES: frozenset[str] = frozenset(
    {"user", "human", "assistant", "ai", "tool", "system", "developer", "function"}
)
_MESSAGE_TYPES: frozenset[str] = frozenset(
    {"human", "ai", "tool", "system", "function", "remove"}
)
# Messages channels hold only messages, so a role value is a message type there
# too. Other DeltaChannels may hold dicts like `{"type": "user", ...}`.
_MESSAGES_CHANNEL_TYPES: frozenset[str] = _MESSAGE_ROLES | {"remove"}


def _is_message_dict(item: dict, *, messages_channel: bool = False) -> bool:
    types = _MESSAGES_CHANNEL_TYPES if messages_channel else _MESSAGE_TYPES
    return item.get("role") in _MESSAGE_ROLES or item.get("type") in types


def input_message_id(run_id: str | UUID, key: str, index: int) -> str:
    """The id a run's input message gets when it has none.

    `run_id` is the run's `configurable["run_id"]`, a UUID; any other string
    raises `ValueError`. `key` is the channel the message is written to and
    `index` its position in the list written there, 0 when it is written
    alone. The id can be found from the run alone, without reading its
    checkpoints, so servers store and look it up: the
    `uuid5(run_id, "input:{key}:{index}")` form will not change.

    Each run on a thread needs its own run id. A run that reuses an earlier
    run's id would give its input that run's ids; a message whose id is
    already on the thread gets a random id instead, with a warning.
    """
    namespace = run_id if isinstance(run_id, UUID) else UUID(run_id)
    return str(uuid.uuid5(namespace, f"input:{key}:{index}"))


def ensure_message_ids(
    channels: Mapping[str, object],
    writes: Sequence[tuple[str, object]],
    *,
    input_run_id: str | UUID | None = None,
    saved: Mapping[str, BaseChannel] | None = None,
) -> None:
    """Give the messages written to messages channels stable ids.

    A message saved without an id gets one later, when a reducer reads it, so
    the `updates` stream, the saved write and the state can each show a
    different id, and a replay or fork from that checkpoint mints a new one.
    A `DeltaChannel` replays its saved writes on every read, so there the id
    can change on every read.

    A `StateGraph` input is one write to `START`; the values in it get ids by
    the channel they go to, so the input checkpoint saves them. In a graph
    with one root channel, the whole input goes to that channel.

    `input_run_id` marks `writes` as the input of that run. A message in them
    without an id, or with an empty one, gets `input_message_id`; others get a
    random id. A run id that is not a UUID gives random ids too, and so does
    an id already used by a message in `saved`, the thread's channels.

    A write that changes is replaced in `writes`: lists and dicts the caller
    passed in are never changed, only the ids of message objects.
    """
    run_id = _as_uuid(input_run_id)
    saved = saved or {}
    for i, (ch, value) in enumerate(writes):
        if ch == START:
            new_value = _input_with_message_ids(channels, value, run_id, saved)
        else:
            new_value = _channel_value_with_message_ids(
                channels.get(ch), value, run_id, ch, saved
            )
        if new_value is not value:
            cast(MutableSequence[tuple[str, object]], writes)[i] = (ch, new_value)


InputIds = Callable[[int], str]
"""The id of the input message at an index, for one channel."""


def _as_uuid(run_id: str | UUID | None) -> UUID | None:
    if isinstance(run_id, UUID):
        return run_id
    if isinstance(run_id, str):
        try:
            return UUID(run_id)
        except ValueError:
            return None
    return None


def _input_ids(
    run_id: UUID | None, key: str, saved: Mapping[str, BaseChannel]
) -> InputIds | None:
    if run_id is None:
        return None
    taken: frozenset[str] | None = None

    def input_id(index: int) -> str:
        nonlocal taken
        id = input_message_id(run_id, key, index)
        if taken is None:
            taken = _saved_message_ids(saved.get(key))
        if id not in taken:
            return id
        logger.warning(
            "Run %s reuses an earlier run's id: the input message at %s[%d] "
            "gets a random id so it does not replace that run's message.",
            run_id,
            key,
            index,
        )
        return _new_id()

    return input_id


def _saved_message_ids(channel: BaseChannel | None) -> frozenset[str]:
    if channel is None or not channel.is_available():
        return frozenset()
    value = channel.get()
    if not isinstance(value, list):
        return frozenset()
    return frozenset(
        id
        for item in value
        if isinstance(
            id := item.id if isinstance(item, BaseMessage) else _dict_id(item), str
        )
    )


def _dict_id(item: object) -> object:
    return item.get("id") if isinstance(item, dict) else None


def _channel_value_with_message_ids(
    spec: object,
    value: object,
    run_id: UUID | None,
    key: str,
    saved: Mapping[str, BaseChannel],
) -> object:
    if isinstance(spec, DeltaChannel):
        add = False
        delta_messages = spec.reducer is _messages_delta_reducer
    elif isinstance(spec, TranscriptChannel) or (
        isinstance(spec, BinaryOperatorAggregate) and _is_add_messages(spec.operator)
    ):
        add = True
        delta_messages = False
    else:
        return value

    input_ids = _input_ids(run_id, key, saved)
    is_overwrite, items = _unwrap(value)
    many = _is_many(items, is_overwrite)
    keep_empty = add and input_ids is None
    if add:
        step = _add_messages_item
    elif delta_messages:
        step = _delta_messages_list_item if many and not is_overwrite else _message
    elif is_overwrite:
        step = _stamped
    else:
        step = _delta_list_item if many else _dict_with_id

    if many:
        new = _map_messages(items, step, input_ids, keep_empty)
    else:
        new = step(items, input_ids, 0, keep_empty)
        if delta_messages and is_overwrite and isinstance(new, BaseMessage):
            new = [new]
    return _rewrap(value, is_overwrite, items, new)


def _input_with_message_ids(
    channels: Mapping[str, object],
    value: object,
    run_id: UUID | None,
    saved: Mapping[str, BaseChannel],
) -> object:
    if ROOT in channels:
        return _channel_value_with_message_ids(
            channels[ROOT], value, run_id, ROOT, saved
        )
    changed = {}
    for name, old in _state_items(value):
        new = _channel_value_with_message_ids(
            channels.get(name), old, run_id, name, saved
        )
        if new is not old:
            changed[name] = new
    if not changed:
        return value
    if isinstance(value, dict):
        return {k: changed.get(k, v) for k, v in value.items()}
    if isinstance(value, BaseModel):
        return value.model_copy(update=changed)
    # Not `dataclasses.replace`, which reruns `__post_init__`.
    new_value = copy.copy(value)
    for name, field_value in changed.items():
        object.__setattr__(new_value, name, field_value)
    return new_value


@cache
def _add_messages_reducers() -> tuple[object, object]:
    # Imported here: `langgraph.graph.message` imports this module.
    from langgraph.graph.message import add_messages

    return add_messages, cast(Callable[[], partial], add_messages)().func


def _is_add_messages(operator: object) -> bool:
    add_messages, func = _add_messages_reducers()
    if isinstance(operator, partial):
        return operator.func is func
    return operator is add_messages


def _unwrap(value: object) -> tuple[bool, object]:
    is_overwrite, items = _get_overwrite(value)
    return is_overwrite, items if is_overwrite else value


def _rewrap(value: object, is_overwrite: bool, items: object, new: object) -> object:
    if new is items:
        return value
    if not is_overwrite:
        return new
    if isinstance(value, dict):
        return {OVERWRITE: new} if OVERWRITE in value else {**value, "value": new}
    return Overwrite(new)


def _is_many(
    items: object, is_overwrite: bool
) -> TypeGuard[list[object] | tuple[object, ...]]:
    """In an `Overwrite`, a tuple is many messages unless it's a `(role, content)` pair."""
    if isinstance(items, list):
        return True
    return is_overwrite and isinstance(items, tuple) and not _is_message_pair(items)


def _is_message_pair(items: tuple[object, ...]) -> bool:
    if len(items) != 2 or not isinstance(items[0], str):
        return False
    try:
        convert_to_messages([items])
    except Exception:
        return False
    return True


def _map_messages(
    items: list[object] | tuple[object, ...],
    step: Callable[[object, InputIds | None, int, bool], object],
    input_ids: InputIds | None,
    keep_empty: bool,
) -> list[object] | tuple[object, ...]:
    mapped: list[object] | None = None
    for i, item in enumerate(items):
        if isinstance(item, BaseMessage):
            id = item.id
            if id is None or (not keep_empty and not id):
                item.id = _new_id(input_ids, i)
            if mapped is not None:
                mapped.append(item)
            continue
        new = step(item, input_ids, i, keep_empty)
        if mapped is not None:
            mapped.append(new)
        elif new is not item:
            mapped = list(items[:i]) if isinstance(items, tuple) else items[:i]
            mapped.append(new)
    if mapped is None:
        return items
    return tuple(mapped) if isinstance(items, tuple) else mapped


def _new_id(input_ids: InputIds | None = None, index: int = 0) -> str:
    return str(uuid.uuid4()) if input_ids is None else input_ids(index)


def _needs_id(id: object, *, keep_empty: bool) -> bool:
    return id is None or (not keep_empty and not id)


def _stamped(
    item: T,
    input_ids: InputIds | None,
    index: int,
    keep_empty: bool,
) -> T:
    if isinstance(item, BaseMessage) and _needs_id(item.id, keep_empty=keep_empty):
        item.id = _new_id(input_ids, index)
    return item


def _dict_with_id(
    item: object,
    input_ids: InputIds | None,
    index: int,
    keep_empty: bool,
    *,
    messages_channel: bool = False,
) -> object:
    if not isinstance(item, dict):
        return _stamped(item, input_ids, index, keep_empty)
    if _is_message_dict(item, messages_channel=messages_channel) and _needs_id(
        item.get("id"), keep_empty=keep_empty
    ):
        return {**item, "id": _new_id(input_ids, index)}
    return item


def _message(
    item: object,
    input_ids: InputIds | None,
    index: int,
    keep_empty: bool,
    *,
    strict: bool = False,
) -> object:
    if not isinstance(item, BaseMessage):
        try:
            item = convert_to_messages([item])[0]
        except Exception:
            if strict:
                raise
            return item
    return _stamped(item, input_ids, index, keep_empty)


def _is_list_message_dict(
    item: object, *, messages_channel: bool = False
) -> TypeGuard[dict[str, object]]:
    # Raises here, before it is saved, if it can't become a message.
    return isinstance(item, dict) and _is_message_dict(
        item, messages_channel=messages_channel
    )


def _delta_messages_list_item(
    item: object,
    input_ids: InputIds | None,
    index: int,
    keep_empty: bool,
) -> object:
    strict = _is_list_message_dict(item, messages_channel=True)
    return _message(item, input_ids, index, keep_empty, strict=strict)


def _delta_list_item(
    item: object,
    input_ids: InputIds | None,
    index: int,
    keep_empty: bool,
) -> object:
    if _is_list_message_dict(item):
        return _message(item, input_ids, index, keep_empty, strict=True)
    return _dict_with_id(item, input_ids, index, keep_empty)


def _add_messages_item(
    item: object,
    input_ids: InputIds | None,
    index: int,
    keep_empty: bool,
) -> object:
    if isinstance(item, dict):
        return _dict_with_id(item, input_ids, index, keep_empty, messages_channel=True)
    return _message(item, input_ids, index, keep_empty)
