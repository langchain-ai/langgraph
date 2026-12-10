from __future__ import annotations

import uuid
import warnings
from collections.abc import Callable, Sequence
from functools import partial
from typing import (
    Annotated,
    Any,
    Literal,
    cast,
)

from langchain_core.messages import (
    AnyMessage,
    BaseMessage,
    BaseMessageChunk,
    MessageLikeRepresentation,
    RemoveMessage,
    convert_to_messages,
    message_chunk_to_message,
)
from typing_extensions import TypedDict, deprecated

from langgraph._internal._constants import CONF, CONFIG_KEY_SEND
from langgraph.graph.state import StateGraph
from langgraph.pregel._messages import (
    REMOVE_ALL_MESSAGES as REMOVE_ALL_MESSAGES,
)
from langgraph.pregel._messages import (
    _messages_delta_reducer as _messages_delta_reducer,
)
from langgraph.pregel._messages import (
    input_message_id as input_message_id,
)
from langgraph.warnings import LangGraphDeprecatedSinceV10

__all__ = (
    "add_messages",
    "MessagesState",
    "MessageGraph",
    "REMOVE_ALL_MESSAGES",
    "input_message_id",
)

Messages = list[MessageLikeRepresentation] | MessageLikeRepresentation


def _add_messages_wrapper(func: Callable) -> Callable[[Messages, Messages], Messages]:
    def _add_messages(
        left: Messages | None = None, right: Messages | None = None, **kwargs: Any
    ) -> Messages | Callable[[Messages, Messages], Messages]:
        if left is not None and right is not None:
            return func(left, right, **kwargs)
        elif left is not None or right is not None:
            msg = (
                f"Must specify non-null arguments for both 'left' and 'right'. Only "
                f"received: '{'left' if left else 'right'}'."
            )
            raise ValueError(msg)
        else:
            return partial(func, **kwargs)

    _add_messages.__doc__ = func.__doc__
    return cast(Callable[[Messages, Messages], Messages], _add_messages)


@_add_messages_wrapper
def add_messages(
    left: Messages,
    right: Messages,
    *,
    format: Literal["langchain-openai"] | None = None,
) -> Messages:
    """Merges two lists of messages, updating existing messages by ID.

    By default, this ensures the state is "append-only", unless the
    new message has the same ID as an existing message.

    Args:
        left: The base list of `Messages`.
        right: The list of `Messages` (or single `Message`) to merge
            into the base list.
        format: The format to return messages in. If `None` then `Messages` will be
            returned as is. If `langchain-openai` then `Messages` will be returned as
            `BaseMessage` objects with their contents formatted to match OpenAI message
            format, meaning contents can be string, `'text'` blocks, or `'image_url'` blocks
            and tool responses are returned as their own `ToolMessage` objects.

            !!! important "Requirement"

                Must have `langchain-core>=0.3.11` installed to use this feature.

    Returns:
        A new list of messages with the messages from `right` merged into `left`.
        If a message in `right` has the same ID as a message in `left`, the
            message from `right` will replace the message from `left`.

    Example: Basic usage
        ```python
        from langchain_core.messages import AIMessage, HumanMessage

        msgs1 = [HumanMessage(content="Hello", id="1")]
        msgs2 = [AIMessage(content="Hi there!", id="2")]
        add_messages(msgs1, msgs2)
        # [HumanMessage(content='Hello', id='1'), AIMessage(content='Hi there!', id='2')]
        ```

    Example: Overwrite existing message
        ```python
        msgs1 = [HumanMessage(content="Hello", id="1")]
        msgs2 = [HumanMessage(content="Hello again", id="1")]
        add_messages(msgs1, msgs2)
        # [HumanMessage(content='Hello again', id='1')]
        ```

    Example: Use in a StateGraph
        ```python
        from typing import Annotated
        from typing_extensions import TypedDict
        from langgraph.graph import StateGraph


        class State(TypedDict):
            messages: Annotated[list, add_messages]


        builder = StateGraph(State)
        builder.add_node("chatbot", lambda state: {"messages": [("assistant", "Hello")]})
        builder.set_entry_point("chatbot")
        builder.set_finish_point("chatbot")
        graph = builder.compile()
        graph.invoke({})
        # {'messages': [AIMessage(content='Hello', id=...)]}
        ```

    Example: Use OpenAI message format
        ```python
        from typing import Annotated
        from typing_extensions import TypedDict
        from langgraph.graph import StateGraph, add_messages


        class State(TypedDict):
            messages: Annotated[list, add_messages(format="langchain-openai")]


        def chatbot_node(state: State) -> list:
            return {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": "Here's an image:",
                                "cache_control": {"type": "ephemeral"},
                            },
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": "image/jpeg",
                                    "data": "1234",
                                },
                            },
                        ],
                    },
                ]
            }


        builder = StateGraph(State)
        builder.add_node("chatbot", chatbot_node)
        builder.set_entry_point("chatbot")
        builder.set_finish_point("chatbot")
        graph = builder.compile()
        graph.invoke({"messages": []})
        # {
        #     'messages': [
        #         HumanMessage(
        #             content=[
        #                 {"type": "text", "text": "Here's an image:"},
        #                 {
        #                     "type": "image_url",
        #                     "image_url": {"url": "data:image/jpeg;base64,1234"},
        #                 },
        #             ],
        #         ),
        #     ]
        # }
        ```

    """
    remove_all_idx = None
    # coerce to list
    if not isinstance(left, list):
        left = [left]  # type: ignore[assignment]
    if not isinstance(right, list):
        right = [right]  # type: ignore[assignment]
    # coerce to message
    left = _coerce_to_messages(left)
    right = _coerce_to_messages(right)
    # assign missing ids
    for idx, m in enumerate(right):
        if m.id is None:
            m.id = str(uuid.uuid4())
        if isinstance(m, RemoveMessage) and m.id == REMOVE_ALL_MESSAGES:
            remove_all_idx = idx

    if remove_all_idx is not None:
        for m in left:
            if m.id is None:
                m.id = str(uuid.uuid4())
        return right[remove_all_idx + 1 :]

    # merge
    merged = left.copy()
    if not right:
        for m in merged:
            if m.id is None:
                m.id = str(uuid.uuid4())
    elif len(right) * 4 < len(merged):
        right_ids = {m.id for m in right}
        merged_by_id: dict[str, int] = {}
        for i, m in enumerate(merged):
            mid = m.id
            if mid is None:
                mid = str(uuid.uuid4())
                m.id = mid
            if mid in right_ids:
                merged_by_id[mid] = i
        merged = _apply_right_indexed(merged, right, merged_by_id, update_index=False)
    else:
        merged_by_id = {}
        for i, m in enumerate(merged):
            mid = m.id
            if mid is None:
                mid = str(uuid.uuid4())
                m.id = mid
            merged_by_id[mid] = i
        merged = _apply_right_indexed(merged, right, merged_by_id, update_index=False)

    if format == "langchain-openai":
        merged = _format_messages(merged)
    elif cast(str | None, format):
        msg = f"Unrecognized {format=}. Expected one of 'langchain-openai', None."
        raise ValueError(msg)
    else:
        pass

    return merged


def _apply_right_indexed(
    merged: list[Any],
    right: list[Any],
    index: dict[str, int],
    *,
    update_index: bool,
    obj_ids: set[int] | None = None,
) -> list[Any]:
    ids_to_remove: set[str] | None = None
    min_removed_idx: int | None = None
    for m in right:
        mid = m.id
        if (existing_idx := index.get(mid)) is not None:
            if isinstance(m, RemoveMessage):
                if ids_to_remove is None:
                    ids_to_remove = set()
                ids_to_remove.add(mid)
                if min_removed_idx is None or existing_idx < min_removed_idx:
                    min_removed_idx = existing_idx
            else:
                if ids_to_remove is not None:
                    ids_to_remove.discard(mid)
                if obj_ids is not None:
                    old = merged[existing_idx]
                    if old is not m:
                        obj_ids.discard(id(old))
                        obj_ids.add(id(m))
                merged[existing_idx] = m
        else:
            if isinstance(m, RemoveMessage):
                raise ValueError(
                    f"Attempting to delete a message with an ID that doesn't exist ('{mid}')"
                )
            index[mid] = len(merged)
            merged.append(m)
            if obj_ids is not None:
                obj_ids.add(id(m))

    if ids_to_remove:
        if update_index and len(ids_to_remove) == 1 and merged[-1].id in ids_to_remove:
            removed_msg = merged.pop()
            del index[removed_msg.id]
            if obj_ids is not None:
                obj_ids.discard(id(removed_msg))
        else:
            if update_index:
                for mid in ids_to_remove:
                    if (
                        pos := index.pop(mid, None)
                    ) is not None and obj_ids is not None:
                        obj_ids.discard(id(merged[pos]))
            merged = [m for m in merged if m.id not in ids_to_remove]
            if update_index:
                assert min_removed_idx is not None
                for j in range(min_removed_idx, len(merged)):
                    index[merged[j].id] = j
    return merged


def _right_matches_index(
    merged: list[Any],
    right: list[Any],
    index: dict[str, int],
    obj_ids: set[int],
) -> bool:
    pending_new: set[str] | None = None
    for m in right:
        mid = m.id
        if mid is None:
            continue
        existing_idx = index.get(mid)
        if existing_idx is not None:
            if merged[existing_idx].id != mid:
                return False
        elif isinstance(m, RemoveMessage):
            if pending_new is None or mid not in pending_new:
                return False
        elif id(m) in obj_ids:
            return False
        else:
            if pending_new is None:
                pending_new = set()
            pending_new.add(mid)
    return True


def _add_messages_indexed(
    left: Messages,
    right: Messages,
    cached: tuple[list[Any], dict[str, int], set[int]] | None = None,
) -> tuple[list[Any], dict[str, int] | None, set[int] | None]:
    """Merge `right` into `left`, reusing a cached `(merged, index, obj_ids)` when valid."""
    if not isinstance(right, list):
        right = [right]  # type: ignore[assignment]
    right = _coerce_to_messages(right)

    remove_all_idx = None
    for idx, m in enumerate(right):
        if m.id is None:
            m.id = str(uuid.uuid4())
        if isinstance(m, RemoveMessage) and m.id == REMOVE_ALL_MESSAGES:
            remove_all_idx = idx

    if cached is not None:
        if remove_all_idx is not None:
            return right[remove_all_idx + 1 :], None, None
        if not right:
            return cached
        merged, index, obj_ids = cached
        if _right_matches_index(merged, right, index, obj_ids):
            merged = _apply_right_indexed(
                merged, right, index, update_index=True, obj_ids=obj_ids
            )
            return merged, index, obj_ids

    if not isinstance(left, list):
        left = [left]  # type: ignore[assignment]
    left = _coerce_to_messages(left)
    if remove_all_idx is not None:
        for m in left:
            if m.id is None:
                m.id = str(uuid.uuid4())
        return right[remove_all_idx + 1 :], None, None

    merged = left.copy()
    index = {}
    for i, m in enumerate(merged):
        mid = m.id
        if mid is None:
            mid = str(uuid.uuid4())
            m.id = mid
        index[mid] = i
    has_dups = len(index) < len(merged)
    obj_ids = None if has_dups else {id(m) for m in merged}
    merged = _apply_right_indexed(
        merged, right, index, update_index=not has_dups, obj_ids=obj_ids
    )
    return merged, None if has_dups else index, obj_ids


add_messages._langgraph_indexed_reducer = _add_messages_indexed  # type: ignore[attr-defined]
cast(Callable[[], partial], add_messages)().func._langgraph_indexed_reducer = (  # type: ignore[attr-defined]
    _add_messages_indexed
)


def _coerce_to_messages(messages: list) -> list[Any]:
    # Both conversions return a plain message unchanged, and a long history is
    # all plain messages, so check the few distinct types instead of each item.
    if all(
        issubclass(t, BaseMessage) and not issubclass(t, BaseMessageChunk)
        for t in set(map(type, messages))
    ):
        return messages
    return [
        message_chunk_to_message(cast(BaseMessageChunk, m))
        for m in convert_to_messages(messages)
    ]


@deprecated(
    "MessageGraph is deprecated in langgraph 1.0.0, to be removed in 2.0.0. Please use StateGraph with a `messages` key instead.",
    category=None,
)
class MessageGraph(StateGraph):
    """A StateGraph where every node receives a list of messages as input and returns one or more messages as output.

    MessageGraph is a subclass of StateGraph whose entire state is a single, append-only* list of messages.
    Each node in a MessageGraph takes a list of messages as input and returns zero or more
    messages as output. The `add_messages` function is used to merge the output messages from each node
    into the existing list of messages in the graph's state.

    Examples:
        ```pycon
        >>> from langgraph.graph.message import MessageGraph
        ...
        >>> builder = MessageGraph()
        >>> builder.add_node("chatbot", lambda state: [("assistant", "Hello!")])
        >>> builder.set_entry_point("chatbot")
        >>> builder.set_finish_point("chatbot")
        >>> builder.compile().invoke([("user", "Hi there.")])
        [HumanMessage(content="Hi there.", id='...'), AIMessage(content="Hello!", id='...')]
        ```

        ```pycon
        >>> from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
        >>> from langgraph.graph.message import MessageGraph
        ...
        >>> builder = MessageGraph()
        >>> builder.add_node(
        ...     "chatbot",
        ...     lambda state: [
        ...         AIMessage(
        ...             content="Hello!",
        ...             tool_calls=[{"name": "search", "id": "123", "args": {"query": "X"}}],
        ...         )
        ...     ],
        ... )
        >>> builder.add_node(
        ...     "search", lambda state: [ToolMessage(content="Searching...", tool_call_id="123")]
        ... )
        >>> builder.set_entry_point("chatbot")
        >>> builder.add_edge("chatbot", "search")
        >>> builder.set_finish_point("search")
        >>> builder.compile().invoke([HumanMessage(content="Hi there. Can you search for X?")])
        {'messages': [HumanMessage(content="Hi there. Can you search for X?", id='b8b7d8f4-7f4d-4f4d-9c1d-f8b8d8f4d9c1'),
                     AIMessage(content="Hello!", id='f4d9c1d8-8d8f-4d9c-b8b7-d8f4f4d9c1d8'),
                     ToolMessage(content="Searching...", id='d8f4f4d9-c1d8-4f4d-b8b7-d8f4f4d9c1d8', tool_call_id="123")]}
        ```
    """

    def __init__(self) -> None:
        warnings.warn(
            "MessageGraph is deprecated in LangGraph v1.0.0, to be removed in v2.0.0. Please use StateGraph with a `messages` key instead.",
            category=LangGraphDeprecatedSinceV10,
            stacklevel=2,
        )
        super().__init__(Annotated[list[AnyMessage], add_messages])  # type: ignore[arg-type]


class MessagesState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


def _format_messages(messages: Sequence[BaseMessage]) -> list[BaseMessage]:
    try:
        from langchain_core.messages import convert_to_openai_messages
    except ImportError:
        msg = (
            "Must have langchain-core>=0.3.11 installed to use automatic message "
            "formatting (format='langchain-openai'). Please update your langchain-core "
            "version or remove the 'format' flag. Returning un-formatted "
            "messages."
        )
        warnings.warn(msg)
        return list(messages)
    else:
        # Save message metadata keyed by message ID before the round-trip,
        # since convert_to_openai_messages drops non-standard fields.
        saved_metadata: dict[str, tuple[dict, dict]] = {}
        for message in messages:
            if message.id and (message.additional_kwargs or message.response_metadata):
                saved_metadata[message.id] = (
                    message.additional_kwargs,
                    message.response_metadata,
                )

        openai_msgs = convert_to_openai_messages(messages, include_id=True)

        formatted = convert_to_messages(openai_msgs)

        # Restore metadata that was lost during conversion without overwriting
        # fields produced by the conversion itself.
        for message in formatted:
            if message.id and message.id in saved_metadata:
                saved_kwargs, saved_response_metadata = saved_metadata[message.id]
                lost_kwargs = {
                    field_name: field_value
                    for field_name, field_value in saved_kwargs.items()
                    if field_name not in message.additional_kwargs
                }
                if lost_kwargs:
                    message.additional_kwargs.update(lost_kwargs)

                lost_response_metadata = {
                    field_name: field_value
                    for field_name, field_value in saved_response_metadata.items()
                    if field_name not in message.response_metadata
                }
                if lost_response_metadata:
                    message.response_metadata.update(lost_response_metadata)

        return formatted


def push_message(
    message: MessageLikeRepresentation | BaseMessageChunk,
    *,
    state_key: str | None = "messages",
) -> AnyMessage:
    """Write a message manually to the `messages` / `messages-tuple` stream mode.

    Will automatically write to the channel specified in the `state_key` unless `state_key` is `None`.
    """

    from langchain_core.callbacks.base import (
        BaseCallbackHandler,
        BaseCallbackManager,
    )

    from langgraph.config import get_config
    from langgraph.pregel._messages import StreamMessagesHandler, graph_namespace

    config = get_config()
    message = next(x for x in convert_to_messages([message]))

    if message.id is None:
        raise ValueError("Message ID is required")

    if isinstance(config["callbacks"], BaseCallbackManager):
        manager = config["callbacks"]
        handlers = manager.handlers
    elif isinstance(config["callbacks"], list) and all(
        isinstance(x, BaseCallbackHandler) for x in config["callbacks"]
    ):
        handlers = config["callbacks"]

    metadata = config["metadata"]
    for handler in handlers:
        if isinstance(handler, StreamMessagesHandler):
            ns = graph_namespace(metadata)
            if handler.subgraphs or not ns or ns == handler.parent_ns:
                handler._emit((ns, metadata), message, dedupe=False)

    if state_key:
        config[CONF][CONFIG_KEY_SEND]([(state_key, message)])

    return message
