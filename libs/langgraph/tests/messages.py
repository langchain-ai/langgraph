"""Redefined messages as a work-around for pydantic issue with AnyStr.

The code below creates version of pydantic models
that will work in unit tests with AnyStr as id field
Please note that the `id` field is assigned AFTER the model is created
to workaround an issue with pydantic ignoring the __eq__ method on
subclassed strings.
"""

from functools import cache
from typing import Any, TypeVar

from langchain_core.documents import Document
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    HumanMessage,
    ToolMessage,
)

from tests.any_str import AnyStr

M = TypeVar("M", bound=BaseMessage)


@cache
def _any_id_class(cls: type[M]) -> type[M]:
    # langchain-core >= 1.9 compares messages without their auto ids, which
    # leaves an `AnyStr` id nothing to match, and can't change that before 2.0.
    # A subclass's `__eq__` runs first on either side of `==`, so this one
    # matches any string id itself.
    def __eq__(self: M, other: object) -> bool:
        if not isinstance(other, BaseMessage) or not isinstance(other.id, str):
            return False
        return cls.model_construct(**{**dict(self), "id": other.id}) == other

    return type(cls.__name__, (cls,), {"__eq__": __eq__})


def _any_id(cls: type[M], **kwargs: Any) -> M:
    message = _any_id_class(cls)(**kwargs)
    message.id = AnyStr()
    return message


def _AnyIdDocument(**kwargs: Any) -> Document:
    """Create a document with an id field."""
    message = Document(**kwargs)
    message.id = AnyStr()
    return message


def _AnyIdAIMessage(**kwargs: Any) -> AIMessage:
    """Create ai message with an any id field."""
    return _any_id(AIMessage, **kwargs)


def _AnyIdAIMessageChunk(**kwargs: Any) -> AIMessageChunk:
    """Create ai message with an any id field."""
    return _any_id(AIMessageChunk, **kwargs)


def _AnyIdHumanMessage(**kwargs: Any) -> HumanMessage:
    """Create a human message with an any id field."""
    return _any_id(HumanMessage, **kwargs)


def _AnyIdToolMessage(**kwargs: Any) -> ToolMessage:
    """Create a tool message with an any id field."""
    return _any_id(ToolMessage, **kwargs)
