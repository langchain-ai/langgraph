from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import (
    TYPE_CHECKING,
    Annotated,
    Any,
    Literal,
    NewType,
    NotRequired,
    Optional,
    Required,
    Union,
)

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from pydantic import BaseModel
from typing_extensions import TypedDict

from langgraph._internal import _serde
from langgraph._internal._serde import (
    collect_allowlist_from_schemas,
    curated_core_allowlist,
)
from langgraph.graph import END, START, StateGraph


class Color(Enum):
    RED = "red"
    BLUE = "blue"


@dataclass
class InnerDataclass:
    value: int


class InnerModel(BaseModel):
    name: str


@dataclass
class Node:
    value: int
    child: Node | None = None


if TYPE_CHECKING:

    class MissingType:
        pass


@dataclass
class MissingRefDataclass:
    payload: MissingType


class Payload(TypedDict):
    item: InnerDataclass
    maybe: NotRequired[InnerModel]
    required: Required[str]


@dataclass
class NestedDataclass:
    inner: InnerDataclass
    items: list[InnerModel]
    mapping: dict[str, InnerDataclass]
    optional: InnerModel | None
    union: InnerDataclass | InnerModel
    queue: deque[InnerDataclass]
    frozen: frozenset[InnerModel]


AnnotatedList = Annotated[list[InnerDataclass], "meta"]
UserId = NewType("UserId", int)


class DummyChannel:
    @property
    def ValueType(self) -> type[InnerDataclass]:
        return InnerDataclass

    @property
    def UpdateType(self) -> type[InnerModel]:
        return InnerModel


def test_curated_core_allowlist_includes_messages() -> None:
    try:
        from langchain_core.messages import BaseMessage  # noqa: PLC0415
    except Exception:
        pytest.skip("langchain_core not available")
    allowlist = curated_core_allowlist()
    assert (BaseMessage.__module__, BaseMessage.__name__) in allowlist


def test_collect_allowlist_basic_models() -> None:
    allowlist = collect_allowlist_from_schemas(
        schemas=[InnerDataclass, InnerModel, Color]
    )
    assert (InnerDataclass.__module__, InnerDataclass.__name__) in allowlist
    assert (InnerModel.__module__, InnerModel.__name__) in allowlist
    assert (Color.__module__, Color.__name__) in allowlist


def test_collect_allowlist_nested_containers() -> None:
    allowlist = collect_allowlist_from_schemas(schemas=[NestedDataclass])
    assert (NestedDataclass.__module__, NestedDataclass.__name__) in allowlist
    assert (InnerDataclass.__module__, InnerDataclass.__name__) in allowlist
    assert (InnerModel.__module__, InnerModel.__name__) in allowlist


def test_collect_allowlist_annotated_and_union() -> None:
    allowlist = collect_allowlist_from_schemas(
        schemas=[AnnotatedList, InnerModel | None, InnerDataclass | None]
    )
    assert (InnerDataclass.__module__, InnerDataclass.__name__) in allowlist
    assert (InnerModel.__module__, InnerModel.__name__) in allowlist


def test_collect_allowlist_literal_and_any() -> None:
    allowlist = collect_allowlist_from_schemas(schemas=[Any, Literal["a"]])
    assert allowlist == set()


def test_collect_allowlist_typeddict_fields_only() -> None:
    allowlist = collect_allowlist_from_schemas(schemas=[Payload])
    assert (InnerDataclass.__module__, InnerDataclass.__name__) in allowlist
    assert (InnerModel.__module__, InnerModel.__name__) in allowlist
    assert (Payload.__module__, Payload.__name__) not in allowlist


def test_collect_allowlist_forward_refs() -> None:
    allowlist = collect_allowlist_from_schemas(schemas=[Node])
    assert (Node.__module__, Node.__name__) in allowlist


def test_collect_allowlist_missing_forward_ref() -> None:
    allowlist = collect_allowlist_from_schemas(schemas=[MissingRefDataclass])
    assert allowlist == {(MissingRefDataclass.__module__, MissingRefDataclass.__name__)}


def test_collect_allowlist_newtype_supertype() -> None:
    allowlist = collect_allowlist_from_schemas(schemas=[UserId])
    assert allowlist == set()


def test_collect_allowlist_channels() -> None:
    channels = {"a": DummyChannel(), "b": DummyChannel()}
    allowlist = collect_allowlist_from_schemas(channels=channels)
    assert (InnerDataclass.__module__, InnerDataclass.__name__) in allowlist
    assert (InnerModel.__module__, InnerModel.__name__) in allowlist


def test_collect_allowlist_pep604_union() -> None:
    schema = InnerDataclass | InnerModel
    allowlist = collect_allowlist_from_schemas(schemas=[schema])
    assert (InnerDataclass.__module__, InnerDataclass.__name__) in allowlist
    assert (InnerModel.__module__, InnerModel.__name__) in allowlist


def test_collect_allowlist_typing_union_optional() -> None:
    typing_optional = Optional[InnerDataclass]  # noqa: UP045
    typing_union = Union[InnerDataclass, InnerModel]  # noqa: UP007
    allowlist = collect_allowlist_from_schemas(schemas=[typing_optional, typing_union])
    assert (InnerDataclass.__module__, InnerDataclass.__name__) in allowlist
    assert (InnerModel.__module__, InnerModel.__name__) in allowlist


class _Animal(BaseModel):
    name: str


class _Dog(_Animal):
    good_boy: bool = True


class _TypedDictPetState(TypedDict):
    pet: _Animal


class _PydanticPetState(BaseModel):
    pet: _Animal


@pytest.mark.parametrize("schema", [_TypedDictPetState, _PydanticPetState])
def test_strict_msgpack_resume_preserves_state_subclass(
    schema: type[Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_serde, "STRICT_MSGPACK_ENABLED", True)
    observed: list[Any] = []

    def make(_state: Any) -> dict[str, Any]:
        return {"pet": _Dog(name="rex", good_boy=True)}

    def use(state: Any) -> dict[str, Any]:
        pet = state.pet if isinstance(state, BaseModel) else state["pet"]
        observed.append(pet)
        return {}

    builder = StateGraph(schema)
    builder.add_node("make", make)
    builder.add_node("use", use)
    builder.add_edge(START, "make")
    builder.add_edge("make", "use")
    builder.add_edge("use", END)

    saver = InMemorySaver(serde=JsonPlusSerializer(allowed_msgpack_modules=None))
    app = builder.compile(checkpointer=saver, interrupt_before=["use"])
    cfg = {"configurable": {"thread_id": f"t-{schema.__name__}"}}

    app.invoke({"pet": _Animal(name="x")}, cfg)
    app.invoke(None, cfg)

    assert len(observed) == 1
    assert isinstance(observed[0], _Dog)
    assert observed[0].good_boy is True


@pytest.mark.anyio
async def test_strict_msgpack_aresume_preserves_state_subclass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(_serde, "STRICT_MSGPACK_ENABLED", True)
    observed: list[Any] = []

    def make(_state: Any) -> dict[str, Any]:
        return {"pet": _Dog(name="rex", good_boy=True)}

    def use(state: Any) -> dict[str, Any]:
        observed.append(state["pet"])
        return {}

    builder = StateGraph(_TypedDictPetState)
    builder.add_node("make", make)
    builder.add_node("use", use)
    builder.add_edge(START, "make")
    builder.add_edge("make", "use")
    builder.add_edge("use", END)

    saver = InMemorySaver(serde=JsonPlusSerializer(allowed_msgpack_modules=None))
    app = builder.compile(checkpointer=saver, interrupt_before=["use"])
    cfg = {"configurable": {"thread_id": "t-async"}}

    await app.ainvoke({"pet": _Animal(name="x")}, cfg)
    await app.ainvoke(None, cfg)

    assert len(observed) == 1
    assert isinstance(observed[0], _Dog)
    assert observed[0].good_boy is True
