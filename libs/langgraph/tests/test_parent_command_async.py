from __future__ import annotations

import pytest
from langchain_core.runnables import RunnableConfig
from typing_extensions import TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

pytestmark = pytest.mark.anyio


class ParentCommandState(TypedDict):
    x: int


async def test_parent_command_from_nested_subgraph() -> None:
    class ParentState(TypedDict):
        jump_from_idx: int

    class ChildState(TypedDict):
        jump: bool

    child_builder: StateGraph[ChildState] = StateGraph(ChildState)

    async def child_node(state: ChildState) -> Command | ChildState:
        if state["jump"]:
            return Command(graph=Command.PARENT, goto="parent_second")
        return state

    child_builder.add_node("node", child_node)
    child_builder.add_edge(START, "node")

    child_0 = child_builder.compile()
    child_1 = child_builder.compile()

    parent_builder: StateGraph[ParentState] = StateGraph(ParentState)

    async def parent_first(state: ParentState, config: RunnableConfig) -> ParentState:
        await child_0.ainvoke({"jump": state["jump_from_idx"] == 1}, config)
        if state["jump_from_idx"] == 1:
            raise AssertionError("Shouldn't be here")

        await child_1.ainvoke({"jump": state["jump_from_idx"] == 2}, config)
        if state["jump_from_idx"] == 2:
            raise AssertionError("Shouldn't be here")

        return state

    async def parent_second(state: ParentState) -> ParentState:
        return state

    parent_builder.add_node("parent_first", parent_first)
    parent_builder.add_node("parent_second", parent_second)
    parent_builder.add_edge(START, "parent_first")
    parent_builder.add_edge("parent_second", END)

    graph = parent_builder.compile().with_config(recursion_limit=10)

    assert await graph.ainvoke({"jump_from_idx": 1}) == {"jump_from_idx": 1}
    assert await graph.ainvoke({"jump_from_idx": 2}) == {"jump_from_idx": 2}


async def test_parent_command_runs_async_conditional_edge() -> None:
    async def child_node(state: ParentCommandState) -> Command:
        return Command(graph=Command.PARENT, update={"x": 99})

    child = (
        StateGraph(ParentCommandState)
        .add_node("child", child_node)
        .add_edge(START, "child")
        .compile()
    )
    routed_states: list[int] = []

    async def async_router(state: ParentCommandState) -> str:
        routed_states.append(state["x"])
        return END

    parent = (
        StateGraph(ParentCommandState)
        .add_node("sub", child)
        .add_edge(START, "sub")
        .add_conditional_edges("sub", async_router)
        .compile()
    )

    assert await parent.ainvoke({"x": 1}) == {"x": 99}
    assert routed_states == [99]
