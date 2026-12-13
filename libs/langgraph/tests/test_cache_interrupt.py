import pytest
from langgraph.cache.memory import InMemoryCache
from langgraph.checkpoint.memory import InMemorySaver
from typing_extensions import TypedDict

from langgraph.graph import START, StateGraph
from langgraph.types import CachePolicy, Command, interrupt


class _State(TypedDict):
    x: int
    out: str


def _build_direct_graph():
    def approve(state: _State) -> dict[str, str]:
        decision = interrupt("Approve?")
        return {"out": f"decision={decision}"}

    return (
        StateGraph(_State)
        .add_node("approve", approve, cache_policy=CachePolicy(ttl=60))
        .add_edge(START, "approve")
        .compile(checkpointer=InMemorySaver(), cache=InMemoryCache())
    )


def _build_subgraph_parent(subgraph_checkpointer: bool | None):
    def inner(state: _State) -> dict[str, str]:
        decision = interrupt("Approve?")
        return {"out": f"decision={decision}"}

    subgraph = (
        StateGraph(_State)
        .add_node("inner", inner)
        .add_edge(START, "inner")
        .compile(checkpointer=subgraph_checkpointer)
    )
    return (
        StateGraph(_State)
        .add_node("sub", subgraph, cache_policy=CachePolicy(ttl=60))
        .add_edge(START, "sub")
        .compile(checkpointer=InMemorySaver(), cache=InMemoryCache())
    )


@pytest.mark.parametrize("durability", ["sync", "exit"])
def test_sync_cache_policy_interrupt_does_not_leak_resume(durability: str) -> None:
    graph = _build_direct_graph()

    t1 = {"configurable": {"thread_id": "t1"}}
    t2 = {"configurable": {"thread_id": "t2"}}
    t3 = {"configurable": {"thread_id": "t3"}}

    p1 = graph.invoke({"x": 1, "out": ""}, t1, durability=durability)
    p2 = graph.invoke({"x": 1, "out": ""}, t2, durability=durability)
    assert "__interrupt__" in p1
    assert "__interrupt__" in p2

    r1 = graph.invoke(Command(resume="APPROVED"), t1, durability=durability)
    r2 = graph.invoke(Command(resume="REJECTED"), t2, durability=durability)
    assert r1["out"] == "decision=APPROVED"
    assert r2["out"] == "decision=REJECTED"

    # A new thread starting after t1/t2 resumed must still pause at interrupt()
    p3 = graph.invoke({"x": 1, "out": ""}, t3, durability=durability)
    assert "__interrupt__" in p3
    r3 = graph.invoke(Command(resume="DEFERRED"), t3, durability=durability)
    assert r3["out"] == "decision=DEFERRED"


@pytest.mark.anyio
@pytest.mark.parametrize("durability", ["sync", "exit"])
async def test_async_cache_policy_interrupt_does_not_leak_resume(
    durability: str,
) -> None:
    graph = _build_direct_graph()

    t1 = {"configurable": {"thread_id": "t1"}}
    t2 = {"configurable": {"thread_id": "t2"}}
    t3 = {"configurable": {"thread_id": "t3"}}

    p1 = await graph.ainvoke({"x": 1, "out": ""}, t1, durability=durability)
    p2 = await graph.ainvoke({"x": 1, "out": ""}, t2, durability=durability)
    assert "__interrupt__" in p1
    assert "__interrupt__" in p2

    r1 = await graph.ainvoke(Command(resume="APPROVED"), t1, durability=durability)
    r2 = await graph.ainvoke(Command(resume="REJECTED"), t2, durability=durability)
    assert r1["out"] == "decision=APPROVED"
    assert r2["out"] == "decision=REJECTED"

    p3 = await graph.ainvoke({"x": 1, "out": ""}, t3, durability=durability)
    assert "__interrupt__" in p3
    r3 = await graph.ainvoke(Command(resume="DEFERRED"), t3, durability=durability)
    assert r3["out"] == "decision=DEFERRED"


@pytest.mark.parametrize("subgraph_checkpointer", [None, True])
def test_sync_cached_subgraph_interrupt_does_not_bypass(
    subgraph_checkpointer: bool | None,
) -> None:
    graph = _build_subgraph_parent(subgraph_checkpointer)

    t1 = {"configurable": {"thread_id": "s1"}}
    t2 = {"configurable": {"thread_id": "s2"}}

    p1 = graph.invoke({"x": 1, "out": ""}, t1)
    assert "__interrupt__" in p1
    r1 = graph.invoke(Command(resume="APPROVED"), t1)
    assert r1["out"] == "decision=APPROVED"

    p2 = graph.invoke({"x": 1, "out": ""}, t2)
    assert "__interrupt__" in p2
    r2 = graph.invoke(Command(resume="REJECTED"), t2)
    assert r2["out"] == "decision=REJECTED"


@pytest.mark.anyio
@pytest.mark.parametrize("subgraph_checkpointer", [None, True])
async def test_async_cached_subgraph_interrupt_does_not_bypass(
    subgraph_checkpointer: bool | None,
) -> None:
    graph = _build_subgraph_parent(subgraph_checkpointer)

    t1 = {"configurable": {"thread_id": "as1"}}
    t2 = {"configurable": {"thread_id": "as2"}}

    p1 = await graph.ainvoke({"x": 1, "out": ""}, t1)
    assert "__interrupt__" in p1
    r1 = await graph.ainvoke(Command(resume="APPROVED"), t1)
    assert r1["out"] == "decision=APPROVED"

    p2 = await graph.ainvoke({"x": 1, "out": ""}, t2)
    assert "__interrupt__" in p2
    r2 = await graph.ainvoke(Command(resume="REJECTED"), t2)
    assert r2["out"] == "decision=REJECTED"


def test_cached_non_interrupt_node_still_caches() -> None:
    calls = 0

    def compute(state: _State) -> dict[str, str]:
        nonlocal calls
        calls += 1
        return {"out": f"val={state['x'] * 2}"}

    graph = (
        StateGraph(_State)
        .add_node("compute", compute, cache_policy=CachePolicy(ttl=60))
        .add_edge(START, "compute")
        .compile(checkpointer=InMemorySaver(), cache=InMemoryCache())
    )

    r1 = graph.invoke({"x": 5, "out": ""}, {"configurable": {"thread_id": "c1"}})
    r2 = graph.invoke({"x": 5, "out": ""}, {"configurable": {"thread_id": "c2"}})
    assert r1["out"] == "val=10"
    assert r2["out"] == "val=10"
    assert calls == 1
