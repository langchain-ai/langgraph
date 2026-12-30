import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from typing_extensions import TypedDict

from langgraph._internal._constants import CONFIG_KEY_STRICT_RESUME
from langgraph.errors import UnknownInterruptError
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, Durability, interrupt

pytestmark = pytest.mark.anyio


class ApprovalState(TypedDict):
    approved: bool
    receipt: str


def _build_approval_graph(saver: InMemorySaver, charges: list[int]):
    async def approval(state: ApprovalState):
        ok = interrupt("approve?")
        return {"approved": ok}

    async def charge(state: ApprovalState):
        await asyncio.sleep(0.01)
        charges.append(1)
        return {"receipt": f"rcpt-{len(charges)}"}

    return (
        StateGraph(ApprovalState)
        .add_node("approval", approval)
        .add_node("charge", charge)
        .add_edge(START, "approval")
        .add_edge("approval", "charge")
        .add_edge("charge", END)
        .compile(checkpointer=saver)
    )


async def test_concurrent_async_resume_rejected(durability: Durability) -> None:
    charges: list[int] = []
    saver = InMemorySaver()
    graph = _build_approval_graph(saver, charges)
    config = {"configurable": {"thread_id": "t1"}}

    await graph.ainvoke(
        {"approved": False, "receipt": ""}, config, durability=durability
    )

    results = await asyncio.gather(
        graph.ainvoke(Command(resume=True), config, durability=durability),
        graph.ainvoke(Command(resume=True), config, durability=durability),
        return_exceptions=True,
    )

    successes = [r for r in results if not isinstance(r, BaseException)]
    errors = [r for r in results if isinstance(r, BaseException)]
    assert successes == [{"approved": True, "receipt": "rcpt-1"}]
    assert len(errors) == 1
    assert isinstance(errors[0], RuntimeError)
    assert "Concurrent Command(resume=...) on thread_id 't1'" in str(errors[0])
    assert len(charges) == 1


async def test_concurrent_async_resume_different_values() -> None:
    executions: list[bool] = []
    saver = InMemorySaver()

    async def approval(state: ApprovalState):
        ok = interrupt("approve?")
        return {"approved": ok}

    async def charge(state: ApprovalState):
        await asyncio.sleep(0.01)
        executions.append(state["approved"])
        return {"receipt": f"rcpt-{len(executions)}"}

    graph = (
        StateGraph(ApprovalState)
        .add_node("approval", approval)
        .add_node("charge", charge)
        .add_edge(START, "approval")
        .add_edge("approval", "charge")
        .add_edge("charge", END)
        .compile(checkpointer=saver)
    )
    config = {"configurable": {"thread_id": "t-diff"}}
    await graph.ainvoke({"approved": False, "receipt": ""}, config)

    results = await asyncio.gather(
        graph.ainvoke(Command(resume=True), config),
        graph.ainvoke(Command(resume=False), config),
        return_exceptions=True,
    )

    successes = [r for r in results if not isinstance(r, BaseException)]
    errors = [r for r in results if isinstance(r, BaseException)]
    assert len(successes) == 1
    assert successes[0]["receipt"] == "rcpt-1"
    assert len(errors) == 1
    assert isinstance(errors[0], RuntimeError)
    assert "Concurrent Command(resume=...) on thread_id 't-diff'" in str(errors[0])
    assert len(executions) == 1


async def test_concurrent_async_resume_two_interrupt_graph() -> None:
    class TwoStepState(TypedDict):
        step1_ok: bool
        step2_ok: bool
        receipt: str

    charges: list[int] = []
    saver = InMemorySaver()

    async def step1(state: TwoStepState):
        await asyncio.sleep(0.01)
        ok = interrupt("step1?")
        return {"step1_ok": ok}

    async def step2(state: TwoStepState):
        await asyncio.sleep(0.01)
        ok = interrupt("step2?")
        return {"step2_ok": ok}

    async def charge(state: TwoStepState):
        charges.append(1)
        return {"receipt": f"rcpt-{len(charges)}"}

    graph = (
        StateGraph(TwoStepState)
        .add_node("step1", step1)
        .add_node("step2", step2)
        .add_node("charge", charge)
        .add_edge(START, "step1")
        .add_edge("step1", "step2")
        .add_edge("step2", "charge")
        .add_edge("charge", END)
        .compile(checkpointer=saver)
    )
    config = {"configurable": {"thread_id": "t-two-step"}}
    await graph.ainvoke({"step1_ok": False, "step2_ok": False, "receipt": ""}, config)

    results = await asyncio.gather(
        graph.ainvoke(Command(resume=True), config),
        graph.ainvoke(Command(resume=True), config),
        return_exceptions=True,
    )

    successes = [r for r in results if not isinstance(r, BaseException)]
    errors = [r for r in results if isinstance(r, BaseException)]
    assert len(successes) == 1
    assert len(errors) == 1
    assert isinstance(errors[0], RuntimeError)
    assert "Concurrent Command(resume=...)" in str(errors[0])
    assert len(charges) == 0

    state = await graph.aget_state(config)
    assert len(state.interrupts) == 1
    assert state.interrupts[0].value == "step2?"

    final = await graph.ainvoke(Command(resume=True), config)
    assert final == {"step1_ok": True, "step2_ok": True, "receipt": "rcpt-1"}
    assert len(charges) == 1


async def test_sequential_resume_after_completion() -> None:
    charges: list[int] = []
    saver = InMemorySaver()
    graph = _build_approval_graph(saver, charges)
    config = {"configurable": {"thread_id": "t-seq"}}

    await graph.ainvoke({"approved": False, "receipt": ""}, config)

    first = await graph.ainvoke(Command(resume=True), config)
    second = await graph.ainvoke(Command(resume=True), config)

    assert first == {"approved": True, "receipt": "rcpt-1"}
    assert second == {"approved": True, "receipt": "rcpt-1"}
    assert len(charges) == 1


async def test_concurrent_resumes_different_threads_run_in_parallel() -> None:
    saver = InMemorySaver()
    both_entered = asyncio.Event()
    entered_count = 0

    async def node(state: ApprovalState):
        nonlocal entered_count
        ok = interrupt("approve?")
        entered_count += 1
        if entered_count == 2:
            both_entered.set()
        await asyncio.wait_for(both_entered.wait(), timeout=2.0)
        return {"approved": ok, "receipt": "ok"}

    graph = (
        StateGraph(ApprovalState)
        .add_node("node", node)
        .add_edge(START, "node")
        .add_edge("node", END)
        .compile(checkpointer=saver)
    )

    cfg1 = {"configurable": {"thread_id": "thread-a"}}
    cfg2 = {"configurable": {"thread_id": "thread-b"}}
    await graph.ainvoke({"approved": False, "receipt": ""}, cfg1)
    await graph.ainvoke({"approved": False, "receipt": ""}, cfg2)

    res1, res2 = await asyncio.gather(
        graph.ainvoke(Command(resume=True), cfg1),
        graph.ainvoke(Command(resume=True), cfg2),
    )
    assert res1 == {"approved": True, "receipt": "ok"}
    assert res2 == {"approved": True, "receipt": "ok"}


async def test_concurrent_resumes_same_thread_different_checkpointers() -> None:
    both_entered = asyncio.Event()
    entered_count = 0

    def make_graph(saver: InMemorySaver):
        async def node(state: ApprovalState):
            nonlocal entered_count
            ok = interrupt("approve?")
            entered_count += 1
            if entered_count == 2:
                both_entered.set()
            await asyncio.wait_for(both_entered.wait(), timeout=2.0)
            return {"approved": ok, "receipt": "ok"}

        return (
            StateGraph(ApprovalState)
            .add_node("node", node)
            .add_edge(START, "node")
            .add_edge("node", END)
            .compile(checkpointer=saver)
        )

    graph1 = make_graph(InMemorySaver())
    graph2 = make_graph(InMemorySaver())
    cfg = {"configurable": {"thread_id": "shared-thread-id"}}

    await graph1.ainvoke({"approved": False, "receipt": ""}, cfg)
    await graph2.ainvoke({"approved": False, "receipt": ""}, cfg)

    res1, res2 = await asyncio.gather(
        graph1.ainvoke(Command(resume=True), cfg),
        graph2.ainvoke(Command(resume=True), cfg),
    )
    assert res1 == {"approved": True, "receipt": "ok"}
    assert res2 == {"approved": True, "receipt": "ok"}


async def test_claim_released_after_node_failure() -> None:
    saver = InMemorySaver()
    should_fail = True

    async def node(state: ApprovalState):
        ok = interrupt("approve?")
        if should_fail:
            raise ValueError("transient downstream failure")
        return {"approved": ok, "receipt": "recovered"}

    graph = (
        StateGraph(ApprovalState)
        .add_node("node", node)
        .add_edge(START, "node")
        .add_edge("node", END)
        .compile(checkpointer=saver)
    )
    config = {"configurable": {"thread_id": "t-node-fail"}}
    await graph.ainvoke({"approved": False, "receipt": ""}, config)

    with pytest.raises(ValueError, match="transient downstream failure"):
        await graph.ainvoke(Command(resume=True), config)

    should_fail = False
    result = await graph.ainvoke(Command(resume=True), config)
    assert result == {"approved": True, "receipt": "recovered"}


async def test_claim_released_after_first_error_strict_resume() -> None:
    saver = InMemorySaver()
    charges: list[int] = []
    graph = _build_approval_graph(saver, charges)
    config = {
        "configurable": {
            "thread_id": "t-strict-fail",
            CONFIG_KEY_STRICT_RESUME: True,
        }
    }
    await graph.ainvoke({"approved": False, "receipt": ""}, config)

    bogus_id = "0" * 32
    with pytest.raises(UnknownInterruptError, match=bogus_id):
        await graph.ainvoke(Command(resume={bogus_id: True}), config)

    (pending,) = (await graph.aget_state(config)).interrupts
    result = await graph.ainvoke(Command(resume={pending.id: True}), config)
    assert result == {"approved": True, "receipt": "rcpt-1"}
    assert len(charges) == 1


def test_concurrent_sync_resume_rejected(durability: Durability) -> None:
    saver = InMemorySaver()
    charges: list[int] = []
    entered_charge = threading.Event()
    release_charge = threading.Event()

    def approval(state: ApprovalState):
        ok = interrupt("approve?")
        return {"approved": ok}

    def charge(state: ApprovalState):
        entered_charge.set()
        assert release_charge.wait(timeout=5.0)
        charges.append(1)
        return {"receipt": f"rcpt-{len(charges)}"}

    graph = (
        StateGraph(ApprovalState)
        .add_node("approval", approval)
        .add_node("charge", charge)
        .add_edge(START, "approval")
        .add_edge("approval", "charge")
        .add_edge("charge", END)
        .compile(checkpointer=saver)
    )
    config = {"configurable": {"thread_id": "t-sync"}}
    graph.invoke({"approved": False, "receipt": ""}, config, durability=durability)

    with ThreadPoolExecutor(max_workers=2) as pool:
        fut1 = pool.submit(
            graph.invoke, Command(resume=True), config, durability=durability
        )
        assert entered_charge.wait(timeout=5.0)
        fut2 = pool.submit(
            graph.invoke, Command(resume=True), config, durability=durability
        )
        with pytest.raises(
            RuntimeError,
            match="Concurrent Command\\(resume=\\.\\.\\.\\) on thread_id 't-sync'",
        ):
            fut2.result(timeout=5.0)
        release_charge.set()
        assert fut1.result(timeout=5.0) == {"approved": True, "receipt": "rcpt-1"}

    assert len(charges) == 1


async def test_subgraph_interrupt_resume_and_concurrent_rejection() -> None:
    class SubState(TypedDict):
        approved: bool

    class ParentState(TypedDict):
        approved: bool
        receipt: str

    charges: list[int] = []
    saver = InMemorySaver()

    async def sub_approval(state: SubState):
        ok = interrupt("sub approve?")
        return {"approved": ok}

    subgraph = (
        StateGraph(SubState)
        .add_node("sub_approval", sub_approval)
        .add_edge(START, "sub_approval")
        .add_edge("sub_approval", END)
        .compile()
    )

    async def charge(state: ParentState):
        await asyncio.sleep(0.01)
        charges.append(1)
        return {"receipt": f"rcpt-{len(charges)}"}

    graph = (
        StateGraph(ParentState)
        .add_node("sub", subgraph)
        .add_node("charge", charge)
        .add_edge(START, "sub")
        .add_edge("sub", "charge")
        .add_edge("charge", END)
        .compile(checkpointer=saver)
    )
    config = {"configurable": {"thread_id": "t-subgraph"}}
    await graph.ainvoke({"approved": False, "receipt": ""}, config)

    results = await asyncio.gather(
        graph.ainvoke(Command(resume=True), config),
        graph.ainvoke(Command(resume=True), config),
        return_exceptions=True,
    )

    successes = [r for r in results if not isinstance(r, BaseException)]
    errors = [r for r in results if isinstance(r, BaseException)]
    assert successes == [{"approved": True, "receipt": "rcpt-1"}]
    assert len(errors) == 1
    assert isinstance(errors[0], RuntimeError)
    assert "Concurrent Command(resume=...) on thread_id 't-subgraph'" in str(errors[0])
    assert len(charges) == 1
