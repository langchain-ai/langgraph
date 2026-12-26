"""Regression tests for concurrent `PregelLoop.put_writes` races (#8115, #9676)."""

from __future__ import annotations

import asyncio
import concurrent.futures
import copy
import pickle
import threading
import time
from typing import Annotated, Any
from unittest.mock import patch

import pytest
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from typing_extensions import TypedDict

import langgraph.pregel._loop as pregel_loop_mod
from langgraph._internal._constants import (
    ERROR,
    ERROR_SOURCE_NODE,
    NULL_TASK_ID,
    RESUME,
    TASKS,
)
from langgraph.channels.untracked_value import UntrackedValue
from langgraph.graph import END, START, StateGraph
from langgraph.pregel._algo import _scratchpad
from langgraph.pregel._loop import AsyncPregelLoop, SyncPregelLoop
from langgraph.types import Command, Durability, PregelExecutableTask, Send, interrupt

pytestmark = pytest.mark.anyio


class _SlowList(list):
    """List subclass that widens the `__iter__` race window without dropping items."""

    def __init__(self, items: Any = (), *, delay: float = 0.02) -> None:
        super().__init__(items)
        self._delay = delay

    def __iter__(self):
        items = list(super().__iter__())
        yield from items
        time.sleep(self._delay)


class _SlowWriteSaver(InMemorySaver):
    """Checkpointer whose `put_writes`/`aput_writes` pause briefly so futures stay pending."""

    def __init__(self, delay: float = 0.02) -> None:
        super().__init__()
        self._delay = delay

    def put_writes(
        self,
        config: RunnableConfig,
        writes: Any,
        task_id: str,
        task_path: str = "",
    ) -> None:
        time.sleep(self._delay)
        super().put_writes(config, writes, task_id, task_path)

    async def aput_writes(
        self,
        config: RunnableConfig,
        writes: Any,
        task_id: str,
        task_path: str = "",
    ) -> None:
        await asyncio.sleep(self._delay)
        await super().aput_writes(config, writes, task_id, task_path)


def _make_simple_graph() -> Any:
    class State(TypedDict):
        out: int

    builder = StateGraph(State)
    builder.add_node("n", lambda s: {"out": s.get("out", 0)})
    builder.add_edge(START, "n")
    builder.add_edge("n", END)
    return builder.compile()


def test_put_writes_concurrent_distinct_and_retry() -> None:
    """Concurrent `put_writes` for distinct tasks must not drop writes; retries replace."""
    compiled = _make_simple_graph()
    config: RunnableConfig = {
        "configurable": {"thread_id": "t-concurrent"},
        "recursion_limit": 25,
    }
    n_threads = 4
    barrier = threading.Barrier(n_threads)
    errors: list[BaseException] = []

    with SyncPregelLoop(
        {"out": 0},
        stream=None,
        config=config,
        store=None,
        cache=None,
        checkpointer=InMemorySaver(),
        nodes=compiled.nodes,
        specs=compiled.channels,
        input_keys=compiled.input_channels,
        output_keys=compiled.output_channels,
        stream_keys=compiled.stream_channels,
        trigger_to_nodes=compiled.trigger_to_nodes,
        durability="sync",
    ) as loop:
        loop.checkpoint_pending_writes = _SlowList(
            loop.checkpoint_pending_writes, delay=0.02
        )

        def worker(idx: int) -> None:
            try:
                barrier.wait(timeout=5)
                loop.put_writes(f"t{idx}", [("out", idx)])
            except BaseException as exc:  # pragma: no cover - captured for assertion
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(n_threads)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)

        assert not errors
        recorded = {
            tid: val
            for tid, chan, val in loop.checkpoint_pending_writes
            if chan == "out"
        }
        assert recorded == {f"t{i}": i for i in range(n_threads)}

        # Retrying one task replaces only that task's writes without disturbing siblings.
        loop.put_writes("t1", [("out", 99)])
        recorded_after_retry = {
            tid: val
            for tid, chan, val in loop.checkpoint_pending_writes
            if chan == "out"
        }
        assert recorded_after_retry == {"t0": 0, "t1": 99, "t2": 2, "t3": 3}


def test_get_null_resume_consume_not_resurrected_by_concurrent_put_writes() -> None:
    """`get_null_resume(consume=True)` must not race with sibling `put_writes`."""

    class State(TypedDict):
        u: Annotated[str, UntrackedValue]
        out: int

    builder = StateGraph(State)
    builder.add_node("node", lambda s: {"out": 1})
    builder.add_edge(START, "node")
    builder.add_edge("node", END)
    compiled = builder.compile()

    config: RunnableConfig = {
        "configurable": {"thread_id": "t-null-resume"},
        "recursion_limit": 25,
    }
    entered_put_writes = threading.Event()
    consumed: list[Any] = []
    errors: list[BaseException] = []
    real_sanitize = pregel_loop_mod.sanitize_untracked_values_in_send

    def delayed_sanitize(value: Any, channels: Any) -> Any:
        entered_put_writes.set()
        time.sleep(0.05)
        return real_sanitize(value, channels)

    with SyncPregelLoop(
        {"out": 0},
        stream=None,
        config=config,
        store=None,
        cache=None,
        checkpointer=InMemorySaver(),
        nodes=compiled.nodes,
        specs=compiled.channels,
        input_keys=compiled.input_channels,
        output_keys=compiled.output_channels,
        stream_keys=compiled.stream_channels,
        trigger_to_nodes=compiled.trigger_to_nodes,
        durability="sync",
    ) as loop:
        loop.put_writes(NULL_TASK_ID, [(RESUME, "approved")])
        scratchpad = _scratchpad(
            None,
            loop.checkpoint_pending_writes,
            "call-task",
            "ns",
            None,
            loop.step,
            loop.stop,
        )

        def run_sibling_put_writes() -> None:
            try:
                loop.put_writes("sibling", [(TASKS, Send("node", {"out": 1}))])
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)

        def run_consume() -> None:
            try:
                assert entered_put_writes.wait(timeout=5)
                consumed.append(scratchpad.get_null_resume(consume=True))
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)

        with patch.object(
            pregel_loop_mod, "sanitize_untracked_values_in_send", delayed_sanitize
        ):
            t1 = threading.Thread(target=run_sibling_put_writes)
            t2 = threading.Thread(target=run_consume)
            t1.start()
            t2.start()
            t1.join(timeout=10)
            t2.join(timeout=10)

        assert not errors
        assert consumed == ["approved"]
        assert not any(
            w[0] == NULL_TASK_ID and w[1] == RESUME
            for w in loop.checkpoint_pending_writes
        )
        assert any(w[0] == "sibling" for w in loop.checkpoint_pending_writes)


@pytest.mark.parametrize("durability", ["exit", "sync"])
def test_parallel_interrupts_durability_no_loss_or_double_exec(
    durability: Durability,
) -> None:
    """Parallel `interrupt()` nodes with slow list iteration never lose or replay approvals."""

    class State(TypedDict):
        a: str
        b: str
        c: str

    exec_counts = {"a": 0, "b": 0, "c": 0}

    def make_node(name: str):
        def node(state: State) -> dict[str, str]:
            ans = interrupt(name)
            exec_counts[name] += 1
            return {name: ans}

        return node

    builder = StateGraph(State)
    for name in ("a", "b", "c"):
        builder.add_node(name, make_node(name))
        builder.add_edge(START, name)
        builder.add_edge(name, END)

    graph = builder.compile(checkpointer=InMemorySaver())
    config: RunnableConfig = {"configurable": {"thread_id": f"hitl-{durability}"}}

    orig_tick = SyncPregelLoop.tick

    def slow_tick(self: SyncPregelLoop) -> bool:
        if not isinstance(self.checkpoint_pending_writes, _SlowList):
            self.checkpoint_pending_writes = _SlowList(
                self.checkpoint_pending_writes, delay=0.02
            )
        return orig_tick(self)

    with patch.object(SyncPregelLoop, "tick", slow_tick):
        res = graph.invoke({"a": "", "b": "", "c": ""}, config, durability=durability)
        interrupts = res.get("__interrupt__", [])
        assert {i.value for i in interrupts} == {"a", "b", "c"}

        seen_approved: set[str] = set()
        while interrupts := res.get("__interrupt__", []):
            pending = interrupts[0]
            assert pending.value not in seen_approved, (
                f"Already-approved interrupt {pending.value!r} was re-prompted"
            )
            seen_approved.add(pending.value)
            res = graph.invoke(
                Command(resume={pending.id: f"ok-{pending.value}"}),
                config,
                durability=durability,
            )

    assert res == {"a": "ok-a", "b": "ok-b", "c": "ok-c"}
    assert exec_counts == {"a": 1, "b": 1, "c": 1}


@pytest.mark.parametrize("durability", ["exit", "sync"])
async def test_parallel_interrupts_durability_no_loss_or_double_exec_async(
    durability: Durability,
) -> None:
    """Async parallel `interrupt()` nodes never lose or replay approvals."""

    class State(TypedDict):
        a: str
        b: str
        c: str

    exec_counts = {"a": 0, "b": 0, "c": 0}

    def make_node(name: str):
        async def node(state: State) -> dict[str, str]:
            ans = interrupt(name)
            exec_counts[name] += 1
            return {name: ans}

        return node

    builder = StateGraph(State)
    for name in ("a", "b", "c"):
        builder.add_node(name, make_node(name))
        builder.add_edge(START, name)
        builder.add_edge(name, END)

    graph = builder.compile(checkpointer=InMemorySaver())
    config: RunnableConfig = {"configurable": {"thread_id": f"ahitl-{durability}"}}

    orig_aenter = AsyncPregelLoop.__aenter__

    async def slow_aenter(self: AsyncPregelLoop) -> AsyncPregelLoop:
        res = await orig_aenter(self)
        res.checkpoint_pending_writes = _SlowList(
            res.checkpoint_pending_writes, delay=0.01
        )
        return res

    with patch.object(AsyncPregelLoop, "__aenter__", slow_aenter):
        res = await graph.ainvoke(
            {"a": "", "b": "", "c": ""}, config, durability=durability
        )
        interrupts = res.get("__interrupt__", [])
        assert {i.value for i in interrupts} == {"a", "b", "c"}

        seen_approved: set[str] = set()
        while interrupts := res.get("__interrupt__", []):
            pending = interrupts[0]
            assert pending.value not in seen_approved, (
                f"Already-approved interrupt {pending.value!r} was re-prompted"
            )
            seen_approved.add(pending.value)
            res = await graph.ainvoke(
                Command(resume={pending.id: f"ok-{pending.value}"}),
                config,
                durability=durability,
            )

    assert res == {"a": "ok-a", "b": "ok-b", "c": "ok-c"}
    assert exec_counts == {"a": 1, "b": 1, "c": 1}


def _make_error_handler_graph(*, is_async: bool = False) -> Any:
    class State(TypedDict):
        out: Annotated[list[str], lambda a, b: [*a, *b]]

    if is_async:

        async def fail_node(state: State) -> dict[str, list[str]]:
            raise ValueError("boom")

        async def handler(state: State) -> dict[str, list[str]]:
            return {"out": ["handled"]}

        def make_sib(name: str):
            async def sib(state: State) -> dict[str, list[str]]:
                await asyncio.sleep(0.01)
                return {"out": [name]}

            return sib
    else:

        def fail_node(state: State) -> dict[str, list[str]]:
            raise ValueError("boom")

        def handler(state: State) -> dict[str, list[str]]:
            return {"out": ["handled"]}

        def make_sib(name: str):
            def sib(state: State) -> dict[str, list[str]]:
                time.sleep(0.01)
                return {"out": [name]}

            return sib

    builder = StateGraph(State)
    builder.add_node("fail_node", fail_node, error_handler=handler)
    builder.add_edge(START, "fail_node")
    builder.add_edge("fail_node", END)
    for i in range(3):
        name = f"sib_{i}"
        builder.add_node(name, make_sib(name))
        builder.add_edge(START, name)
        builder.add_edge(name, END)
    return builder.compile()


def test_sync_error_handler_scheduling_with_concurrent_put_writes() -> None:
    """`schedule_error_handler` must not drop sibling writes or `_error_handler_write_futs`."""
    compiled = _make_error_handler_graph(is_async=False)
    saver = _SlowWriteSaver(delay=0.02)
    config: RunnableConfig = {
        "configurable": {"thread_id": "err-sync"},
        "recursion_limit": 25,
    }

    with SyncPregelLoop(
        {"out": []},
        stream=None,
        config=config,
        store=None,
        cache=None,
        checkpointer=saver,
        nodes=compiled.nodes,
        specs=compiled.channels,
        input_keys=compiled.input_channels,
        output_keys=compiled.output_channels,
        stream_keys=compiled.stream_channels,
        trigger_to_nodes=compiled.trigger_to_nodes,
        durability="sync",
    ) as loop:
        assert loop.tick()
        start_task = next(iter(loop.tasks.values()))
        start_task.writes.extend(
            [
                ("branch:to:fail_node", "__start__"),
                ("branch:to:sib_0", "__start__"),
                ("branch:to:sib_1", "__start__"),
                ("branch:to:sib_2", "__start__"),
            ]
        )
        loop.after_tick()
        assert loop.tick()
        failed_task: PregelExecutableTask = next(
            t for t in loop.tasks.values() if t.name == "fail_node"
        )
        sibling_tasks = [t for t in loop.tasks.values() if t.name.startswith("sib_")]
        err = ValueError("boom")
        loop.put_writes(
            failed_task.id,
            [(ERROR, err), (ERROR_SOURCE_NODE, "fail_node")],
        )
        loop.checkpoint_pending_writes = _SlowList(
            loop.checkpoint_pending_writes, delay=0.05
        )

        barrier = threading.Barrier(len(sibling_tasks) + 1)
        errors: list[BaseException] = []
        scheduled: list[PregelExecutableTask | None] = []
        pending_futs_before_schedule: list[concurrent.futures.Future] = []

        def run_handler() -> None:
            try:
                barrier.wait(timeout=5)
                scheduled.append(loop.schedule_error_handler(failed_task, err))
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)

        def run_sibling(task: PregelExecutableTask) -> None:
            try:
                barrier.wait(timeout=5)
                loop.put_writes(
                    task.id,
                    [("out", [task.name]), (ERROR_SOURCE_NODE, task.name)],
                )
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)

        pending_futs_before_schedule.extend(loop._error_handler_write_futs)
        assert len(pending_futs_before_schedule) == 1

        threads = [
            threading.Thread(target=run_handler),
            *(threading.Thread(target=run_sibling, args=(t,)) for t in sibling_tasks),
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)

        assert not errors
        assert len(scheduled) == 1 and scheduled[0] is not None
        assert pending_futs_before_schedule[0].done()
        recorded_sources = {
            val
            for _, chan, val in loop.checkpoint_pending_writes
            if chan == ERROR_SOURCE_NODE
        }
        assert recorded_sources == {"fail_node", "sib_0", "sib_1", "sib_2"}
        # Wait for any sibling futures submitted after schedule_error_handler drained.
        for fut in list(loop._error_handler_write_futs):
            fut.result(timeout=5)


async def test_async_error_handler_scheduling_with_concurrent_put_writes() -> None:
    """`aschedule_error_handler` must not drop sibling writes or `_error_handler_write_futs`."""
    compiled = _make_error_handler_graph(is_async=True)
    saver = _SlowWriteSaver(delay=0.02)
    config: RunnableConfig = {
        "configurable": {"thread_id": "err-async"},
        "recursion_limit": 25,
    }

    async with AsyncPregelLoop(
        {"out": []},
        stream=None,
        config=config,
        store=None,
        cache=None,
        checkpointer=saver,
        nodes=compiled.nodes,
        specs=compiled.channels,
        input_keys=compiled.input_channels,
        output_keys=compiled.output_channels,
        stream_keys=compiled.stream_channels,
        trigger_to_nodes=compiled.trigger_to_nodes,
        durability="sync",
    ) as loop:
        assert loop.tick()
        start_task = next(iter(loop.tasks.values()))
        start_task.writes.extend(
            [
                ("branch:to:fail_node", "__start__"),
                ("branch:to:sib_0", "__start__"),
                ("branch:to:sib_1", "__start__"),
                ("branch:to:sib_2", "__start__"),
            ]
        )
        loop.after_tick()
        assert loop.tick()
        failed_task: PregelExecutableTask = next(
            t for t in loop.tasks.values() if t.name == "fail_node"
        )
        sibling_tasks = [t for t in loop.tasks.values() if t.name.startswith("sib_")]
        err = ValueError("boom")
        loop.put_writes(
            failed_task.id,
            [(ERROR, err), (ERROR_SOURCE_NODE, "fail_node")],
        )
        loop.checkpoint_pending_writes = _SlowList(
            loop.checkpoint_pending_writes, delay=0.05
        )
        initial_futs = list(loop._error_handler_write_futs)
        assert len(initial_futs) == 1
        sib_barrier = threading.Barrier(len(sibling_tasks))

        async def put_sibling_in_thread(task: PregelExecutableTask) -> None:
            def _put() -> None:
                sib_barrier.wait(timeout=5)
                loop.put_writes(
                    task.id,
                    [("out", [task.name]), (ERROR_SOURCE_NODE, task.name)],
                )

            await asyncio.to_thread(_put)

        handler_task, *_ = await asyncio.gather(
            loop.aschedule_error_handler(failed_task, err),
            *(put_sibling_in_thread(t) for t in sibling_tasks),
        )
        assert handler_task is not None
        assert initial_futs[0].done()
        recorded_sources = {
            val
            for _, chan, val in loop.checkpoint_pending_writes
            if chan == ERROR_SOURCE_NODE
        }
        assert recorded_sources == {"fail_node", "sib_0", "sib_1", "sib_2"}
        if loop._error_handler_write_futs:
            await asyncio.gather(*loop._error_handler_write_futs)


def test_checkpoint_pending_writes_deepcopy_and_pickle() -> None:
    """`checkpoint_pending_writes` must remain `deepcopy`- and `pickle`-safe like `list`."""
    compiled = _make_simple_graph()
    config: RunnableConfig = {
        "configurable": {"thread_id": "t-deepcopy-pickle"},
        "recursion_limit": 25,
    }
    with SyncPregelLoop(
        {"out": 0},
        stream=None,
        config=config,
        store=None,
        cache=None,
        checkpointer=InMemorySaver(),
        nodes=compiled.nodes,
        specs=compiled.channels,
        input_keys=compiled.input_channels,
        output_keys=compiled.output_channels,
        stream_keys=compiled.stream_channels,
        trigger_to_nodes=compiled.trigger_to_nodes,
        durability="sync",
    ) as loop:
        loop.put_writes("t1", [("out", 42)])
        copied = copy.deepcopy(loop.checkpoint_pending_writes)
        unpickled = pickle.loads(pickle.dumps(loop.checkpoint_pending_writes))
        assert copied == [("t1", "out", 42)]
        assert unpickled == [("t1", "out", 42)]
