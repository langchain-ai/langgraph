import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Annotated, Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from typing_extensions import TypedDict

from langgraph.channels.delta import DeltaChannel
from langgraph.channels.topic import Topic
from langgraph.graph import END, START, StateGraph
from langgraph.pregel._algo import PregelNode
from langgraph.pregel._loop import SyncPregelLoop


class _RendezvousWrite(tuple):
    """PendingWrite that pauses concurrent readers of `w[0]` at a barrier.

    Forces every caller that reads `checkpoint_pending_writes` without mutual
    exclusion to observe the same pre-write list before rebinding it. When
    callers are properly serialized, the barrier breaks on timeout and is
    bypassed for subsequent readers.
    """

    def __new__(cls, barrier: threading.Barrier) -> "_RendezvousWrite":
        obj = super().__new__(cls, ("seed_task", "ch", "seed_val"))
        obj._barrier = barrier
        obj._seen: set[int] = set()
        obj._lock = threading.Lock()
        return obj

    def __getitem__(self, idx: Any) -> Any:
        barrier: threading.Barrier = self._barrier
        if idx == 0 and not barrier.broken:
            tid = threading.get_ident()
            with self._lock:
                first = tid not in self._seen
                if first:
                    self._seen.add(tid)
            if first and not barrier.broken:
                try:
                    barrier.wait(timeout=0.25)
                except threading.BrokenBarrierError:
                    pass
        return super().__getitem__(idx)


def _make_loop() -> SyncPregelLoop:
    loop = SyncPregelLoop(
        input={},
        stream=None,
        config={"configurable": {"thread_id": "thread-safety"}},
        store=None,
        cache=None,
        checkpointer=InMemorySaver(),
        nodes={"n": PregelNode(channels=["ch"], triggers=["ch"])},
        specs={"ch": Topic(str)},
        input_keys=[],
        output_keys=[],
        stream_keys=[],
        trigger_to_nodes={},
        durability="exit",
    )
    loop.checkpoint_pending_writes = []
    loop._written_task_ids = set()
    return loop


def test_put_writes_concurrent_toctou_no_lost_writes() -> None:
    n_threads = 4
    barrier = threading.Barrier(n_threads)
    loop = _make_loop()
    loop.checkpoint_pending_writes = [_RendezvousWrite(barrier)]

    with ThreadPoolExecutor(max_workers=n_threads) as pool:
        list(
            pool.map(
                lambda i: loop.put_writes(f"task_{i}", [("ch", f"val_{i}")]),
                range(n_threads),
            )
        )

    surviving = {
        (tid, val)
        for tid, _, val in loop.checkpoint_pending_writes
        if tid != "seed_task"
    }
    assert surviving == {(f"task_{i}", f"val_{i}") for i in range(n_threads)}
    assert loop._written_task_ids == {f"task_{i}" for i in range(n_threads)}


def test_put_writes_concurrent_retries_replace_own_task_only() -> None:
    n_threads = 8
    writes_per_task = 25
    loop = _make_loop()
    barrier = threading.Barrier(n_threads)

    def worker(i: int) -> None:
        barrier.wait(timeout=10)
        for attempt in range(writes_per_task):
            loop.put_writes(f"task_{i}", [("ch", f"val_{i}_{attempt}")])

    with ThreadPoolExecutor(max_workers=n_threads) as pool:
        list(pool.map(worker, range(n_threads)))

    by_task: dict[str, list[str]] = {}
    for tid, _, val in loop.checkpoint_pending_writes:
        by_task.setdefault(tid, []).append(val)
    assert by_task == {
        f"task_{i}": [f"val_{i}_{writes_per_task - 1}"] for i in range(n_threads)
    }


def _concat_list(acc: list[str], xs: Any) -> list[str]:
    out = list(acc)
    for w in xs:
        out.extend(w if isinstance(w, list) else [w])
    return out


class _FanoutState(TypedDict, total=False):
    results: Annotated[list[str], DeltaChannel(_concat_list)]
    done: int


def _build_fanout_graph(n_workers: int, barrier: threading.Barrier) -> StateGraph:
    builder = StateGraph(_FanoutState)
    for i in range(n_workers):

        def node(_state: _FanoutState, _i: int = i) -> dict[str, list[str]]:
            barrier.wait(timeout=10)
            return {"results": [f"node_{_i}"]}

        builder.add_node(f"node_{i}", node)
        builder.add_edge(START, f"node_{i}")
        builder.add_edge(f"node_{i}", "sink")

    def sink(_state: _FanoutState) -> dict[str, int]:
        return {"done": 1}

    builder.add_node("sink", sink)
    builder.add_edge("sink", END)
    return builder


def test_parallel_fanout_exit_durability_persists_delta_writes() -> None:
    prev_interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        n_workers = 16
        expected = {f"node_{i}" for i in range(n_workers)}
        for trial in range(10):
            barrier = threading.Barrier(n_workers)
            graph = _build_fanout_graph(n_workers, barrier).compile(
                checkpointer=InMemorySaver()
            )
            config = {"configurable": {"thread_id": f"sync-{trial}"}}
            graph.invoke({"results": []}, config=config, durability="exit")

            reader = _build_fanout_graph(n_workers, threading.Barrier(1)).compile(
                checkpointer=graph.checkpointer
            )
            persisted = set(reader.get_state(config).values["results"])
            assert expected <= persisted
    finally:
        sys.setswitchinterval(prev_interval)


@pytest.mark.anyio
async def test_aparallel_fanout_exit_durability_persists_delta_writes() -> None:
    n_workers = 8
    expected = {f"node_{i}" for i in range(n_workers)}
    barrier = threading.Barrier(n_workers)
    graph = _build_fanout_graph(n_workers, barrier).compile(
        checkpointer=InMemorySaver()
    )
    config = {"configurable": {"thread_id": "async-0"}}
    await graph.ainvoke({"results": []}, config=config, durability="exit")

    reader = _build_fanout_graph(n_workers, threading.Barrier(1)).compile(
        checkpointer=graph.checkpointer
    )
    state = await reader.aget_state(config)
    assert expected <= set(state.values["results"])
