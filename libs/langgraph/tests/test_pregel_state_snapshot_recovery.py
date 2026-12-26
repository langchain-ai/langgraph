"""Regression tests for `get_state`/`aget_state` snapshot recovery after failed `put` (#10248)."""

from __future__ import annotations

import copy
import operator
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from typing import Annotated, Any

import pytest
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    BaseCheckpointSaver,
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
)
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from typing_extensions import TypedDict

from langgraph._internal._constants import NULL_TASK_ID
from langgraph.channels.last_value import LastValue
from langgraph.graph import END, START, StateGraph
from langgraph.pregel import NodeBuilder, Pregel
from langgraph.types import Command, Durability, Send, StateSnapshot, interrupt

pytestmark = pytest.mark.anyio


class _FailOnStepPutMixin:
    """Mixin that fails `put`/`aput` once when `metadata.get('step') == fail_step`."""

    def __init__(self, *args: Any, fail_step: int = 1, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.fail_step = fail_step
        self.failed = False

    def _maybe_fail(self, metadata: CheckpointMetadata) -> None:
        if not self.failed and metadata.get("step") == self.fail_step:
            self.failed = True
            raise OSError("put failed")


class _FailStepMemorySaver(_FailOnStepPutMixin, InMemorySaver):
    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        self._maybe_fail(metadata)
        return super().put(config, checkpoint, metadata, new_versions)

    async def aput(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        self._maybe_fail(metadata)
        return await super().aput(config, checkpoint, metadata, new_versions)


class _FailStepSqliteSaver(_FailOnStepPutMixin, SqliteSaver):
    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        self._maybe_fail(metadata)
        return super().put(config, checkpoint, metadata, new_versions)


class _FailStepAsyncSqliteSaver(_FailOnStepPutMixin, AsyncSqliteSaver):
    async def aput(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        self._maybe_fail(metadata)
        return await super().aput(config, checkpoint, metadata, new_versions)


class _DictCachingFailStepSaver(BaseCheckpointSaver):
    """Custom saver that caches live `Checkpoint` dicts without defensive copies."""

    def __init__(self, fail_step: int = 1) -> None:
        super().__init__()
        self._inner = InMemorySaver()
        self.fail_step = fail_step
        self.failed = False
        self.cached: dict[tuple[str, str, str], Checkpoint] = {}

    def _cache_and_wrap(self, tup: CheckpointTuple | None) -> CheckpointTuple | None:
        if tup is None:
            return None
        tid = tup.config["configurable"]["thread_id"]
        ns = tup.config["configurable"].get("checkpoint_ns", "")
        cid = tup.checkpoint["id"]
        cached = self.cached.setdefault((tid, ns, cid), tup.checkpoint)
        return CheckpointTuple(
            config=tup.config,
            checkpoint=cached,
            metadata=tup.metadata,
            parent_config=tup.parent_config,
            pending_writes=tup.pending_writes,
        )

    def get_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        return self._cache_and_wrap(self._inner.get_tuple(config))

    async def aget_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        return self._cache_and_wrap(await self._inner.aget_tuple(config))

    def list(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> Iterator[CheckpointTuple]:
        for tup in self._inner.list(config, filter=filter, before=before, limit=limit):
            yield self._cache_and_wrap(tup)  # type: ignore[misc]

    async def alist(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> AsyncIterator[CheckpointTuple]:
        async for tup in self._inner.alist(
            config, filter=filter, before=before, limit=limit
        ):
            yield self._cache_and_wrap(tup)  # type: ignore[misc]

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        if not self.failed and metadata.get("step") == self.fail_step:
            self.failed = True
            raise OSError("put failed")
        res = self._inner.put(config, checkpoint, metadata, new_versions)
        tid = res["configurable"]["thread_id"]
        ns = res["configurable"].get("checkpoint_ns", "")
        self.cached[(tid, ns, checkpoint["id"])] = checkpoint
        return res

    async def aput(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        if not self.failed and metadata.get("step") == self.fail_step:
            self.failed = True
            raise OSError("put failed")
        res = await self._inner.aput(config, checkpoint, metadata, new_versions)
        tid = res["configurable"]["thread_id"]
        ns = res["configurable"].get("checkpoint_ns", "")
        self.cached[(tid, ns, checkpoint["id"])] = checkpoint
        return res

    def put_writes(
        self,
        config: RunnableConfig,
        writes: Any,
        task_id: str,
        task_path: str = "",
    ) -> None:
        self._inner.put_writes(config, writes, task_id, task_path)

    async def aput_writes(
        self,
        config: RunnableConfig,
        writes: Any,
        task_id: str,
        task_path: str = "",
    ) -> None:
        await self._inner.aput_writes(config, writes, task_id, task_path)


@contextmanager
def _sync_fail_saver(kind: str, *, fail_step: int = 1) -> Iterator[BaseCheckpointSaver]:
    if kind == "memory":
        yield _FailStepMemorySaver(fail_step=fail_step)
    elif kind == "sqlite":
        with _FailStepSqliteSaver.from_conn_string(":memory:") as saver:
            saver.fail_step = fail_step
            saver.failed = False
            yield saver
    else:
        raise ValueError(kind)


@asynccontextmanager
async def _async_fail_saver(
    kind: str, *, fail_step: int = 1
) -> AsyncIterator[BaseCheckpointSaver]:
    if kind == "memory":
        yield _FailStepMemorySaver(fail_step=fail_step)
    elif kind == "sqlite":
        async with _FailStepAsyncSqliteSaver.from_conn_string(":memory:") as saver:
            saver.fail_step = fail_step
            saver.failed = False
            yield saver
    else:
        raise ValueError(kind)


def _build_abc_graph(
    saver: BaseCheckpointSaver, *, is_async: bool = False
) -> tuple[Any, dict[str, int]]:
    class State(TypedDict):
        log: Annotated[list[str], operator.add]

    calls = {"a": 0, "b": 0, "c": 0}
    builder = StateGraph(State)
    for name in ("a", "b", "c"):
        if is_async:

            async def node(state: State, name: str = name) -> dict[str, list[str]]:
                calls[name] += 1
                return {"log": [name]}
        else:

            def node(state: State, name: str = name) -> dict[str, list[str]]:
                calls[name] += 1
                return {"log": [name]}

        builder.add_node(name, node)
    builder.add_edge(START, "a")
    builder.add_edge("a", "b")
    builder.add_edge("b", "c")
    builder.add_edge("c", END)
    return builder.compile(checkpointer=saver), calls


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize("durability", ["sync", "async"])
def test_get_state_next_after_failed_put_abc(
    backend: str, durability: Durability
) -> None:
    """`get_state` must report `next == ('b',)` after `a` finishes and `put` fails."""
    with _sync_fail_saver(backend, fail_step=1) as saver:
        graph, calls = _build_abc_graph(saver, is_async=False)
        cfg: RunnableConfig = {
            "configurable": {"thread_id": f"abc-{backend}-{durability}"}
        }

        with pytest.raises(OSError, match="put failed"):
            graph.invoke({"log": []}, cfg, durability=durability)

        st = graph.get_state(cfg)
        assert st.next == ("b",)
        assert st.values == {"log": ["a"]}
        assert [t.name for t in st.tasks] == ["b"]
        assert graph.get_state(st.config).next == ("a",)

        res = graph.invoke(None, cfg, durability=durability)
        assert res == {"log": ["a", "b", "c"]}
        assert calls["a"] == 1
        if durability == "sync":
            assert calls["b"] == 1
            assert calls["c"] == 1
        else:
            assert calls["b"] >= 1
            assert calls["c"] >= 1


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize("durability", ["sync", "async"])
async def test_aget_state_next_after_failed_aput_abc(
    backend: str, durability: Durability
) -> None:
    """`aget_state` must report `next == ('b',)` after `a` finishes and `aput` fails."""
    async with _async_fail_saver(backend, fail_step=1) as saver:
        graph, calls = _build_abc_graph(saver, is_async=True)
        cfg: RunnableConfig = {
            "configurable": {"thread_id": f"aabc-{backend}-{durability}"}
        }

        with pytest.raises(OSError, match="put failed"):
            await graph.ainvoke({"log": []}, cfg, durability=durability)

        st = await graph.aget_state(cfg)
        assert st.next == ("b",)
        assert st.values == {"log": ["a"]}
        assert [t.name for t in st.tasks] == ["b"]
        assert (await graph.aget_state(st.config)).next == ("a",)

        res = await graph.ainvoke(None, cfg, durability=durability)
        assert res == {"log": ["a", "b", "c"]}
        assert calls["a"] == 1
        if durability == "sync":
            assert calls["b"] == 1
            assert calls["c"] == 1
        else:
            assert calls["b"] >= 1
            assert calls["c"] >= 1


def _build_send_graph(
    saver: BaseCheckpointSaver, *, is_async: bool = False
) -> tuple[Any, dict[str, int]]:
    class State(TypedDict):
        results: Annotated[list[str], operator.add]

    calls = {"planner": 0, "worker": 0}

    if is_async:

        async def planner(state: State) -> Command:
            calls["planner"] += 1
            return Command(
                goto=[
                    Send("worker", {"item": "x"}),
                    Send("worker", {"item": "y"}),
                ]
            )

        async def worker(state: dict[str, Any]) -> dict[str, list[str]]:
            calls["worker"] += 1
            return {"results": [state["item"]]}
    else:

        def planner(state: State) -> Command:
            calls["planner"] += 1
            return Command(
                goto=[
                    Send("worker", {"item": "x"}),
                    Send("worker", {"item": "y"}),
                ]
            )

        def worker(state: dict[str, Any]) -> dict[str, list[str]]:
            calls["worker"] += 1
            return {"results": [state["item"]]}

    builder = StateGraph(State)
    builder.add_node("planner", planner)
    builder.add_node("worker", worker)
    builder.add_edge(START, "planner")
    builder.add_edge("worker", END)
    return builder.compile(checkpointer=saver), calls


@pytest.mark.parametrize("durability", ["sync", "async"])
def test_get_state_next_send_fanout_after_failed_put(durability: Durability) -> None:
    """`get_state` reports dynamic `Send` fan-out targets after failed `put`."""
    saver = _FailStepMemorySaver(fail_step=1)
    graph, calls = _build_send_graph(saver, is_async=False)
    cfg: RunnableConfig = {"configurable": {"thread_id": f"send-{durability}"}}

    with pytest.raises(OSError, match="put failed"):
        graph.invoke({"results": []}, cfg, durability=durability)

    st = graph.get_state(cfg)
    assert st.next == ("worker", "worker")
    assert [t.name for t in st.tasks] == ["worker", "worker"]

    res = graph.invoke(None, cfg, durability=durability)
    assert sorted(res["results"]) == ["x", "y"]
    assert calls["planner"] == 1
    if durability == "sync":
        assert calls["worker"] == 2
    else:
        assert calls["worker"] >= 2


@pytest.mark.parametrize("durability", ["sync", "async"])
async def test_aget_state_next_send_fanout_after_failed_aput(
    durability: Durability,
) -> None:
    """`aget_state` reports dynamic `Send` fan-out targets after failed `aput`."""
    saver = _FailStepMemorySaver(fail_step=1)
    graph, calls = _build_send_graph(saver, is_async=True)
    cfg: RunnableConfig = {"configurable": {"thread_id": f"asend-{durability}"}}

    with pytest.raises(OSError, match="put failed"):
        await graph.ainvoke({"results": []}, cfg, durability=durability)

    st = await graph.aget_state(cfg)
    assert st.next == ("worker", "worker")
    assert [t.name for t in st.tasks] == ["worker", "worker"]

    res = await graph.ainvoke(None, cfg, durability=durability)
    assert sorted(res["results"]) == ["x", "y"]
    assert calls["planner"] == 1
    if durability == "sync":
        assert calls["worker"] == 2
    else:
        assert calls["worker"] >= 2


@pytest.mark.parametrize("durability", ["sync", "async"])
def test_get_state_next_terminal_node_failed_put(durability: Durability) -> None:
    """Terminal `a -> END` node with failed `put` genuinely has `next == ()`."""

    class State(TypedDict):
        log: Annotated[list[str], operator.add]

    calls = 0

    def a(state: State) -> dict[str, list[str]]:
        nonlocal calls
        calls += 1
        return {"log": ["a"]}

    saver = _FailStepMemorySaver(fail_step=1)
    graph = (
        StateGraph(State)
        .add_node("a", a)
        .add_edge(START, "a")
        .add_edge("a", END)
        .compile(checkpointer=saver)
    )
    cfg: RunnableConfig = {"configurable": {"thread_id": f"term-{durability}"}}

    with pytest.raises(OSError, match="put failed"):
        graph.invoke({"log": []}, cfg, durability=durability)

    st = graph.get_state(cfg)
    assert st.next == ()
    assert st.values == {"log": ["a"]}
    assert st.tasks == ()

    res = graph.invoke(None, cfg, durability=durability)
    assert res == {"log": ["a"]}
    assert calls == 1


@pytest.mark.parametrize("durability", ["sync", "async"])
async def test_aget_state_next_terminal_node_failed_aput(
    durability: Durability,
) -> None:
    """Async terminal `a -> END` node with failed `aput` genuinely has `next == ()`."""

    class State(TypedDict):
        log: Annotated[list[str], operator.add]

    calls = 0

    async def a(state: State) -> dict[str, list[str]]:
        nonlocal calls
        calls += 1
        return {"log": ["a"]}

    saver = _FailStepMemorySaver(fail_step=1)
    graph = (
        StateGraph(State)
        .add_node("a", a)
        .add_edge(START, "a")
        .add_edge("a", END)
        .compile(checkpointer=saver)
    )
    cfg: RunnableConfig = {"configurable": {"thread_id": f"aterm-{durability}"}}

    with pytest.raises(OSError, match="put failed"):
        await graph.ainvoke({"log": []}, cfg, durability=durability)

    st = await graph.aget_state(cfg)
    assert st.next == ()
    assert st.values == {"log": ["a"]}
    assert st.tasks == ()

    res = await graph.ainvoke(None, cfg, durability=durability)
    assert res == {"log": ["a"]}
    assert calls == 1


def _build_subgraph_parent(
    saver: BaseCheckpointSaver, *, is_async: bool = False
) -> tuple[Any, dict[str, int]]:
    class State(TypedDict):
        log: Annotated[list[str], operator.add]

    calls = {"a": 0, "sub_step": 0}

    if is_async:

        async def sub_step(state: State) -> dict[str, list[str]]:
            calls["sub_step"] += 1
            return {"log": ["sub"]}

        async def a(state: State) -> dict[str, list[str]]:
            calls["a"] += 1
            return {"log": ["a"]}
    else:

        def sub_step(state: State) -> dict[str, list[str]]:
            calls["sub_step"] += 1
            return {"log": ["sub"]}

        def a(state: State) -> dict[str, list[str]]:
            calls["a"] += 1
            return {"log": ["a"]}

    sub = (
        StateGraph(State)
        .add_node("sub_step", sub_step)
        .add_edge(START, "sub_step")
        .add_edge("sub_step", END)
        .compile()
    )
    parent = (
        StateGraph(State)
        .add_node("a", a)
        .add_node("sub", sub)
        .add_edge(START, "a")
        .add_edge("a", "sub")
        .add_edge("sub", END)
        .compile(checkpointer=saver)
    )
    return parent, calls


@pytest.mark.parametrize("durability", ["sync", "async"])
def test_get_state_subgraph_in_step_plus_one_after_failed_put(
    durability: Durability,
) -> None:
    """`get_state(..., subgraphs=True)` resolves `step + 1` subgraph task state."""
    saver = _FailStepMemorySaver(fail_step=1)
    graph, calls = _build_subgraph_parent(saver, is_async=False)
    cfg: RunnableConfig = {"configurable": {"thread_id": f"sub-{durability}"}}

    with pytest.raises(OSError, match="put failed"):
        graph.invoke({"log": []}, cfg, durability=durability)

    st_no_sub = graph.get_state(cfg, subgraphs=False)
    assert st_no_sub.next == ("sub",)
    assert len(st_no_sub.tasks) == 1
    assert st_no_sub.tasks[0].name == "sub"
    assert isinstance(st_no_sub.tasks[0].state, dict)

    st_with_sub = graph.get_state(cfg, subgraphs=True)
    assert st_with_sub.next == ("sub",)
    assert len(st_with_sub.tasks) == 1
    assert st_with_sub.tasks[0].name == "sub"
    assert isinstance(st_with_sub.tasks[0].state, StateSnapshot)

    res = graph.invoke(None, cfg, durability=durability)
    assert res == {"log": ["a", "a", "sub"]}
    assert calls["a"] == 1
    if durability == "sync":
        assert calls["sub_step"] == 1
    else:
        assert calls["sub_step"] >= 1


@pytest.mark.parametrize("durability", ["sync", "async"])
async def test_aget_state_subgraph_in_step_plus_one_after_failed_aput(
    durability: Durability,
) -> None:
    """`aget_state(..., subgraphs=True)` resolves `step + 1` subgraph task state."""
    saver = _FailStepMemorySaver(fail_step=1)
    graph, calls = _build_subgraph_parent(saver, is_async=True)
    cfg: RunnableConfig = {"configurable": {"thread_id": f"asub-{durability}"}}

    with pytest.raises(OSError, match="put failed"):
        await graph.ainvoke({"log": []}, cfg, durability=durability)

    st_with_sub = await graph.aget_state(cfg, subgraphs=True)
    assert st_with_sub.next == ("sub",)
    assert len(st_with_sub.tasks) == 1
    assert st_with_sub.tasks[0].name == "sub"
    assert isinstance(st_with_sub.tasks[0].state, StateSnapshot)

    res = await graph.ainvoke(None, cfg, durability=durability)
    assert res == {"log": ["a", "a", "sub"]}
    assert calls["a"] == 1
    if durability == "sync":
        assert calls["sub_step"] == 1
    else:
        assert calls["sub_step"] >= 1


def test_get_state_combined_command_update_and_cached_dict_immutability() -> None:
    """Combined `NULL_TASK_ID` writes + completed step writes advance without mutating cached dicts."""

    class State(TypedDict):
        log: Annotated[list[str], operator.add]
        note: str

    def a(state: State) -> dict[str, Any]:
        ans = interrupt("ask")
        return {"log": [f"a:{ans}"]}

    def b(state: State) -> dict[str, Any]:
        return {"log": [f"b:{state['note']}"]}

    saver = _DictCachingFailStepSaver(fail_step=1)
    graph = (
        StateGraph(State)
        .add_node("a", a)
        .add_node("b", b)
        .add_edge(START, "a")
        .add_edge("a", "b")
        .add_edge("b", END)
        .compile(checkpointer=saver)
    )
    cfg: RunnableConfig = {"configurable": {"thread_id": "cmd-cache-sync"}}

    paused = graph.invoke({"log": [], "note": "init"}, cfg, durability="sync")
    assert "__interrupt__" in paused

    with pytest.raises(OSError, match="put failed"):
        graph.invoke(
            Command(resume="ok", update={"note": "from_cmd"}),
            cfg,
            durability="sync",
        )

    latest = saver.get_tuple(cfg)
    assert latest is not None
    cached_snapshot_before = copy.deepcopy(latest.checkpoint)

    st = graph.get_state(cfg)
    assert st.next == ("b",)
    assert st.values == {"log": ["a:ok"], "note": "from_cmd"}
    assert [t.name for t in st.tasks] == ["b"]
    assert latest.checkpoint == cached_snapshot_before

    # Combined `NULL_TASK_ID` channel trigger + completed step write in `Pregel`
    # must surface both `b` (from step write) and `c` (from `NULL_TASK_ID` write).
    saver2 = _DictCachingFailStepSaver(fail_step=0)
    pregel = Pregel(
        nodes={
            "a": NodeBuilder()
            .subscribe_only("start")
            .do(lambda _: True)
            .write_to("to_b"),
            "b": NodeBuilder()
            .subscribe_only("to_b")
            .do(lambda _: True)
            .write_to("done_b"),
            "c": NodeBuilder()
            .subscribe_only("trigger_c")
            .do(lambda _: True)
            .write_to("done_c"),
        },
        channels={
            "start": LastValue(bool),
            "to_b": LastValue(bool),
            "trigger_c": LastValue(bool),
            "done_b": LastValue(bool),
            "done_c": LastValue(bool),
        },
        input_channels=["start"],
        output_channels=["done_b", "done_c"],
        checkpointer=saver2,
    )
    cfg2: RunnableConfig = {"configurable": {"thread_id": "cmd-pregel-sync"}}
    with pytest.raises(OSError, match="put failed"):
        pregel.invoke({"start": True}, cfg2, durability="sync")

    # Simulate a `NULL_TASK_ID` update write saved alongside `a`'s completed step write.
    latest2 = saver2.get_tuple(cfg2)
    assert latest2 is not None
    saver2.put_writes(latest2.config, [("trigger_c", True)], NULL_TASK_ID)
    before2 = copy.deepcopy(latest2.checkpoint)

    st2 = pregel.get_state(cfg2)
    assert set(st2.next) == {"b", "c"}
    assert {t.name for t in st2.tasks} == {"b", "c"}
    assert latest2.checkpoint == before2


async def test_aget_state_combined_command_update_and_cached_dict_immutability() -> (
    None
):
    """Async `aget_state` handles combined `NULL_TASK_ID` + step writes without mutating cached dicts."""

    class State(TypedDict):
        log: Annotated[list[str], operator.add]
        note: str

    async def a(state: State) -> dict[str, Any]:
        ans = interrupt("ask")
        return {"log": [f"a:{ans}"]}

    async def b(state: State) -> dict[str, Any]:
        return {"log": [f"b:{state['note']}"]}

    saver = _DictCachingFailStepSaver(fail_step=1)
    graph = (
        StateGraph(State)
        .add_node("a", a)
        .add_node("b", b)
        .add_edge(START, "a")
        .add_edge("a", "b")
        .add_edge("b", END)
        .compile(checkpointer=saver)
    )
    cfg: RunnableConfig = {"configurable": {"thread_id": "cmd-cache-async"}}

    paused = await graph.ainvoke({"log": [], "note": "init"}, cfg, durability="sync")
    assert "__interrupt__" in paused

    with pytest.raises(OSError, match="put failed"):
        await graph.ainvoke(
            Command(resume="ok", update={"note": "from_cmd"}),
            cfg,
            durability="sync",
        )

    latest = await saver.aget_tuple(cfg)
    assert latest is not None
    cached_snapshot_before = copy.deepcopy(latest.checkpoint)

    st = await graph.aget_state(cfg)
    assert st.next == ("b",)
    assert st.values == {"log": ["a:ok"], "note": "from_cmd"}
    assert [t.name for t in st.tasks] == ["b"]
    assert latest.checkpoint == cached_snapshot_before

    saver2 = _DictCachingFailStepSaver(fail_step=0)
    pregel = Pregel(
        nodes={
            "a": NodeBuilder()
            .subscribe_only("start")
            .do(lambda _: True)
            .write_to("to_b"),
            "b": NodeBuilder()
            .subscribe_only("to_b")
            .do(lambda _: True)
            .write_to("done_b"),
            "c": NodeBuilder()
            .subscribe_only("trigger_c")
            .do(lambda _: True)
            .write_to("done_c"),
        },
        channels={
            "start": LastValue(bool),
            "to_b": LastValue(bool),
            "trigger_c": LastValue(bool),
            "done_b": LastValue(bool),
            "done_c": LastValue(bool),
        },
        input_channels=["start"],
        output_channels=["done_b", "done_c"],
        checkpointer=saver2,
    )
    cfg2: RunnableConfig = {"configurable": {"thread_id": "cmd-pregel-async"}}
    with pytest.raises(OSError, match="put failed"):
        await pregel.ainvoke({"start": True}, cfg2, durability="sync")

    latest2 = await saver2.aget_tuple(cfg2)
    assert latest2 is not None
    await saver2.aput_writes(latest2.config, [("trigger_c", True)], NULL_TASK_ID)
    before2 = copy.deepcopy(latest2.checkpoint)

    st2 = await pregel.aget_state(cfg2)
    assert set(st2.next) == {"b", "c"}
    assert {t.name for t in st2.tasks} == {"b", "c"}
    assert latest2.checkpoint == before2
