import operator
from collections.abc import Callable
from contextlib import contextmanager
from threading import Event
from typing import Annotated, Any

import pytest
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    RemoveMessage,
)
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.checkpoint.postgres.base import (
    PRUNE_CHAIN_SQL,
    PRUNE_DELTA_CHANNELS_SQL,
    PRUNE_HEADS_SQL,
)
from typing_extensions import TypedDict

from langgraph.channels.delta import DeltaChannel
from langgraph.graph import START, StateGraph
from langgraph.graph.message import _messages_delta_reducer, add_messages
from langgraph.types import Command, Overwrite, StateSnapshot, interrupt
from tests.conftest import NO_DOCKER
from tests.conftest_checkpointer import (
    DEFAULT_POSTGRES_URI,
    _checkpointer_postgres,
    _checkpointer_postgres_aio,
    _checkpointer_postgres_aio_pipe,
    _checkpointer_postgres_aio_pool,
    _checkpointer_postgres_pipe,
    _checkpointer_postgres_pool,
)

pytestmark = [
    pytest.mark.anyio,
    pytest.mark.skipif(NO_DOCKER, reason="needs Postgres"),
]


SYNC = [
    _checkpointer_postgres,
    _checkpointer_postgres_pipe,
    _checkpointer_postgres_pool,
]
ASYNC = [
    _checkpointer_postgres_aio,
    _checkpointer_postgres_aio_pipe,
    _checkpointer_postgres_aio_pool,
]


class State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    notes: Annotated[list[str], operator.add]


def _extend(notes: list[str], writes: list[list[str]]) -> list[str]:
    return [*notes, *(note for write in writes for note in write)]


class DeltaState(TypedDict):
    messages: Annotated[
        list[AnyMessage], DeltaChannel(_messages_delta_reducer, snapshot_frequency=3)
    ]
    notes: Annotated[list[str], DeltaChannel(_extend, snapshot_frequency=4)]


STATES = [State, DeltaState]


def _reply(ask: bool):
    def reply(state: dict) -> dict:
        n = len(state["messages"])
        answer = interrupt("approve?") if ask else "ok"
        return {"messages": [AIMessage(f"{answer} {n}", id=f"reply-{n}")]}

    return reply


def _graph(
    checkpointer: Any,
    schema: type = State,
    *,
    ask: bool = False,
    fail: set[str] | None = None,
    calls: dict[str, int] | None = None,
    before_fail: Callable[[], None] | None = None,
) -> Any:
    def note(name: str):
        def node(state: dict) -> dict:
            if calls is not None:
                calls[name] = calls.get(name, 0) + 1
            if fail is not None and name in fail:
                if before_fail is not None:
                    before_fail()
                fail.discard(name)
                raise ValueError(f"{name} failed")
            return {"notes": [name]}

        return node

    builder = StateGraph(schema)
    builder.add_node("left", note("left"))
    builder.add_node("right", note("right"))
    builder.add_node("reply", _reply(ask))
    builder.add_edge(START, "left")
    builder.add_edge(START, "right")
    builder.add_edge(["left", "right"], "reply")
    return builder.compile(checkpointer=checkpointer)


def _counting_subgraph(name: str, schema: type, *, checkpointer: bool | None) -> Any:
    Messages, Notes = (schema.__annotations__[k] for k in ("messages", "notes"))

    class Calls(TypedDict):
        messages: Messages
        calls: Notes

    def count(state: Calls) -> dict:
        n = len(state["messages"])
        reply = AIMessage(f"{name} call {len(state['calls']) + 1}", id=f"{name}-{n}")
        return {"calls": [name], "messages": [reply]}

    builder = StateGraph(Calls)
    builder.add_node("count", count)
    builder.add_edge(START, "count")
    return builder.compile(checkpointer=checkpointer)


def _config(thread_id: str) -> RunnableConfig:
    return {"configurable": {"thread_id": thread_id}}


def _say(i: int) -> dict:
    return {"messages": [HumanMessage(f"hi {i}", id=f"hi-{i}")]}


def _checkpoint_ids(checkpointer: Any, thread_id: str) -> list[str]:
    return [c.checkpoint["id"] for c in checkpointer.list(_config(thread_id))]


def _namespaces(checkpointer: Any, thread_id: str) -> set[str]:
    return {
        c.config["configurable"]["checkpoint_ns"]
        for c in checkpointer.list(_config(thread_id))
    }


async def _acheckpoint_ids(checkpointer: Any, thread_id: str) -> list[str]:
    return [c.checkpoint["id"] async for c in checkpointer.alist(_config(thread_id))]


def _unpruned(snapshot: StateSnapshot) -> StateSnapshot:
    """`snapshot` without what a prune changes: its parent and update counters."""
    return snapshot._replace(
        parent_config=None,
        metadata={
            k: v
            for k, v in snapshot.metadata.items()
            if k != "counters_since_delta_snapshot"
        },
        tasks=tuple(
            t._replace(state=_unpruned(t.state))
            if isinstance(t.state, StateSnapshot)
            else t
            for t in snapshot.tasks
        ),
    )


def _assert_same_values(graph: Any) -> None:
    pruned, twin = (graph.get_state(_config(t)).values for t in ("pruned", "twin"))
    assert pruned == twin


def _run_once_after(saver: PostgresSaver, sql: str, action: Callable[[], Any]) -> None:
    done = False
    cursor = saver._cursor

    class Hooked:
        def __init__(self, cur: Any) -> None:
            self.cur = cur

        def __getattr__(self, name: str) -> Any:
            return getattr(self.cur, name)

        def execute(self, query: Any, params: Any = None, **kwargs: Any) -> None:
            nonlocal done
            self.cur.execute(query, params, **kwargs)
            if query is sql and not done:
                done = True
                action()

    @contextmanager
    def hooked(**kwargs: Any):
        with cursor(**kwargs) as cur:
            yield Hooked(cur)

    saver._cursor = hooked


@pytest.mark.parametrize("durability", ["sync", "async", "exit"])
@pytest.mark.parametrize("schema", STATES)
@pytest.mark.parametrize("make_checkpointer", SYNC)
def test_keep_latest_keeps_the_state_and_the_thread_runs_on_like_its_twin(
    make_checkpointer: Any, schema: type, durability: str
) -> None:
    edits = {
        1: {"messages": [HumanMessage("note", id="note")]},
        4: {"messages": [RemoveMessage(id="hi-0")]},
        6: {"messages": Overwrite([HumanMessage("over", id="over")])},
    }
    with make_checkpointer() as checkpointer:
        graph = _graph(checkpointer, schema)
        for i in range(8):
            for thread_id in ("pruned", "twin"):
                graph.invoke(_say(i), _config(thread_id), durability=durability)
                if i in edits:
                    graph.update_state(_config(thread_id), edits[i], as_node="reply")
            if i % 2 == 0:
                before = graph.get_state(_config("pruned"))
                ids = _checkpoint_ids(checkpointer, "pruned")

                checkpointer.prune(["pruned"])

                left = _checkpoint_ids(checkpointer, "pruned")
                if schema is State:
                    assert left == ids[:1]
                elif i:
                    assert left[0] == ids[0] and len(left) < len(ids)
                after = graph.get_state(_config("pruned"))
                assert _unpruned(after) == _unpruned(before)
            _assert_same_values(graph)


@pytest.mark.parametrize("durability", ["async", "exit"])
@pytest.mark.parametrize("schema", STATES)
@pytest.mark.parametrize("make_checkpointer", SYNC)
def test_keep_latest_keeps_a_pending_interrupt_resumable(
    make_checkpointer: Any, schema: type, durability: str
) -> None:
    with make_checkpointer() as checkpointer:
        graph = _graph(checkpointer, schema, ask=True)
        for thread_id in ("pruned", "twin"):
            for i in range(2):
                graph.invoke(_say(i), _config(thread_id), durability=durability)
                graph.invoke(
                    Command(resume=f"yes {i}"),
                    _config(thread_id),
                    durability=durability,
                )
            graph.invoke(_say(2), _config(thread_id), durability=durability)
        before = graph.get_state(_config("pruned"))
        assert before.interrupts

        checkpointer.prune(["pruned"])

        assert _unpruned(graph.get_state(_config("pruned"))) == _unpruned(before)
        for thread_id in ("pruned", "twin"):
            graph.invoke(Command(resume="yes 2"), _config(thread_id))
        _assert_same_values(graph)


@pytest.mark.parametrize("schema", STATES)
@pytest.mark.parametrize("make_checkpointer", SYNC)
def test_keep_latest_keeps_writes_of_tasks_that_finished_before_a_failure(
    make_checkpointer: Any, schema: type, monkeypatch: pytest.MonkeyPatch
) -> None:
    with make_checkpointer() as checkpointer:
        calls: dict[str, int] = {}
        fail: set[str] = set()
        left_persisted = Event()
        put_writes = checkpointer.put_writes

        def persist(config, writes, task_id, task_path=""):
            put_writes(config, writes, task_id, task_path)
            if ("notes", ["left"]) in writes:
                left_persisted.set()

        def wait_for_left() -> None:
            assert left_persisted.wait(5), "left task writes were not persisted"

        monkeypatch.setattr(checkpointer, "put_writes", persist)
        graph = _graph(
            checkpointer, schema, fail=fail, calls=calls, before_fail=wait_for_left
        )
        for thread_id in ("pruned", "twin"):
            for i in range(2):
                graph.invoke(_say(i), _config(thread_id))
            left_persisted.clear()
            fail.add("right")
            with pytest.raises(ValueError, match="right failed"):
                graph.invoke(_say(2), _config(thread_id))
            checkpoint = checkpointer.get_tuple(_config(thread_id))
            assert checkpoint is not None
            assert any(
                channel == "notes" and value == ["left"]
                for _, channel, value in checkpoint.pending_writes
            )
        before = graph.get_state(_config("pruned"))

        checkpointer.prune(["pruned"])

        assert _unpruned(graph.get_state(_config("pruned"))) == _unpruned(before)
        left_runs = calls["left"]
        graph.invoke(None, _config("pruned"))
        assert calls["left"] == left_runs, "a task that had finished ran again"
        graph.invoke(None, _config("twin"))
        _assert_same_values(graph)


@pytest.mark.parametrize("schema", STATES)
@pytest.mark.parametrize("make_checkpointer", SYNC)
def test_keep_latest_keeps_an_interrupted_subgraph_resumable(
    make_checkpointer: Any, schema: type
) -> None:
    with make_checkpointer() as checkpointer:
        sub = StateGraph(schema)
        sub.add_node("reply", _reply(ask=True))
        sub.add_edge(START, "reply")
        parent = StateGraph(schema)
        parent.add_node("sub", sub.compile())
        parent.add_edge(START, "sub")
        graph = parent.compile(checkpointer=checkpointer)
        for thread_id in ("pruned", "twin"):
            for i in range(2):
                graph.invoke(_say(i), _config(thread_id))
                graph.invoke(Command(resume=f"yes {i}"), _config(thread_id))
            graph.invoke(_say(2), _config(thread_id))
        before = graph.get_state(_config("pruned"), subgraphs=True)
        interrupted = before.tasks[0].state.config["configurable"]["checkpoint_ns"]

        checkpointer.prune(["pruned"])

        assert _namespaces(checkpointer, "pruned") == {"", interrupted}
        after = graph.get_state(_config("pruned"), subgraphs=True)
        assert _unpruned(after) == _unpruned(before)
        for thread_id in ("pruned", "twin"):
            graph.invoke(Command(resume="yes 2"), _config(thread_id))
        _assert_same_values(graph)


@pytest.mark.parametrize("durability", ["sync", "async", "exit"])
@pytest.mark.parametrize("schema", STATES)
@pytest.mark.parametrize("make_checkpointer", SYNC)
def test_keep_latest_keeps_a_checkpointer_true_subgraph_but_not_finished_calls(
    make_checkpointer: Any, schema: type, durability: str
) -> None:
    with make_checkpointer() as checkpointer:
        parent = StateGraph(schema)
        for name, own in (("memory", True), ("call", None)):
            parent.add_node(name, _counting_subgraph(name, schema, checkpointer=own))
        parent.add_edge(START, "memory")
        parent.add_edge("memory", "call")
        graph = parent.compile(checkpointer=checkpointer)
        for i in range(3):
            for thread_id in ("pruned", "twin"):
                graph.invoke(_say(i), _config(thread_id), durability=durability)

        checkpointer.prune(["pruned"])

        assert _namespaces(checkpointer, "pruned") == {"", "memory"}
        for thread_id in ("pruned", "twin"):
            graph.invoke(_say(3), _config(thread_id), durability=durability)
        _assert_same_values(graph)


@pytest.mark.parametrize(
    "first, then, after",
    [
        pytest.param(State, State, PRUNE_HEADS_SQL, id="heads"),
        pytest.param(DeltaState, DeltaState, PRUNE_HEADS_SQL, id="delta-heads"),
        pytest.param(DeltaState, DeltaState, PRUNE_CHAIN_SQL, id="delta-chain"),
        pytest.param(State, DeltaState, PRUNE_DELTA_CHANNELS_SQL, id="turns-delta"),
    ],
)
def test_keep_latest_keeps_a_turn_saved_while_it_runs(
    first: type, then: type, after: str
) -> None:
    with (
        _checkpointer_postgres() as checkpointer,
        PostgresSaver.from_conn_string(
            DEFAULT_POSTGRES_URI + checkpointer.conn.info.dbname
        ) as pruner,
    ):
        graph = _graph(checkpointer, first)
        for i in range(3):
            for thread_id in ("pruned", "twin"):
                graph.invoke(_say(i), _config(thread_id))
        head = _checkpoint_ids(checkpointer, "pruned")[0]
        graph = _graph(checkpointer, then)
        _run_once_after(pruner, after, lambda: graph.invoke(_say(3), _config("pruned")))

        pruner.prune(["pruned"])

        graph.invoke(_say(3), _config("twin"))
        ids, twin_ids = (_checkpoint_ids(checkpointer, t) for t in ("pruned", "twin"))
        assert head in ids and len(ids) < len(twin_ids)
        _assert_same_values(graph)


def test_keep_latest_keeps_a_delta_channel_that_became_a_plain_one() -> None:
    with _checkpointer_postgres() as checkpointer:
        delta_graph, graph = _graph(checkpointer, DeltaState), _graph(checkpointer)
        for thread_id in ("pruned", "twin"):
            for i in range(3):
                delta_graph.invoke(_say(i), _config(thread_id))
            # Leaves `notes` to be read from the older checkpoints, and names no
            # DeltaChannel.
            graph.update_state(_config(thread_id), _say(3), as_node="reply")

        for _ in range(2):
            checkpointer.prune(["pruned"])

            _assert_same_values(graph)
        for thread_id in ("pruned", "twin"):
            graph.invoke(_say(4), _config(thread_id))
        _assert_same_values(graph)


@pytest.mark.parametrize("schema", STATES)
@pytest.mark.parametrize("make_checkpointer", ASYNC)
async def test_akeep_latest_keeps_a_pending_interrupt_resumable(
    make_checkpointer: Any, schema: type
) -> None:
    async with make_checkpointer() as checkpointer:
        graph = _graph(checkpointer, schema, ask=True)
        for thread_id in ("pruned", "twin"):
            for i in range(2):
                await graph.ainvoke(_say(i), _config(thread_id))
                await graph.ainvoke(Command(resume=f"yes {i}"), _config(thread_id))
            await graph.ainvoke(_say(2), _config(thread_id))
        before = await graph.aget_state(_config("pruned"))

        await checkpointer.aprune(["pruned"])

        head, *history = await _acheckpoint_ids(checkpointer, "pruned")
        assert head == before.config["configurable"]["checkpoint_id"]
        if schema is State:
            assert not history
        after = await graph.aget_state(_config("pruned"))
        assert _unpruned(after) == _unpruned(before)
        for thread_id in ("pruned", "twin"):
            await graph.ainvoke(Command(resume="yes 2"), _config(thread_id))
        assert (await graph.aget_state(_config("pruned"))).values == (
            await graph.aget_state(_config("twin"))
        ).values
