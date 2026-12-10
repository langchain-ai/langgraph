import asyncio
import itertools
import subprocess
import sys
import threading
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Annotated, Any

import pytest
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    RemoveMessage,
)
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    Checkpoint,
    CheckpointMetadata,
    TranscriptConflictError,
)
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.types import _TranscriptRef, _TranscriptWrite
from typing_extensions import TypedDict

from langgraph.channels.transcript import TranscriptChannel
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages, input_message_id
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command, Durability, RetryPolicy, StateUpdate, interrupt

pytestmark = pytest.mark.anyio

RUN_ID = uuid.UUID("0190c5d2-7f3a-7c11-8a5e-2b9d4e6f1a03")


class State(TypedDict):
    messages: Annotated[list[AnyMessage], TranscriptChannel]


class PlainState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


class ApprovalState(TypedDict):
    messages: Annotated[list[AnyMessage], TranscriptChannel]
    approved: str


class RecordingSaver(InMemorySaver):
    def __init__(self) -> None:
        super().__init__()
        self.puts: list[list[tuple[str, int]]] = []
        self.conflicted = threading.Event()

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: dict[str, Any],
    ) -> RunnableConfig:
        self.puts.append(
            [
                (v.transcript_id, e.seq)
                for v in checkpoint["channel_values"].values()
                if isinstance(v, _TranscriptWrite)
                for e in v.entries
            ]
        )
        try:
            return super().put(config, checkpoint, metadata, new_versions)
        except TranscriptConflictError:
            self.conflicted.set()
            raise

    def sent(self) -> list[tuple[str, int]]:
        return [entry for put in self.puts for entry in put]

    @property
    def transcript_ids(self) -> set[str]:
        return {transcript_id for transcript_id, _ in self.sent()}

    def ref(self, config: RunnableConfig) -> _TranscriptRef:
        saved = self.get_tuple(config)
        assert saved is not None
        return saved.checkpoint["channel_values"]["messages"]


def two_replies(schema: type, saver: InMemorySaver) -> CompiledStateGraph:
    ids = itertools.count()

    def reply(state: dict) -> dict:
        n = next(ids)
        return {"messages": [AIMessage(f"reply {n}", id=f"ai-{n}")]}

    return (
        StateGraph(schema)
        .add_node("first", reply)
        .add_node("second", reply)
        .add_edge(START, "first")
        .add_edge("first", "second")
        .compile(checkpointer=saver)
    )


def two_edits(schema: type, saver: InMemorySaver) -> CompiledStateGraph:
    return (
        StateGraph(schema)
        .add_node(
            "edit_once",
            lambda state: {"messages": [HumanMessage("edited once", id="h")]},
        )
        .add_node(
            "edit_twice",
            lambda state: {"messages": [HumanMessage("edited twice", id="h")]},
        )
        .add_edge(START, "edit_once")
        .add_edge("edit_once", "edit_twice")
        .compile(checkpointer=saver)
    )


def ask_after_reply(schema: type, saver: InMemorySaver) -> CompiledStateGraph:
    def ask(state: dict) -> dict:
        return {"messages": [HumanMessage(interrupt("approve?"), id="answer")]}

    return (
        StateGraph(schema)
        .add_node("reply", lambda state: {"messages": [AIMessage("reply", id="ai-0")]})
        .add_node("ask", ask)
        .add_edge(START, "reply")
        .add_edge("reply", "ask")
        .compile(checkpointer=saver)
    )


Graph = Callable[[type, InMemorySaver], CompiledStateGraph]
Scenario = Callable[[CompiledStateGraph, RunnableConfig], Any]

CONFIG: RunnableConfig = {"configurable": {"thread_id": "t"}}


def history(graph: CompiledStateGraph) -> list[tuple[Any, ...]]:
    return [(s.values.get("messages"), s.next) for s in graph.get_state_history(CONFIG)]


async def ahistory(graph: CompiledStateGraph) -> list[tuple[Any, ...]]:
    return [
        (s.values.get("messages"), s.next)
        async for s in graph.aget_state_history(CONFIG)
    ]


def assert_matches_add_messages(build: Graph, scenario: Scenario) -> RecordingSaver:
    saver = RecordingSaver()
    graph = build(State, saver)
    plain = build(PlainState, InMemorySaver())

    scenario(graph, CONFIG)
    scenario(plain, CONFIG)

    assert history(graph) == history(plain)
    return saver


def assert_each_entry_sent_once(saver: RecordingSaver) -> None:
    sent = saver.sent()
    assert len(sent) == len(set(sent)), sent


# Each durability mode puts the messages of a run differently: "sync" and
# "async" put after every step, "exit" once at the end of the run.
ENTRIES_PER_PUT: dict[str, list[int]] = {
    "sync": [1, 1, 1, 1, 1, 1],
    "async": [1, 1, 1, 1, 1, 1],
    "exit": [3, 3],
}


def test_runs_on_one_thread_append_to_one_transcript(durability: Durability) -> None:
    saver = RecordingSaver()
    graph = two_replies(State, saver)

    graph.invoke(
        {"messages": [HumanMessage("hi", id="h-0")]}, CONFIG, durability=durability
    )
    out = graph.invoke(
        {"messages": [HumanMessage("again", id="h-1")]}, CONFIG, durability=durability
    )

    assert [m.id for m in out["messages"]] == [
        *("h-0", "ai-0", "ai-1"),
        *("h-1", "ai-2", "ai-3"),
    ]
    assert graph.get_state(CONFIG).values == out
    transcript_id = saver.ref(CONFIG).transcript_id
    assert saver.sent() == [(transcript_id, seq) for seq in range(1, 7)]
    assert [len(put) for put in saver.puts if put] == ENTRIES_PER_PUT[durability]


async def test_async_runs_on_one_thread_append_to_one_transcript(
    durability: Durability,
) -> None:
    saver = RecordingSaver()
    graph = two_replies(State, saver)

    await graph.ainvoke(
        {"messages": [HumanMessage("hi", id="h-0")]}, CONFIG, durability=durability
    )
    out = await graph.ainvoke(
        {"messages": [HumanMessage("again", id="h-1")]}, CONFIG, durability=durability
    )

    assert [m.id for m in out["messages"]] == [
        *("h-0", "ai-0", "ai-1"),
        *("h-1", "ai-2", "ai-3"),
    ]
    assert (await graph.aget_state(CONFIG)).values == out
    transcript_id = saver.ref(CONFIG).transcript_id
    assert saver.sent() == [(transcript_id, seq) for seq in range(1, 7)]
    assert [len(put) for put in saver.puts if put] == ENTRIES_PER_PUT[durability]


def test_removes_and_edits_fork_and_history_still_reads_every_checkpoint(
    durability: Durability,
) -> None:
    def scenario(graph: CompiledStateGraph, config: RunnableConfig) -> None:
        for messages in (
            [HumanMessage("hi", id="h")],
            [RemoveMessage(id="ai-0")],
            [HumanMessage("hi, edited", id="h")],
        ):
            graph.invoke({"messages": messages}, config, durability=durability)

    saver = assert_matches_add_messages(two_replies, scenario)

    assert_each_entry_sent_once(saver)
    assert len(saver.transcript_ids) == 3, "the remove and the edit each fork"


# A run that edits a saved message twice forks twice when each edit is put
# before the next, and rewrites its own entry when the run is put once.
TRANSCRIPTS_AFTER_TWO_EDITS = {"sync": 3, "async": 3, "exit": 1}


def test_edits_in_one_run_fork_off_the_last_put(durability: Durability) -> None:
    def scenario(graph: CompiledStateGraph, config: RunnableConfig) -> None:
        graph.invoke(
            {"messages": [HumanMessage("hi", id="h")]}, config, durability=durability
        )

    saver = assert_matches_add_messages(two_edits, scenario)

    assert_each_entry_sent_once(saver)
    assert len(saver.transcript_ids) == TRANSCRIPTS_AFTER_TWO_EDITS[durability]


def test_interrupt_and_resume(durability: Durability) -> None:
    saver = RecordingSaver()
    graph = ask_after_reply(State, saver)

    graph.invoke(
        {"messages": [HumanMessage("hi", id="h")]}, CONFIG, durability=durability
    )
    waiting = graph.get_state(CONFIG)
    out = graph.invoke(Command(resume="yes"), CONFIG, durability=durability)

    assert [m.id for m in waiting.values["messages"]] == ["h", "ai-0"]
    assert waiting.next == ("ask",)
    assert [m.content for m in out["messages"]] == ["hi", "reply", "yes"]
    assert graph.get_state(CONFIG).values == out
    transcript_id = saver.ref(CONFIG).transcript_id
    assert saver.sent() == [(transcript_id, seq) for seq in range(1, 4)]


async def test_async_interrupt_and_resume(durability: Durability) -> None:
    saver = RecordingSaver()
    graph = ask_after_reply(State, saver)

    await graph.ainvoke(
        {"messages": [HumanMessage("hi", id="h")]}, CONFIG, durability=durability
    )
    waiting = await graph.aget_state(CONFIG)
    out = await graph.ainvoke(Command(resume="yes"), CONFIG, durability=durability)

    assert [m.id for m in waiting.values["messages"]] == ["h", "ai-0"]
    assert waiting.next == ("ask",)
    assert [m.content for m in out["messages"]] == ["hi", "reply", "yes"]
    assert (await graph.aget_state(CONFIG)).values == out
    transcript_id = saver.ref(CONFIG).transcript_id
    assert saver.sent() == [(transcript_id, seq) for seq in range(1, 4)]


def test_update_state_appends_and_edits_like_add_messages() -> None:
    def scenario(graph: CompiledStateGraph, config: RunnableConfig) -> None:
        graph.invoke({"messages": [HumanMessage("hi", id="h")]}, config)
        graph.update_state(config, {"messages": [HumanMessage("note", id="note")]})
        graph.update_state(config, {"messages": [AIMessage("fixed", id="ai-0")]})
        graph.invoke({"messages": [HumanMessage("again", id="h-1")]}, config)

    assert_each_entry_sent_once(assert_matches_add_messages(two_replies, scenario))


def test_bulk_update_state_reads_like_add_messages() -> None:
    def scenario(graph: CompiledStateGraph, config: RunnableConfig) -> None:
        graph.invoke({"messages": [HumanMessage("hi", id="h")]}, config)
        graph.bulk_update_state(
            config,
            [
                [StateUpdate({"messages": [HumanMessage("a", id="a")]}, "first")],
                [StateUpdate({"messages": [RemoveMessage(id="h")]}, "second")],
                [StateUpdate({"messages": [HumanMessage("b", id="b")]}, "first")],
            ],
        )

    assert_each_entry_sent_once(assert_matches_add_messages(two_replies, scenario))


def test_update_state_on_an_earlier_checkpoint_leaves_later_ones_as_they_were() -> None:
    def scenario(graph: CompiledStateGraph, config: RunnableConfig) -> None:
        graph.invoke({"messages": [HumanMessage("hi", id="h")]}, config)
        after_first = next(
            s for s in graph.get_state_history(config) if s.next == ("second",)
        )
        graph.update_state(
            after_first.config, {"messages": [HumanMessage("aside", id="aside")]}
        )

    assert_each_entry_sent_once(assert_matches_add_messages(two_replies, scenario))


async def test_async_update_state_and_history_read_like_add_messages() -> None:
    saver = RecordingSaver()
    graph = two_replies(State, saver)
    plain = two_replies(PlainState, InMemorySaver())

    for g in (graph, plain):
        await g.ainvoke({"messages": [HumanMessage("hi", id="h")]}, CONFIG)
        await g.aupdate_state(CONFIG, {"messages": [RemoveMessage(id="ai-0")]})
        await g.ainvoke({"messages": [HumanMessage("again", id="h-1")]}, CONFIG)

    assert await ahistory(graph) == await ahistory(plain)
    assert_each_entry_sent_once(saver)


def test_resending_a_saved_message_returns_and_streams_like_add_messages(
    durability: Durability,
) -> None:
    def resend(schema: type) -> tuple[Any, list[Any]]:
        quiet = (
            StateGraph(schema)
            .add_node("quiet", lambda state: {})
            .add_edge(START, "quiet")
            .compile(checkpointer=InMemorySaver())
        )
        replying = two_replies(schema, InMemorySaver())
        hi = {"messages": [HumanMessage("hi", id="h")]}
        for graph in (quiet, replying):
            graph.invoke(hi, CONFIG, durability=durability)

        returned = quiet.invoke(hi, CONFIG, durability=durability)
        streamed = list(
            replying.stream(hi, CONFIG, stream_mode="values", durability=durability)
        )
        return returned, streamed

    assert resend(State) == resend(PlainState)


@pytest.mark.parametrize(
    "message",
    [
        pytest.param(lambda: {"role": "user", "content": "hello"}, id="dict"),
        pytest.param(lambda: ("user", "hello"), id="pair"),
        pytest.param(lambda: "hello", id="string"),
        pytest.param(lambda: HumanMessage("hello", id=None), id="message"),
    ],
)
def test_an_input_message_gets_an_id_from_the_run_id(message: Callable) -> None:
    graph = two_replies(State, InMemorySaver())
    config: RunnableConfig = {"configurable": {"thread_id": "t", "run_id": str(RUN_ID)}}

    out = graph.invoke({"messages": [message()]}, config)

    assert out["messages"][0].id == input_message_id(RUN_ID, "messages", 0)


def test_a_node_message_streams_the_id_it_is_saved_with() -> None:
    graph = (
        StateGraph(State)
        .add_node("reply", lambda state: {"messages": [{"role": "ai", "content": "x"}]})
        .add_edge(START, "reply")
        .compile(checkpointer=InMemorySaver())
    )

    updates = list(
        graph.stream({"messages": [("user", "hi")]}, CONFIG, stream_mode="updates")
    )

    [streamed] = updates[0]["reply"]["messages"]
    saved = graph.get_state(CONFIG).values["messages"][-1]
    assert streamed.get("id") == saved.id


def test_graphs_run_with_a_checkpoint_package_without_transcripts() -> None:
    script = """
import langgraph.checkpoint.base as base
import langgraph.checkpoint.memory
import langgraph.checkpoint.serde.types as types

for name in ("_Transcript", "_TranscriptEntry", "_TranscriptRef", "_TranscriptWrite"):
    delattr(types, name)
delattr(base, "TranscriptConflictError")

from typing import Annotated
from typing_extensions import TypedDict
from langgraph.graph import START, StateGraph, add_messages

class State(TypedDict):
    messages: Annotated[list, add_messages]

graph = (
    StateGraph(State)
    .add_node("reply", lambda state: {"messages": [("ai", "hi")]})
    .add_edge(START, "reply")
    .compile(checkpointer=langgraph.checkpoint.memory.InMemorySaver())
)
config = {"configurable": {"thread_id": "t"}}
graph.invoke({"messages": [("user", "hi")]}, config)
assert len(graph.get_state(config).values["messages"]) == 2
"""
    subprocess.run([sys.executable, "-c", script], check=True)


class Overlap:
    def __init__(self, held: str | None) -> None:
        self.held = held
        self.entered = threading.Event()
        self.released = threading.Event()
        self.replied_to: list[str] = []
        self.followed: list[str] = []

    def hold(self, message_id: str | None) -> None:
        if message_id == self.held:
            self.entered.set()
            assert self.released.wait(5), "the held run was never released"

    def ask_then_reply(self, saver: InMemorySaver) -> CompiledStateGraph:
        return (
            StateGraph(State)
            .add_node("ask", self._ask)
            .add_node("reply", self._reply)
            .add_edge(START, "ask")
            .add_edge("ask", "reply")
            .compile(checkpointer=saver)
        )

    def ask_reply_then_follow(self, saver: RecordingSaver) -> CompiledStateGraph:
        def reply(state: State) -> dict:
            last = state["messages"][-1].id
            if last == self.held:
                assert saver.conflicted.wait(5), "the held run's save never failed"
            return {"messages": [AIMessage("ok", id=f"ok-{last}")]}

        def follow(state: State) -> None:
            self.followed.append(state["messages"][-1].id)

        return (
            StateGraph(State)
            .add_node("ask", self._ask)
            .add_node("reply", reply)
            .add_node("follow", follow)
            .add_edge(START, "ask")
            .add_edge("ask", "reply")
            .add_edge("reply", "follow")
            .compile(checkpointer=saver)
        )

    def approve_then_reply(self, saver: InMemorySaver) -> CompiledStateGraph:
        def approve(state: ApprovalState) -> dict:
            answer = interrupt("approve?")
            self.hold(answer)
            return {"approved": answer}

        def reply(state: ApprovalState) -> dict:
            return {"messages": [AIMessage("ok", id=f"ok-{state['approved']}")]}

        return (
            StateGraph(ApprovalState)
            .add_node("approve", approve)
            .add_node("reply", reply)
            .add_edge(START, "approve")
            .add_edge("approve", "reply")
            .compile(checkpointer=saver)
        )

    def reply_only(self, saver: InMemorySaver) -> CompiledStateGraph:
        return (
            StateGraph(State)
            .add_node("reply", self._reply)
            .add_edge(START, "reply")
            .compile(checkpointer=saver)
        )

    def _ask(self, state: State) -> dict:
        answer = interrupt("approve?")
        self.hold(answer)
        return {"messages": [HumanMessage(answer, id=answer)]}

    def _reply(self, state: State) -> dict:
        last = state["messages"][-1].id
        self.hold(last)
        self.replied_to.append(last)
        return {"messages": [AIMessage("ok", id=f"ok-{last}")]}


def winner_only_history(durability: Durability) -> list[tuple[Any, ...]]:
    graph = Overlap(held=None).ask_then_reply(InMemorySaver())
    graph.invoke({"messages": [HumanMessage("hi", id="hi")]}, CONFIG)
    graph.invoke(Command(resume="early"), CONFIG, durability=durability)
    return history(graph)


def assert_names_the_thread_and_channel(error: TranscriptConflictError) -> None:
    assert str(error) == (
        "Another run wrote to thread 't' after this run loaded it, so this run's "
        "checkpoint, which appends to channel 'messages', was not saved. Run one "
        "run per thread at a time."
    )
    assert isinstance(error.__cause__, TranscriptConflictError), "the saver's error"


# Whether the losing run's `reply` can run. "sync" waits for each save, so it
# fails before `reply`. "async" fails before the first step that starts after
# its failed save is known, and `reply` may start before then. "exit" saves
# only when the run ends.
LOSER_REPLIES = {"sync": {False}, "async": {False, True}, "exit": {True}}


def test_the_second_of_two_runs_appending_to_one_thread_fails_and_the_first_stays(
    durability: Durability,
) -> None:
    saver = RecordingSaver()
    overlap = Overlap(held="late")
    graph = overlap.ask_then_reply(saver)
    graph.invoke({"messages": [HumanMessage("hi", id="hi")]}, CONFIG)

    with ThreadPoolExecutor(1) as pool:
        late = pool.submit(
            graph.invoke, Command(resume="late"), CONFIG, durability=durability
        )
        assert overlap.entered.wait(5)
        graph.invoke(Command(resume="early"), CONFIG, durability=durability)
        overlap.released.set()
        error = late.exception(timeout=5)

    assert isinstance(error, TranscriptConflictError), error
    assert_names_the_thread_and_channel(error)
    assert ("late" in overlap.replied_to) in LOSER_REPLIES[durability]
    assert history(graph) == winner_only_history(durability)

    transcript_id = saver.ref(CONFIG).transcript_id
    out = graph.invoke({"messages": [HumanMessage("next", id="next")]}, CONFIG)
    assert [m.id for m in out["messages"]] == ["hi", "early", "ok-early", "next"]
    assert saver.ref(CONFIG) == (transcript_id, 4)


async def test_async_the_second_of_two_runs_appending_to_one_thread_fails_and_the_first_stays(
    durability: Durability,
) -> None:
    saver = RecordingSaver()
    overlap = Overlap(held="late")
    graph = overlap.ask_then_reply(saver)
    await graph.ainvoke({"messages": [HumanMessage("hi", id="hi")]}, CONFIG)

    late = asyncio.create_task(
        graph.ainvoke(Command(resume="late"), CONFIG, durability=durability)
    )
    assert await asyncio.to_thread(overlap.entered.wait, 5)
    await graph.ainvoke(Command(resume="early"), CONFIG, durability=durability)
    overlap.released.set()
    with pytest.raises(TranscriptConflictError) as error:
        await asyncio.wait_for(late, 5)

    assert_names_the_thread_and_channel(error.value)
    assert ("late" in overlap.replied_to) in LOSER_REPLIES[durability]
    assert await ahistory(graph) == winner_only_history(durability)

    transcript_id = saver.ref(CONFIG).transcript_id
    out = await graph.ainvoke({"messages": [HumanMessage("next", id="next")]}, CONFIG)
    assert [m.id for m in out["messages"]] == ["hi", "early", "ok-early", "next"]
    assert saver.ref(CONFIG) == (transcript_id, 4)


def test_the_losing_run_stops_once_its_async_save_has_failed() -> None:
    saver = RecordingSaver()
    overlap = Overlap(held="late")
    graph = overlap.ask_reply_then_follow(saver)
    graph.invoke({"messages": [HumanMessage("hi", id="hi")]}, CONFIG)

    with ThreadPoolExecutor(1) as pool:
        late = pool.submit(
            graph.invoke, Command(resume="late"), CONFIG, durability="async"
        )
        assert overlap.entered.wait(5)
        graph.invoke(Command(resume="early"), CONFIG, durability="async")
        overlap.released.set()
        error = late.exception(timeout=5)

    assert isinstance(error, TranscriptConflictError), error
    assert_names_the_thread_and_channel(error)
    assert overlap.followed == ["ok-early"], "the losing run went on to `follow`"


async def test_async_the_losing_run_stops_once_its_async_save_has_failed() -> None:
    saver = RecordingSaver()
    overlap = Overlap(held="late")
    graph = overlap.ask_reply_then_follow(saver)
    await graph.ainvoke({"messages": [HumanMessage("hi", id="hi")]}, CONFIG)

    late = asyncio.create_task(
        graph.ainvoke(Command(resume="late"), CONFIG, durability="async")
    )
    assert await asyncio.to_thread(overlap.entered.wait, 5)
    await graph.ainvoke(Command(resume="early"), CONFIG, durability="async")
    overlap.released.set()
    with pytest.raises(TranscriptConflictError) as error:
        await asyncio.wait_for(late, 5)

    assert_names_the_thread_and_channel(error.value)
    assert overlap.followed == ["ok-early"], "the losing run went on to `follow`"


def test_overlapping_runs_from_an_older_checkpoint_each_branch(
    durability: Durability,
) -> None:
    saver = RecordingSaver()
    overlap = Overlap(held="late")
    graph = overlap.reply_only(saver)
    graph.invoke({"messages": [HumanMessage("hi", id="hi")]}, CONFIG)
    older = graph.get_state(CONFIG).config
    graph.invoke({"messages": [HumanMessage("newer", id="newer")]}, CONFIG)

    with ThreadPoolExecutor(1) as pool:
        late = pool.submit(
            graph.invoke,
            {"messages": [HumanMessage("late", id="late")]},
            older,
            durability=durability,
        )
        assert overlap.entered.wait(5)
        other = graph.invoke(
            {"messages": [HumanMessage("other", id="other")]},
            older,
            durability=durability,
        )
        overlap.released.set()
        late_out = late.result(timeout=5)

    assert [m.id for m in late_out["messages"]] == ["hi", "ok-hi", "late", "ok-late"]
    assert [m.id for m in other["messages"]] == ["hi", "ok-hi", "other", "ok-other"]
    assert graph.get_state(CONFIG).values == late_out
    assert len(saver.transcript_ids) == 3, "the thread's first, and one per branch"


# The losing run saves its `approve` step, which appends nothing, before its
# `reply` step conflicts. With "sync" and "async" that save comes after the
# winning run's last, so it is the thread's latest, and `reply`, whose save
# failed, is pending on it. With "exit" the losing run saves nothing before the
# conflict. Each case is what `get_state` shows, then what the next run returns.
AFTER_THE_OVERLAP = {
    "sync": (["hi", "ok-late"], ["hi", "next"]),
    "async": (["hi", "ok-late"], ["hi", "next"]),
    "exit": (["hi", "ok-early"], ["hi", "ok-early", "next"]),
}


def test_a_step_the_losing_run_saved_before_its_conflict_can_be_the_latest(
    durability: Durability,
) -> None:
    overlap = Overlap(held="late")
    graph = overlap.approve_then_reply(InMemorySaver())
    graph.invoke({"messages": [HumanMessage("hi", id="hi")]}, CONFIG)

    with ThreadPoolExecutor(1) as pool:
        late = pool.submit(
            graph.invoke, Command(resume="late"), CONFIG, durability=durability
        )
        assert overlap.entered.wait(5)
        graph.invoke(Command(resume="early"), CONFIG, durability=durability)
        overlap.released.set()
        error = late.exception(timeout=5)

    assert isinstance(error, TranscriptConflictError), error
    assert_names_the_thread_and_channel(error)
    shown, next_run = AFTER_THE_OVERLAP[durability]
    assert [m.id for m in graph.get_state(CONFIG).values["messages"]] == shown
    assert any(
        m.id == "ok-early"
        for s in graph.get_state_history(CONFIG)
        for m in s.values.get("messages", [])
    ), "the winning run's reply stays in the history"

    out = graph.invoke({"messages": [HumanMessage("next", id="next")]}, CONFIG)
    assert [m.id for m in out["messages"]] == next_run


@pytest.mark.parametrize(
    "policy",
    [
        pytest.param(RetryPolicy(max_attempts=3, initial_interval=0), id="default"),
        pytest.param(
            RetryPolicy(max_attempts=3, initial_interval=0, retry_on=Exception),
            id="any-exception",
        ),
    ],
)
def test_a_retry_policy_does_not_retry_a_conflict(policy: RetryPolicy) -> None:
    attempts: list[str] = []

    def write(state: State) -> dict:
        attempts.append("write")
        raise TranscriptConflictError("another run wrote")

    graph = (
        StateGraph(State)
        .add_node("write", write, retry_policy=policy)
        .add_edge(START, "write")
        .compile(checkpointer=InMemorySaver())
    )

    with pytest.raises(TranscriptConflictError):
        graph.invoke({"messages": [HumanMessage("hi", id="hi")]}, CONFIG)
    assert attempts == ["write"]
