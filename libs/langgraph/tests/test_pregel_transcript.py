import asyncio
import itertools
import subprocess
import sys
import threading
import time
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
from langgraph.types import Command, Durability, StateUpdate, interrupt

pytestmark = pytest.mark.anyio

RUN_ID = uuid.UUID("0190c5d2-7f3a-7c11-8a5e-2b9d4e6f1a03")


class State(TypedDict):
    messages: Annotated[list[AnyMessage], TranscriptChannel]


class PlainState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


class RecordingSaver(InMemorySaver):
    def __init__(self) -> None:
        super().__init__()
        self.puts: list[list[tuple[str, int]]] = []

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
        return super().put(config, checkpoint, metadata, new_versions)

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

class FailingSaver(langgraph.checkpoint.memory.InMemorySaver):
    def put(self, *args):
        raise ConnectionError("the save failed")

def build(saver):
    return (
        StateGraph(State)
        .add_node("reply", lambda state: {"messages": [("ai", "hi")]})
        .add_edge(START, "reply")
        .compile(checkpointer=saver)
    )

config = {"configurable": {"thread_id": "t"}}
graph = build(langgraph.checkpoint.memory.InMemorySaver())
graph.invoke({"messages": [("user", "hi")]}, config)
assert len(graph.get_state(config).values["messages"]) == 2

try:
    build(FailingSaver()).invoke({"messages": [("user", "hi")]}, config)
except ConnectionError:
    pass
else:
    raise AssertionError("the failed save raised nothing")
"""
    subprocess.run([sys.executable, "-c", script], check=True)


class RaceState(TypedDict):
    messages: Annotated[list[AnyMessage], TranscriptChannel]
    approved: str


class PlainRaceState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    approved: str


class LaggingSaver(InMemorySaver):
    def __init__(self) -> None:
        super().__init__()
        self.conflicts = 0

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: dict[str, Any],
    ) -> RunnableConfig:
        time.sleep(0.01)
        return self._put(config, checkpoint, metadata, new_versions)

    async def aput(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: dict[str, Any],
    ) -> RunnableConfig:
        await asyncio.sleep(0.01)
        return self._put(config, checkpoint, metadata, new_versions)

    def _put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: dict[str, Any],
    ) -> RunnableConfig:
        try:
            return super().put(config, checkpoint, metadata, new_versions)
        except TranscriptConflictError:
            self.conflicts += 1
            raise


class HoldsUpdates(LaggingSaver):
    def __init__(self) -> None:
        super().__init__()
        self.held = threading.Event()
        self.released = threading.Event()

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: dict[str, Any],
    ) -> RunnableConfig:
        if metadata.get("source") == "update":
            self._wait()
        return super().put(config, checkpoint, metadata, new_versions)

    async def aput(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: dict[str, Any],
    ) -> RunnableConfig:
        if metadata.get("source") == "update":
            await asyncio.to_thread(self._wait)
        return await super().aput(config, checkpoint, metadata, new_versions)

    def _wait(self) -> None:
        self.held.set()
        assert self.released.wait(5), "the update's save was never released"


class Overlap:
    def __init__(self) -> None:
        self.entered = threading.Event()
        self.released = threading.Event()

    def hold(self, answer: str) -> None:
        if answer == "late":
            self.entered.set()
            assert self.released.wait(5), "the late run was never released"


def ask(overlap: Overlap) -> Callable[[dict], dict]:
    def ask(state: dict) -> dict:
        answer = interrupt("approve?")
        overlap.hold(answer)
        return {"messages": [HumanMessage(answer, id=answer)], "approved": answer}

    return ask


def approve(overlap: Overlap) -> Callable[[dict], dict]:
    def approve(state: dict) -> dict:
        answer = interrupt("approve?")
        overlap.hold(answer)
        return {"approved": answer}

    return approve


def reply(state: dict) -> dict:
    return {"messages": [AIMessage("ok", id=f"ok-{state['approved']}")]}


def edit_the_answer(state: dict) -> dict:
    answer = state["approved"]
    return {"messages": [HumanMessage(f"{answer}, edited", id=answer)]}


def ask_then_reply(
    schema: type, saver: InMemorySaver, overlap: Overlap
) -> CompiledStateGraph:
    return (
        StateGraph(schema)
        .add_sequence([("ask", ask(overlap)), ("reply", reply)])
        .add_edge(START, "ask")
        .compile(checkpointer=saver)
    )


def approve_then_reply(
    schema: type, saver: InMemorySaver, overlap: Overlap
) -> CompiledStateGraph:
    return (
        StateGraph(schema)
        .add_sequence([("approve", approve(overlap)), ("reply", reply)])
        .add_edge(START, "approve")
        .compile(checkpointer=saver)
    )


def ask_reply_then_edit_the_answer(
    schema: type, saver: InMemorySaver, overlap: Overlap
) -> CompiledStateGraph:
    return (
        StateGraph(schema)
        .add_sequence(
            [
                ("ask", ask(overlap)),
                ("reply", reply),
                ("check", lambda state: None),
                ("edit", edit_the_answer),
            ]
        )
        .add_edge(START, "ask")
        .compile(checkpointer=saver)
    )


Race = Callable[[type, InMemorySaver, Overlap], CompiledStateGraph]

# Each graph runs twice from one interrupt. The "late" run waits in its first
# step until the "early" run has finished, so both append to the messages they
# loaded and the late run's save comes second. `approve_then_reply` saves a
# step with no messages before its append, and `ask_reply_then_edit_the_answer`
# goes on after the append with a step with no messages and an edit of the
# message it appended. Saves lag 10 ms, so with "async" the late run makes its
# later checkpoints before its conflict is known.
RACES: dict[str, Race] = {
    "ask_then_reply": ask_then_reply,
    "approve_then_reply": approve_then_reply,
    "ask_reply_then_edit_the_answer": ask_reply_then_edit_the_answer,
}


def race(
    build: Race, schema: type, durability: Durability
) -> tuple[CompiledStateGraph, LaggingSaver]:
    saver = LaggingSaver()
    overlap = Overlap()
    graph = build(schema, saver, overlap)
    graph.invoke({"messages": [HumanMessage("hi", id="hi")]}, CONFIG)

    with ThreadPoolExecutor(1) as pool:
        late = pool.submit(
            graph.invoke, Command(resume="late"), CONFIG, durability=durability
        )
        assert overlap.entered.wait(5)
        graph.invoke(Command(resume="early"), CONFIG, durability=durability)
        overlap.released.set()
        late.result(timeout=5)

    graph.invoke({"messages": [HumanMessage("next", id="next")]}, CONFIG)
    return graph, saver


async def arace(
    build: Race, schema: type, durability: Durability
) -> tuple[CompiledStateGraph, LaggingSaver]:
    saver = LaggingSaver()
    overlap = Overlap()
    graph = build(schema, saver, overlap)
    await graph.ainvoke({"messages": [HumanMessage("hi", id="hi")]}, CONFIG)

    late = asyncio.create_task(
        graph.ainvoke(Command(resume="late"), CONFIG, durability=durability)
    )
    assert await asyncio.to_thread(overlap.entered.wait, 5)
    await graph.ainvoke(Command(resume="early"), CONFIG, durability=durability)
    overlap.released.set()
    await asyncio.wait_for(late, 5)

    await graph.ainvoke({"messages": [HumanMessage("next", id="next")]}, CONFIG)
    return graph, saver


@pytest.mark.parametrize("name", RACES)
def test_two_runs_appending_to_one_thread_both_finish_as_with_add_messages(
    name: str, durability: Durability
) -> None:
    graph, saver = race(RACES[name], RaceState, durability)
    plain, _ = race(RACES[name], PlainRaceState, durability)

    assert saver.conflicts == 1, "the late run's save never conflicted"
    assert history(graph) == history(plain)


@pytest.mark.parametrize("name", RACES)
async def test_async_two_runs_appending_to_one_thread_both_finish_as_with_add_messages(
    name: str, durability: Durability
) -> None:
    graph, saver = await arace(RACES[name], RaceState, durability)
    plain, _ = await arace(RACES[name], PlainRaceState, durability)

    assert saver.conflicts == 1, "the late run's save never conflicted"
    assert await ahistory(graph) == await ahistory(plain)


def reply_to_last(state: dict) -> dict:
    return {"messages": [AIMessage("ok", id=f"ok-{state['messages'][-1].id}")]}


def update(graph: CompiledStateGraph, bulk: bool) -> None:
    first = {"messages": [HumanMessage("first", id="first")]}
    if bulk:
        second = {"messages": [HumanMessage("second", id="second")]}
        graph.bulk_update_state(CONFIG, [[StateUpdate(first)], [StateUpdate(second)]])
    else:
        graph.update_state(CONFIG, first)


async def aupdate(graph: CompiledStateGraph, bulk: bool) -> None:
    first = {"messages": [HumanMessage("first", id="first")]}
    if bulk:
        second = {"messages": [HumanMessage("second", id="second")]}
        await graph.abulk_update_state(
            CONFIG, [[StateUpdate(first)], [StateUpdate(second)]]
        )
    else:
        await graph.aupdate_state(CONFIG, first)


def race_an_update(schema: type, bulk: bool) -> tuple[CompiledStateGraph, HoldsUpdates]:
    saver = HoldsUpdates()
    graph = (
        StateGraph(schema)
        .add_node("reply", reply_to_last)
        .add_edge(START, "reply")
        .compile(checkpointer=saver)
    )
    graph.invoke({"messages": [HumanMessage("hi", id="hi")]}, CONFIG)

    with ThreadPoolExecutor(1) as pool:
        updating = pool.submit(update, graph, bulk)
        assert saver.held.wait(5)
        graph.invoke({"messages": [HumanMessage("run", id="run")]}, CONFIG)
        saver.released.set()
        updating.result(timeout=5)

    graph.invoke({"messages": [HumanMessage("next", id="next")]}, CONFIG)
    return graph, saver


async def arace_an_update(
    schema: type, bulk: bool
) -> tuple[CompiledStateGraph, HoldsUpdates]:
    saver = HoldsUpdates()
    graph = (
        StateGraph(schema)
        .add_node("reply", reply_to_last)
        .add_edge(START, "reply")
        .compile(checkpointer=saver)
    )
    await graph.ainvoke({"messages": [HumanMessage("hi", id="hi")]}, CONFIG)

    updating = asyncio.create_task(aupdate(graph, bulk))
    assert await asyncio.to_thread(saver.held.wait, 5)
    await graph.ainvoke({"messages": [HumanMessage("run", id="run")]}, CONFIG)
    saver.released.set()
    await asyncio.wait_for(updating, 5)

    await graph.ainvoke({"messages": [HumanMessage("next", id="next")]}, CONFIG)
    return graph, saver


@pytest.mark.parametrize(
    "bulk", [False, True], ids=["update_state", "bulk_update_state"]
)
def test_an_update_saved_after_a_run_appended_keeps_both_as_with_add_messages(
    bulk: bool,
) -> None:
    graph, saver = race_an_update(State, bulk)
    plain, _ = race_an_update(PlainState, bulk)

    assert saver.conflicts == 1, "the update's save never conflicted"
    assert history(graph) == history(plain)


@pytest.mark.parametrize(
    "bulk", [False, True], ids=["update_state", "bulk_update_state"]
)
async def test_async_an_update_saved_after_a_run_appended_keeps_both_as_with_add_messages(
    bulk: bool,
) -> None:
    graph, saver = await arace_an_update(State, bulk)
    plain, _ = await arace_an_update(PlainState, bulk)

    assert saver.conflicts == 1, "the update's save never conflicted"
    assert await ahistory(graph) == await ahistory(plain)
