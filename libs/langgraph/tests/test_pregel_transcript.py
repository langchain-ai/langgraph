import asyncio
import itertools
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Awaitable, Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Annotated, Any

import pytest
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    RemoveMessage,
    ToolMessage,
)
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    BaseCheckpointSaver,
    Checkpoint,
    CheckpointMetadata,
    TranscriptConflictError,
)
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.types import _TranscriptRef, _TranscriptWrite
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from typing_extensions import TypedDict

from langgraph.channels.delta import DeltaChannel
from langgraph.channels.transcript import TranscriptChannel
from langgraph.graph import START, StateGraph
from langgraph.graph.message import (
    REMOVE_ALL_MESSAGES,
    _messages_delta_reducer,
    add_messages,
    input_message_id,
)
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import (
    Command,
    Durability,
    Overwrite,
    Send,
    StateSnapshot,
    StateUpdate,
    interrupt,
)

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
        self.search_texts: list[str | None] = []

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: dict[str, Any],
    ) -> RunnableConfig:
        writes = [
            v
            for v in checkpoint["channel_values"].values()
            if isinstance(v, _TranscriptWrite)
        ]
        self.puts.append([(v.transcript_id, e.seq) for v in writes for e in v.entries])
        self.search_texts += [e.search_text for v in writes for e in v.entries]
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


def test_saver_receives_the_search_text_the_channel_chose() -> None:
    needle = f"needle-{uuid.uuid4().hex}"

    def sent(channel: TranscriptChannel) -> list[str | None]:
        class Searched(TypedDict):
            messages: Annotated[list[AnyMessage], channel]

        saver = RecordingSaver()
        graph = (
            StateGraph(Searched)
            .add_node("reply", lambda s: {"messages": [AIMessage("hi", id="a")]})
            .add_edge(START, "reply")
            .compile(checkpointer=saver)
        )
        graph.invoke(
            {"messages": [HumanMessage("hello", id="h")]},
            {"configurable": {"thread_id": "t"}},
        )
        return saver.search_texts

    custom = TranscriptChannel(list, search_text=lambda m: f"{needle} {m.id}")
    assert sent(custom) == [f"{needle} h", f"{needle} a"]
    assert sent(TranscriptChannel(list, search_text=None)) == [None, None]


def test_schemas_must_agree_on_search_text() -> None:
    class Custom(TypedDict):
        messages: Annotated[list[AnyMessage], TranscriptChannel(list, search_text=str)]

    class Inline(TypedDict):
        messages: Annotated[
            list[AnyMessage], TranscriptChannel(list, search_text=lambda m: "x")
        ]

    class InlineInput(Inline):
        pass

    with pytest.raises(ValueError, match="different type"):
        StateGraph(State, input_schema=Custom)
    with pytest.raises(ValueError, match="different type"):
        StateGraph(State, input_schema=Inline)
    StateGraph(State, input_schema=State)
    StateGraph(Inline, input_schema=InlineInput)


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


def ask_after_reply(schema: type, saver: BaseCheckpointSaver) -> CompiledStateGraph:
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


async def test_sqlite_interrupt_and_resume_after_reopen(
    durability: Durability, tmp_path: Path
) -> None:
    db = str(tmp_path / "checkpoints.sqlite")
    async with AsyncSqliteSaver.from_conn_string(db) as saver:
        graph = ask_after_reply(State, saver)
        await graph.ainvoke(
            {"messages": [HumanMessage("hi", id="h")]}, CONFIG, durability=durability
        )

    async with AsyncSqliteSaver.from_conn_string(db) as saver:
        graph = ask_after_reply(State, saver)
        waiting = await graph.aget_state(CONFIG)
        assert waiting.next == ("ask",)
        assert [m.content for m in waiting.values["messages"]] == ["hi", "reply"]
        out = await graph.ainvoke(Command(resume="yes"), CONFIG, durability=durability)
        assert [m.content for m in out["messages"]] == ["hi", "reply", "yes"]
        assert (await graph.aget_state(CONFIG)).values == out

        await graph.aupdate_state(
            CONFIG, {"messages": [HumanMessage("edited", id="h")]}
        )
        assert [
            m.content for m in (await graph.aget_state(CONFIG)).values["messages"]
        ] == ["edited", "reply", "yes"]
        assert (await graph.aget_state(waiting.config)).values == waiting.values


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


class Api:
    """Drives a graph through its sync or its async methods."""

    def __init__(self, compiled: CompiledStateGraph, *, use_async: bool) -> None:
        self.compiled = compiled
        self.use_async = use_async

    async def invoke(
        self, input: Any, config: RunnableConfig = CONFIG, **kwargs: Any
    ) -> Any:
        if self.use_async:
            return await self.compiled.ainvoke(input, config, **kwargs)
        return self.compiled.invoke(input, config, **kwargs)

    async def get_state(self, config: RunnableConfig = CONFIG) -> StateSnapshot:
        if self.use_async:
            return await self.compiled.aget_state(config)
        return self.compiled.get_state(config)

    async def update_state(
        self, config: RunnableConfig, values: Any, as_node: str
    ) -> RunnableConfig:
        if self.use_async:
            return await self.compiled.aupdate_state(config, values, as_node)
        return self.compiled.update_state(config, values, as_node)

    async def bulk_update_state(
        self, config: RunnableConfig, supersteps: Sequence[Sequence[StateUpdate]]
    ) -> RunnableConfig:
        if self.use_async:
            return await self.compiled.abulk_update_state(config, supersteps)
        return self.compiled.bulk_update_state(config, supersteps)

    async def history(self) -> list[tuple[Any, ...]]:
        if self.use_async:
            return await ahistory(self.compiled)
        return history(self.compiled)

    async def latest(self, before: str | None = None) -> RunnableConfig:
        if self.use_async:
            snapshots = [s async for s in self.compiled.aget_state_history(CONFIG)]
        else:
            snapshots = list(self.compiled.get_state_history(CONFIG))
        return next(
            s.config for s in snapshots if before is None or s.next == (before,)
        )


@pytest.fixture(params=[False, True], ids=["invoke", "ainvoke"])
def use_async(request: pytest.FixtureRequest) -> bool:
    return request.param


async def assert_api_matches_add_messages(
    use_async: bool,
    build: Graph,
    scenario: Callable[[Api], Awaitable[Any]],
    saver: RecordingSaver | None = None,
    plain_saver: InMemorySaver | None = None,
) -> RecordingSaver:
    saver = RecordingSaver() if saver is None else saver
    plain_saver = InMemorySaver() if plain_saver is None else plain_saver
    graph = Api(build(State, saver), use_async=use_async)
    plain = Api(build(PlainState, plain_saver), use_async=use_async)

    assert await scenario(graph) == await scenario(plain)
    assert await graph.history() == await plain.history()
    return saver


@pytest.mark.parametrize("replay", [False, True], ids=["new_input", "replay"])
async def test_a_run_from_an_older_checkpoint_forks_and_both_branches_keep_appending(
    use_async: bool, durability: Durability, replay: bool
) -> None:
    async def scenario(graph: Api) -> list[Any]:
        await graph.invoke({"messages": [HumanMessage("hi", id="h")]})
        end_of_first_run = await graph.latest()
        await graph.invoke({"messages": [HumanMessage("again", id="h-1")]})
        old_branch = await graph.latest()
        if replay:
            middle_of_second_run = await graph.latest(before="second")
            await graph.invoke(None, middle_of_second_run, durability=durability)
        else:
            instead = {"messages": [HumanMessage("instead", id="h-2")]}
            await graph.invoke(instead, end_of_first_run, durability=durability)
        new_branch = await graph.latest()
        read_back = [
            (await graph.get_state(head)).values for head in (old_branch, new_branch)
        ]
        for head in (old_branch, new_branch):
            more = {"messages": [HumanMessage("more", id="more")]}
            await graph.invoke(more, head, durability=durability)
        return read_back

    saver = await assert_api_matches_add_messages(use_async, two_replies, scenario)

    assert_each_entry_sent_once(saver)
    assert len(saver.transcript_ids) == 2


# Each row is the messages of one `update_state` call as node `first`, then a
# run. The count is how many transcripts the thread ends with when the update
# is on the latest checkpoint: 1 if the update kept its messages, 2 if it
# forked. On the older checkpoint before `second`, whose transcript already
# holds a later message, every row ends with 2.
UPDATES = [
    pytest.param(lambda saved: [HumanMessage("note", id="note")], 1, id="append"),
    pytest.param(lambda saved: [AIMessage("fixed", id="ai-0")], 2, id="edit"),
    pytest.param(lambda saved: [RemoveMessage(id="ai-0")], 2, id="remove"),
    pytest.param(lambda saved: [RemoveMessage(id=saved[-1].id)], 2, id="remove_last"),
    pytest.param(
        lambda saved: [
            RemoveMessage(id=REMOVE_ALL_MESSAGES),
            HumanMessage("summary", id="summary"),
        ],
        2,
        id="remove_all",
    ),
    pytest.param(
        lambda saved: Overwrite([HumanMessage("only", id="only")]), 2, id="overwrite"
    ),
    pytest.param(
        lambda saved: Overwrite([*saved, HumanMessage("more", id="more")]),
        1,
        id="overwrite_with_more",
    ),
    pytest.param(lambda saved: Overwrite(saved), 1, id="overwrite_unchanged"),
    pytest.param(lambda saved: saved, 1, id="resend_unchanged"),
]


@pytest.mark.parametrize("older", [False, True], ids=["latest", "older"])
@pytest.mark.parametrize(("update", "transcripts"), UPDATES)
async def test_a_thread_forks_after_update_state_unless_it_kept_the_latest_messages(
    use_async: bool,
    older: bool,
    update: Callable[[list[AnyMessage]], Any],
    transcripts: int,
) -> None:
    async def scenario(graph: Api) -> None:
        await graph.invoke({"messages": [HumanMessage("hi", id="h")]})
        target = await graph.latest(before="second" if older else None)
        saved = (await graph.get_state(target)).values["messages"]
        await graph.update_state(target, {"messages": update(saved)}, "first")
        await graph.invoke({"messages": [HumanMessage("next", id="h-1")]})

    saver = await assert_api_matches_add_messages(use_async, two_replies, scenario)

    assert_each_entry_sent_once(saver)
    assert len(saver.transcript_ids) == (2 if older else transcripts)


@pytest.mark.parametrize("older", [False, True], ids=["latest", "older"])
async def test_a_copied_checkpoint_points_at_its_sources_messages_without_new_entries(
    use_async: bool, older: bool
) -> None:
    saver = RecordingSaver()
    graph = Api(two_replies(State, saver), use_async=use_async)
    await graph.invoke({"messages": [HumanMessage("hi", id="h")]})
    source = await graph.latest(before="second" if older else None)

    copy = await graph.update_state(source, None, "__copy__")

    assert saver.puts[-1] == []
    assert saver.ref(copy) == saver.ref(source)
    copied, original = [await graph.get_state(c) for c in (copy, source)]
    assert copied.values == original.values


def as_node(name: str, *messages: AnyMessage) -> StateUpdate:
    return StateUpdate({"messages": list(messages)}, name)


def human(name: str) -> HumanMessage:
    return HumanMessage(name, id=name)


# Each row is the supersteps of one `bulk_update_state` call, then a run. The
# counts are how many transcripts the thread ends with when the call is on the
# latest checkpoint and on the older one before `second`. Each superstep is
# saved, so each one that changes a message saved before it forks again.
BULK_UPDATES = [
    pytest.param(
        [[as_node("first", human("a"))], [as_node("second", human("b"))]],
        1,
        2,
        id="appends",
    ),
    pytest.param(
        [
            [as_node("first", human("a")), as_node("second", human("b"))],
            [as_node("first", human("c"))],
        ],
        1,
        2,
        id="two_updates_in_one_superstep",
    ),
    pytest.param(
        [
            [as_node("first", human("a"))],
            [as_node("second", AIMessage("fixed", id="ai-0"))],
            [as_node("first", RemoveMessage(id="a"))],
        ],
        3,
        4,
        id="append_edit_remove",
    ),
    pytest.param(
        [
            [as_node("first", RemoveMessage(id=REMOVE_ALL_MESSAGES), human("summary"))],
            [as_node("first", human("c"))],
        ],
        2,
        2,
        id="remove_all_then_append",
    ),
    pytest.param(
        [
            [StateUpdate({"messages": Overwrite([human("only")])}, "first")],
            [as_node("second", human("c"))],
        ],
        2,
        2,
        id="overwrite_then_append",
    ),
    pytest.param([[StateUpdate(None, "__copy__")]], 1, 2, id="copy"),
    pytest.param(
        [
            [StateUpdate(None, "__copy__")],
            [as_node("first", AIMessage("fixed", id="ai-0"))],
        ],
        2,
        2,
        id="copy_then_edit",
    ),
]


@pytest.mark.parametrize("older", [False, True], ids=["latest", "older"])
@pytest.mark.parametrize(("supersteps", "on_latest", "on_older"), BULK_UPDATES)
async def test_bulk_update_state_forks_at_each_superstep_that_changes_a_saved_message(
    use_async: bool,
    older: bool,
    supersteps: list[list[StateUpdate]],
    on_latest: int,
    on_older: int,
) -> None:
    async def scenario(graph: Api) -> None:
        await graph.invoke({"messages": [HumanMessage("hi", id="h")]})
        target = await graph.latest(before="second" if older else None)
        await graph.bulk_update_state(target, supersteps)
        await graph.invoke({"messages": [HumanMessage("next", id="h-1")]})

    saver = await assert_api_matches_add_messages(use_async, two_replies, scenario)

    assert_each_entry_sent_once(saver)
    assert len(saver.transcript_ids) == (on_older if older else on_latest)


class RollbackSaver(RecordingSaver):
    """Adds the `delete_for_runs` a rollback calls, which `InMemorySaver` lacks.

    With `drop_entries` it also drops every transcript entry that no remaining
    checkpoint reads.
    """

    def __init__(self, *, drop_entries: bool = False) -> None:
        super().__init__()
        self.drop_entries = drop_entries

    def delete_for_runs(self, run_ids: Sequence[str]) -> None:
        for run_id in run_ids:
            for saved in list(self.list(None, filter={"run_id": run_id})):
                c = saved.config["configurable"]
                key = (c["thread_id"], c["checkpoint_ns"], c["checkpoint_id"])
                del self.storage[key[0]][key[1]][key[2]]
                self.writes.pop(key, None)
        if self.drop_entries:
            self.drop_unread_entries()

    def drop_unread_entries(self) -> None:
        read: dict[tuple[str, str, str], int] = {}
        for saved in self.list(None):
            ref = saved.checkpoint["channel_values"].get("messages")
            if ref is None:
                continue
            c = saved.config["configurable"]
            transcript_id, head = ref.transcript_id, ref.head
            while transcript_id is not None:
                key = (c["thread_id"], c["checkpoint_ns"], transcript_id)
                read[key] = max(read.get(key, 0), head)
                fork = self.transcripts[key]
                transcript_id, head = (
                    (fork[0], min(head, fork[1])) if fork else (None, 0)
                )
        for key, entries in self.transcript_entries.items():
            for seq in [s for s in entries if s > read.get(key, 0)]:
                del entries[seq]


class Stopped(Exception):
    pass


def reply_as(name: str) -> Callable[[dict], dict]:
    def reply(state: dict) -> dict:
        return {"messages": [AIMessage(name, id=f"{name}-{len(state['messages'])}")]}

    return reply


def first_then(second: Callable[..., Any]) -> Graph:
    def build(schema: type, saver: InMemorySaver) -> CompiledStateGraph:
        return (
            StateGraph(schema)
            .add_node("first", reply_as("first"))
            .add_node("second", second)
            .add_edge(START, "first")
            .add_edge("first", "second")
            .compile(checkpointer=saver)
        )

    return build


def in_run(run_id: str) -> RunnableConfig:
    return {**CONFIG, "metadata": {"run_id": run_id}}


async def stop_the_second_run_then_run_again(
    graph: Api,
    durability: Durability,
    stop: Callable[[Awaitable[Any]], Awaitable[None]],
    rollback: str,
) -> None:
    hi = {"messages": [HumanMessage("hi", id="h")]}
    await graph.invoke(hi, in_run("r1"), durability=durability)
    again = {"messages": [HumanMessage("again", id="h-1")]}
    await stop(graph.invoke(again, in_run("r2"), durability=durability))
    if rollback != "none":
        graph.compiled.checkpointer.delete_for_runs(["r2"])
    more = {"messages": [HumanMessage("more", id="h-2")]}
    await graph.invoke(more, in_run("r3"), durability=durability)


# A run stops partway. The thread then keeps what it saved, or rolls the run
# back by deleting its checkpoints, leaving or dropping the transcript entries
# they pointed at. The count is how many transcripts the thread ends with after
# one more run, which forks rather than overwrite entries left past its head.
ROLLBACKS = [
    pytest.param("none", 1, id="no_rollback"),
    pytest.param("keep_entries", 2, id="rollback_keeping_entries"),
    pytest.param("drop_entries", 1, id="rollback_dropping_entries"),
]


@pytest.mark.parametrize(("rollback", "transcripts"), ROLLBACKS)
async def test_the_run_after_a_failed_run_continues_from_what_the_thread_kept(
    use_async: bool, durability: Durability, rollback: str, transcripts: int
) -> None:
    def second(state: dict, config: RunnableConfig) -> dict:
        if config["metadata"]["run_id"] == "r2":
            raise Stopped
        return reply_as("second")(state)

    async def fail(run: Awaitable[Any]) -> None:
        with pytest.raises(Stopped):
            await run

    saver = await assert_api_matches_add_messages(
        use_async,
        first_then(second),
        lambda graph: stop_the_second_run_then_run_again(
            graph, durability, fail, rollback
        ),
        saver=RollbackSaver(drop_entries=rollback == "drop_entries"),
        plain_saver=RollbackSaver(),
    )

    assert len(saver.transcript_ids) == transcripts


@pytest.mark.parametrize(("rollback", "transcripts"), ROLLBACKS)
async def test_the_run_after_a_cancelled_run_continues_from_what_the_thread_kept(
    durability: Durability, rollback: str, transcripts: int
) -> None:
    started = asyncio.Event()

    async def second(state: dict, config: RunnableConfig) -> dict:
        if config["metadata"]["run_id"] == "r2":
            started.set()
            await asyncio.Event().wait()
        return reply_as("second")(state)

    async def cancel(run: Awaitable[Any]) -> None:
        started.clear()
        task = asyncio.ensure_future(run)
        await asyncio.wait_for(started.wait(), timeout=10)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    saver = await assert_api_matches_add_messages(
        use_async=True,
        build=first_then(second),
        scenario=lambda graph: stop_the_second_run_then_run_again(
            graph, durability, cancel, rollback
        ),
        saver=RollbackSaver(drop_entries=rollback == "drop_entries"),
        plain_saver=RollbackSaver(),
    )

    assert len(saver.transcript_ids) == transcripts


async def two_turns(graph: Api, durability: Durability, content: Any = "hi") -> None:
    for turn in range(2):
        message = HumanMessage(content, id=f"h-{turn}")
        await graph.invoke({"messages": [message]}, durability=durability)
        if (await graph.get_state()).next:
            await graph.invoke(Command(resume="yes"), durability=durability)


def three_writers(schema: type, saver: InMemorySaver) -> CompiledStateGraph:
    builder = StateGraph(schema)
    for name in ("a", "b", "c"):
        builder.add_node(name, reply_as(name)).add_edge(START, name)
    return builder.compile(checkpointer=saver)


def fan_out(schema: type, saver: InMemorySaver) -> CompiledStateGraph:
    def send(state: dict) -> list[Send]:
        seen = len(state["messages"])
        return [Send("worker", {"n": n, "seen": seen}) for n in range(3)]

    def worker(task: dict) -> dict:
        name = f"worker-{task['n']}"
        return {"messages": [AIMessage(name, id=f"{name}-{task['seen']}")]}

    return (
        StateGraph(schema)
        .add_node("worker", worker)
        .add_conditional_edges(START, send, ["worker"])
        .compile(checkpointer=saver)
    )


def ask_beside_a_reply(schema: type, saver: InMemorySaver) -> CompiledStateGraph:
    def ask(state: dict) -> dict:
        answer = interrupt("anything else?")
        n = len(state["messages"])
        return {"messages": [HumanMessage(answer, id=f"answer-{n}")]}

    return (
        StateGraph(schema)
        .add_node("reply", reply_as("reply"))
        .add_node("ask", ask)
        .add_edge(START, "reply")
        .add_edge(START, "ask")
        .compile(checkpointer=saver)
    )


def edit_and_remove_beside_a_reply(
    schema: type, saver: InMemorySaver
) -> CompiledStateGraph:
    def edit_first(state: dict) -> dict:
        messages = state["messages"]
        if len(messages) < 3:
            return {}
        return {"messages": [messages[0].model_copy(update={"content": "edited"})]}

    def remove_second(state: dict) -> dict:
        messages = state["messages"]
        if len(messages) < 3:
            return {}
        return {"messages": [RemoveMessage(id=messages[1].id)]}

    return (
        StateGraph(schema)
        .add_node("reply", reply_as("reply"))
        .add_node(edit_first)
        .add_node(remove_second)
        .add_edge(START, "reply")
        .add_edge(START, "edit_first")
        .add_edge(START, "remove_second")
        .compile(checkpointer=saver)
    )


# Graphs where several nodes write messages in one step, over two turns. The
# count is how many transcripts the thread ends with: only the step that edits
# a saved message forks.
ONE_STEP_WRITERS = [
    pytest.param(three_writers, 1, id="three_nodes"),
    pytest.param(fan_out, 1, id="send_fan_out"),
    pytest.param(ask_beside_a_reply, 1, id="interrupt_beside_a_reply"),
    pytest.param(
        edit_and_remove_beside_a_reply, 2, id="edit_and_remove_beside_a_reply"
    ),
]


@pytest.mark.parametrize(("build", "transcripts"), ONE_STEP_WRITERS)
async def test_writers_in_one_step_store_messages_in_add_messages_order(
    use_async: bool, durability: Durability, build: Graph, transcripts: int
) -> None:
    saver = await assert_api_matches_add_messages(
        use_async, build, lambda graph: two_turns(graph, durability)
    )

    assert_each_entry_sent_once(saver)
    assert len(saver.transcript_ids) == transcripts


def tool_agent(
    rewrite: Callable[[list[AnyMessage]], list[AnyMessage]] = lambda messages: [],
) -> Graph:
    def build(schema: type, saver: InMemorySaver) -> CompiledStateGraph:
        ids = itertools.count()

        def model(state: dict) -> dict:
            n = next(ids)
            call = {"name": "read_file", "args": {}, "id": f"call-{n}"}
            return {"messages": [AIMessage("", id=f"ai-{n}", tool_calls=[call])]}

        def tool(state: dict) -> dict:
            [call] = state["messages"][-1].tool_calls
            result_id = f"result-{call['id']}"
            result = ToolMessage("contents", tool_call_id=call["id"], id=result_id)
            return {"messages": [result]}

        def reply(state: dict) -> dict:
            done = AIMessage("done", id=f"ai-{next(ids)}")
            return {"messages": [*rewrite(state["messages"]), done]}

        return (
            StateGraph(schema)
            .add_node(model)
            .add_node(tool)
            .add_node(reply)
            .add_edge(START, "model")
            .add_edge("model", "tool")
            .add_edge("tool", "reply")
            .compile(checkpointer=saver)
        )

    return build


def replacing_last(kind: type, change: Callable[[Any], dict[str, Any]]) -> Graph:
    def rewrite(messages: list[AnyMessage]) -> list[AnyMessage]:
        last = next(m for m in reversed(messages) if isinstance(m, kind))
        return [last.model_copy(update=change(last))]

    return tool_agent(rewrite)


def answering_unanswered_tool_calls(
    schema: type, saver: InMemorySaver
) -> CompiledStateGraph:
    ids = itertools.count()

    def patch(state: dict) -> dict:
        messages = state["messages"]
        answered = {m.tool_call_id for m in messages if isinstance(m, ToolMessage)}
        patched: list[AnyMessage] = []
        for m in messages:
            patched.append(m)
            for call in m.tool_calls if isinstance(m, AIMessage) else []:
                if call["id"] not in answered:
                    patched.append(
                        ToolMessage(
                            f"{call['name']} did not complete",
                            tool_call_id=call["id"],
                            id=f"placeholder-{call['id']}",
                        )
                    )
        if len(patched) == len(messages):
            return {}
        return {"messages": [RemoveMessage(id=REMOVE_ALL_MESSAGES), *patched]}

    def model(state: dict) -> dict:
        n = next(ids)
        call = {"name": "send_email", "args": {}, "id": f"call-{n}"}
        return {"messages": [AIMessage("", id=f"ai-{n}", tool_calls=[call])]}

    return (
        StateGraph(schema)
        .add_node(patch)
        .add_node(model)
        .add_edge(START, "patch")
        .add_edge("patch", "model")
        .compile(checkpointer=saver)
    )


def summarizing(schema: type, saver: InMemorySaver) -> CompiledStateGraph:
    ids = itertools.count()

    def summarize(state: dict) -> dict:
        messages = state["messages"]
        if len(messages) < 3:
            return {}
        summary = HumanMessage(
            "summary",
            id=f"summary-{len(messages)}",
            additional_kwargs={"lc_source": "summarization"},
        )
        return {
            "messages": [
                RemoveMessage(id=REMOVE_ALL_MESSAGES),
                summary,
                *messages[-2:],
            ]
        }

    def model(state: dict) -> dict:
        return {"messages": [AIMessage("ok", id=f"ai-{next(ids)}")]}

    return (
        StateGraph(schema)
        .add_node(summarize)
        .add_node(model)
        .add_edge(START, "summarize")
        .add_edge("summarize", "model")
        .compile(checkpointer=saver)
    )


def reviewing_tool_calls(schema: type, saver: InMemorySaver) -> CompiledStateGraph:
    ids = itertools.count()

    def model(state: dict) -> dict:
        n = next(ids)
        calls = [
            {"name": "send_email", "args": {"to": "a"}, "id": f"send-{n}"},
            {"name": "delete_file", "args": {}, "id": f"delete-{n}"},
        ]
        return {"messages": [AIMessage("", id=f"ai-{n}", tool_calls=calls)]}

    def review(state: dict) -> dict:
        call = state["messages"][-1]
        to = interrupt("review")
        send, delete = call.tool_calls
        # Edits the saved call in place and writes the same object back, which
        # the channel must still store as a change.
        call.tool_calls = [{**send, "args": {"to": to}}]
        rejected = ToolMessage(
            "rejected", tool_call_id=delete["id"], id=f"rejected-{delete['id']}"
        )
        return {"messages": [call, rejected]}

    return (
        StateGraph(schema)
        .add_node(model)
        .add_node(review)
        .add_edge(START, "model")
        .add_edge("model", "review")
        .compile(checkpointer=saver)
    )


SCREENSHOT = [
    {"type": "text", "text": "what's wrong here?"},
    {"type": "image", "base64": "aGk=", "mime_type": "image/png"},
]

# Each row but the first rewrites messages the way an agent middleware does,
# over two turns. The first rewrites nothing, which is all the channel sees of a
# middleware that trims a tool's output before it is saved. A rewrite forks
# where it changes a message an earlier put saved. "sync" and "async" put every
# step, so they have saved the turn's own messages by the time it rewrites
# them. "exit" puts once per run, so it saves them already rewritten.
MIDDLEWARE = [
    pytest.param(tool_agent(), 1, 1, id="no_rewrite"),
    pytest.param(
        replacing_last(
            ToolMessage,
            lambda m: {"content": f"saved to /large_tool_results/{m.tool_call_id}"},
        ),
        3,
        1,
        id="tool_output_replaced_on_context_overflow",
    ),
    pytest.param(
        replacing_last(
            HumanMessage,
            lambda m: {"additional_kwargs": {"lc_evicted_to": f"/history/{m.id}.md"}},
        ),
        3,
        1,
        id="large_user_message_tagged",
    ),
    pytest.param(
        replacing_last(
            HumanMessage,
            lambda m: {
                "content": [m.content[0], {"type": "image", "blob": "sha256:0"}]
            },
        ),
        3,
        1,
        id="image_replaced_with_a_reference",
    ),
    pytest.param(
        replacing_last(ToolMessage, lambda m: {"content": "Unsupported content."}),
        3,
        1,
        id="rejected_file_replaced_with_a_note",
    ),
    pytest.param(
        answering_unanswered_tool_calls,
        2,
        1,
        id="placeholder_result_for_an_unanswered_tool_call",
    ),
    pytest.param(summarizing, 2, 2, id="older_messages_replaced_by_a_summary"),
    pytest.param(reviewing_tool_calls, 3, 3, id="reviewed_tool_call_edited_in_place"),
]


@pytest.mark.parametrize(("build", "put_each_step", "put_at_exit"), MIDDLEWARE)
async def test_middleware_rewrites_fork_where_they_change_a_saved_message(
    use_async: bool,
    durability: Durability,
    build: Graph,
    put_each_step: int,
    put_at_exit: int,
) -> None:
    saver = await assert_api_matches_add_messages(
        use_async, build, lambda graph: two_turns(graph, durability, SCREENSHOT)
    )

    assert_each_entry_sent_once(saver)
    expected = put_at_exit if durability == "exit" else put_each_step
    assert len(saver.transcript_ids) == expected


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


class DeltaState(TypedDict):
    messages: Annotated[list[AnyMessage], DeltaChannel(_messages_delta_reducer)]


def echo(schema: type, saver: InMemorySaver) -> CompiledStateGraph:
    def reply(state: dict) -> dict:
        return {"messages": [AIMessage(f"echo {state['messages'][-1].content}")]}

    return (
        StateGraph(schema)
        .add_node("reply", reply)
        .add_edge(START, "reply")
        .compile(checkpointer=saver)
    )


def contents(graph: CompiledStateGraph, config: RunnableConfig) -> list[str]:
    return [m.content for m in graph.get_state(config).values["messages"]]


SWITCHES = pytest.mark.parametrize(
    ("before", "after"),
    [
        (DeltaState, State),
        (PlainState, State),
        (State, DeltaState),
        (State, PlainState),
    ],
    ids=[
        "delta-to-transcript",
        "plain-to-transcript",
        "transcript-to-delta",
        "transcript-to-plain",
    ],
)


@SWITCHES
def test_a_thread_keeps_its_messages_when_the_channel_changes(
    before: type, after: type
) -> None:
    saver = InMemorySaver()
    config: RunnableConfig = {"configurable": {"thread_id": "t"}}
    for content in ("one", "two"):
        echo(before, saver).invoke({"messages": [("human", content)]}, config)

    echo(after, saver).invoke({"messages": [("human", "three")]}, config)

    assert contents(echo(after, saver), config) == [
        "one",
        "echo one",
        "two",
        "echo two",
        "three",
        "echo three",
    ]
    if after is State:
        # The old messages stay where they are: the thread writes no transcript.
        stored = saver.get_tuple(config).checkpoint["channel_values"]["messages"]
        assert isinstance(stored, list)


@SWITCHES
async def test_async_a_thread_keeps_its_messages_when_the_channel_changes(
    before: type, after: type
) -> None:
    saver = InMemorySaver()
    config: RunnableConfig = {"configurable": {"thread_id": "t"}}
    for content in ("one", "two"):
        await echo(before, saver).ainvoke({"messages": [("human", content)]}, config)

    await echo(after, saver).ainvoke({"messages": [("human", "three")]}, config)

    state = await echo(after, saver).aget_state(config)
    assert [m.content for m in state.values["messages"]] == [
        "one",
        "echo one",
        "two",
        "echo two",
        "three",
        "echo three",
    ]


def test_a_thread_whose_writes_are_all_empty_loads_without_its_history() -> None:
    walked: list[Sequence[str]] = []

    class Saver(InMemorySaver):
        def get_delta_channel_history(self, *, config, channels):
            walked.append(channels)
            return super().get_delta_channel_history(config=config, channels=channels)

    saver = Saver()
    config: RunnableConfig = {"configurable": {"thread_id": "t"}}
    graph = (
        StateGraph(State)
        .add_node("noop", lambda state: {"messages": []})
        .add_edge(START, "noop")
        .compile(checkpointer=saver)
    )
    for _ in range(3):
        graph.invoke({"messages": []}, config)
    graph.get_state(config)

    assert not any("messages" in channels for channels in walked)


def test_a_new_thread_whose_first_write_is_empty_writes_a_transcript() -> None:
    saver = InMemorySaver()
    config: RunnableConfig = {"configurable": {"thread_id": "t"}}
    graph = (
        StateGraph(State)
        .add_node("noop", lambda state: {"messages": []})
        .add_edge(START, "noop")
        .compile(checkpointer=saver)
    )
    graph.invoke({"messages": []}, config)

    echo(State, saver).invoke({"messages": [("human", "hi")]}, config)

    stored = saver.get_tuple(config).checkpoint["channel_values"]["messages"]
    assert isinstance(stored, _TranscriptRef)
