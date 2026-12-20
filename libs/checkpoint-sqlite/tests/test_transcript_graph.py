"""Graphs with a `TranscriptChannel` read the same through SqliteSaver and
AsyncSqliteSaver as the same graphs with `add_messages`.

`langgraph` core isn't a dep of `langgraph-checkpoint-sqlite`, so the module is
skipped when it isn't installed.
"""

from __future__ import annotations

import asyncio
import itertools
import sqlite3
from pathlib import Path
from typing import Annotated, Any

import pytest

pytest.importorskip(
    "langgraph.channels.transcript", reason="langgraph core not installed"
)
pytest.importorskip("langgraph.graph", reason="langgraph core not installed")

import aiosqlite
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, RemoveMessage
from langchain_core.runnables import RunnableConfig
from langgraph.channels.transcript import TranscriptChannel  # type: ignore[import-untyped]
from langgraph.checkpoint.serde.types import _TranscriptRef
from langgraph.graph import START, StateGraph  # type: ignore[import-untyped]
from langgraph.graph.message import add_messages  # type: ignore[import-untyped]
from langgraph.types import Command, interrupt  # type: ignore[import-untyped]
from typing_extensions import TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

pytestmark = pytest.mark.anyio

CONFIG: RunnableConfig = {"configurable": {"thread_id": "t"}}
DURABILITIES = ["sync", "async", "exit"]


class State(TypedDict):
    messages: Annotated[list[AnyMessage], TranscriptChannel]


class PlainState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


def replies_then_ask(schema: type, saver: Any) -> Any:
    ids = itertools.count()

    def reply(state: dict) -> dict:
        n = next(ids)
        return {"messages": [AIMessage(f"reply {n}", id=f"ai-{n}")]}

    def ask(state: dict) -> dict:
        n = next(ids)
        answer = interrupt("approve?")
        return {"messages": [HumanMessage(answer, id=f"answer-{n}")]}

    return (
        StateGraph(schema)
        .add_node("first", reply)
        .add_node("second", reply)
        .add_node("ask", ask)
        .add_edge(START, "first")
        .add_edge("first", "second")
        .add_edge("second", "ask")
        .compile(checkpointer=saver)
    )


INPUTS: list[Any] = [
    {"messages": [HumanMessage("hi", id="h-0")]},
    Command(resume="yes"),
    {"messages": [RemoveMessage(id="ai-0")]},
    Command(resume="again"),
    {"messages": [HumanMessage("hi, edited", id="h-0")]},
    Command(resume="done"),
]


def run(graph: Any, durability: str) -> list[tuple[Any, ...]]:
    for value in INPUTS:
        graph.invoke(value, CONFIG, durability=durability)
    # Fork from an older checkpoint and keep appending on the new branch.
    older = list(graph.get_state_history(CONFIG))[4].config
    graph.invoke({"messages": [HumanMessage("branch", id="b")]}, older)
    graph.update_state(CONFIG, {"messages": [AIMessage("note", id="note")]})
    return [(s.values.get("messages"), s.next) for s in graph.get_state_history(CONFIG)]


async def arun(graph: Any, durability: str) -> list[tuple[Any, ...]]:
    for value in INPUTS:
        await graph.ainvoke(value, CONFIG, durability=durability)
    older = [s async for s in graph.aget_state_history(CONFIG)][4].config
    await graph.ainvoke({"messages": [HumanMessage("branch", id="b")]}, older)
    await graph.aupdate_state(CONFIG, {"messages": [AIMessage("note", id="note")]})
    return [
        (s.values.get("messages"), s.next)
        async for s in graph.aget_state_history(CONFIG)
    ]


def assert_stored_as_transcript(saver: Any) -> None:
    saved = saver.get_tuple(CONFIG)
    assert isinstance(saved.checkpoint["channel_values"]["messages"], _TranscriptRef)


@pytest.mark.parametrize("durability", DURABILITIES)
def test_sync_graph_reads_like_add_messages(durability: str) -> None:
    with (
        SqliteSaver.from_conn_string(":memory:") as saver,
        SqliteSaver.from_conn_string(":memory:") as plain_saver,
    ):
        got = run(replies_then_ask(State, saver), durability)
        want = run(replies_then_ask(PlainState, plain_saver), durability)

        assert got == want
        assert len(got) > 10
        assert_stored_as_transcript(saver)


@pytest.mark.parametrize("durability", DURABILITIES)
async def test_async_graph_reads_like_add_messages(durability: str) -> None:
    async with (
        AsyncSqliteSaver.from_conn_string(":memory:") as saver,
        AsyncSqliteSaver.from_conn_string(":memory:") as plain_saver,
    ):
        got = await arun(replies_then_ask(State, saver), durability)
        want = await arun(replies_then_ask(PlainState, plain_saver), durability)

        assert got == want
        assert len(got) > 10
        saved = await saver.aget_tuple(CONFIG)
        assert isinstance(
            saved.checkpoint["channel_values"]["messages"], _TranscriptRef
        )


def test_a_thread_written_by_the_async_saver_reads_through_the_sync_one(
    tmp_path: Path,
) -> None:
    path = str(tmp_path / "graph.db")

    async def write() -> list[tuple[Any, ...]]:
        async with aiosqlite.connect(path) as conn:
            return await arun(replies_then_ask(State, AsyncSqliteSaver(conn)), "sync")

    written = asyncio.run(write())

    def more(graph: Any) -> Any:
        graph.invoke({"messages": [HumanMessage("later", id="later")]}, CONFIG)
        return graph.invoke(Command(resume="ok"), CONFIG)

    with sqlite3.connect(path, check_same_thread=False) as conn:
        graph = replies_then_ask(State, SqliteSaver(conn))
        read = [
            (s.values.get("messages"), s.next) for s in graph.get_state_history(CONFIG)
        ]
        out = more(graph)
    with SqliteSaver.from_conn_string(":memory:") as plain_saver:
        run(replies_then_ask(PlainState, plain_saver), "sync")
        want = more(replies_then_ask(PlainState, plain_saver))

    assert read == written
    assert out == want
