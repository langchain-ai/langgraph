"""A checkpoint must never be saved while the writes stored on its parent are in flight."""

import asyncio
import threading
import time
from collections import Counter
from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from typing_extensions import TypedDict

from langgraph.graph import START, StateGraph
from langgraph.types import Durability

pytestmark = pytest.mark.anyio

DURABILITIES: list[Durability] = ["sync", "async"]


class _State(TypedDict):
    x: int


def _inc(state: _State) -> dict:
    return {"x": state["x"] + 1}


def _build(saver: InMemorySaver) -> Any:
    builder = StateGraph(_State)
    builder.add_node("a", _inc)
    builder.add_node("b", _inc)
    builder.add_node("c", _inc)
    builder.add_edge(START, "a")
    builder.add_edge("a", "b")
    builder.add_edge("b", "c")
    return builder.compile(checkpointer=saver)


def _checkpoint_id(config: Any) -> str | None:
    return config["configurable"].get("checkpoint_id")


class _SlowWrites(InMemorySaver):
    """Saves writes slowly, and records each checkpoint saved before the writes
    stored on its parent were."""

    def __init__(self) -> None:
        super().__init__()
        self.in_flight: Counter[str | None] = Counter()
        self.saved_too_early: list[int] = []
        self._lock = threading.Lock()

    def put_writes(
        self, config: Any, writes: Any, task_id: str, task_path: str = ""
    ) -> None:
        with self._lock:
            self.in_flight[_checkpoint_id(config)] += 1
        time.sleep(0.05)
        super().put_writes(config, writes, task_id, task_path)
        with self._lock:
            self.in_flight[_checkpoint_id(config)] -= 1

    def put(
        self, config: Any, checkpoint: Any, metadata: Any, new_versions: Any
    ) -> Any:
        with self._lock:
            if self.in_flight[_checkpoint_id(config)]:
                self.saved_too_early.append(metadata["step"])
        return super().put(config, checkpoint, metadata, new_versions)


class _SlowAsyncWrites(InMemorySaver):
    """Same as `_SlowWrites` for the async methods."""

    def __init__(self) -> None:
        super().__init__()
        self.in_flight: Counter[str | None] = Counter()
        self.saved_too_early: list[int] = []

    async def aput_writes(
        self, config: Any, writes: Any, task_id: str, task_path: str = ""
    ) -> None:
        self.in_flight[_checkpoint_id(config)] += 1
        await asyncio.sleep(0.05)
        await super().aput_writes(config, writes, task_id, task_path)
        self.in_flight[_checkpoint_id(config)] -= 1

    async def aput(
        self, config: Any, checkpoint: Any, metadata: Any, new_versions: Any
    ) -> Any:
        if self.in_flight[_checkpoint_id(config)]:
            self.saved_too_early.append(metadata["step"])
        return await super().aput(config, checkpoint, metadata, new_versions)


@pytest.mark.parametrize("durability", DURABILITIES)
def test_a_checkpoint_waits_for_the_writes_stored_on_its_parent(
    durability: Durability,
) -> None:
    saver = _SlowWrites()
    graph = _build(saver)

    result = graph.invoke(
        {"x": 0}, {"configurable": {"thread_id": "1"}}, durability=durability
    )

    assert result == {"x": 3}
    assert saver.saved_too_early == []


@pytest.mark.parametrize("durability", DURABILITIES)
async def test_a_checkpoint_waits_for_the_writes_stored_on_its_parent_async(
    durability: Durability,
) -> None:
    saver = _SlowAsyncWrites()
    graph = _build(saver)

    result = await graph.ainvoke(
        {"x": 0}, {"configurable": {"thread_id": "1"}}, durability=durability
    )

    assert result == {"x": 3}
    assert saver.saved_too_early == []
