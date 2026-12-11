# type: ignore

"""Regression tests for upserts that leave mutable columns stale.

Two ``ON CONFLICT DO UPDATE`` clauses in checkpoint-postgres omit mutable
columns: ``UPSERT_CHECKPOINTS_SQL`` never refreshes ``parent_checkpoint_id``
and ``UPSERT_CHECKPOINT_WRITES_SQL`` never refreshes ``task_path`` (including
the separate copy of the statement in ``shallow.py``). A re-upsert of the same
primary key therefore keeps the old parent / the old task path, which
``InMemorySaver`` and ``SqliteSaver`` do not.

Both cases also carry the read-back assertion from #10078: after each upsert,
the stored ``parent_checkpoint_id`` and ``task_path`` must match the values
just written.
"""

import asyncio
from contextlib import contextmanager
from functools import partial
from selectors import SelectSelector
from typing import Any
from uuid import uuid4

import pytest
from langgraph.checkpoint.base import Checkpoint, empty_checkpoint
from langgraph.checkpoint.serde.types import RESUME

from langgraph.checkpoint.postgres._ainternal import get_connection as aget_connection
from langgraph.checkpoint.postgres._internal import get_connection
from tests.test_async import _saver as _async_saver
from tests.test_sync import _saver


@pytest.fixture
def _asyncio_loop_factory():
    """Override pytest-asyncio's default: psycopg's async mode rejects
    Windows' ProactorEventLoop, so run async tests on a selector loop."""
    return partial(SelectorEventLoopShim)


def SelectorEventLoopShim():
    return asyncio.SelectorEventLoop(SelectSelector())


@contextmanager
def _sync_cursor(saver: Any):
    with get_connection(saver.conn) as conn:
        with conn.cursor() as cur:
            yield cur


SAVER_NAMES = ["base", "pool", "pipe", "shallow"]
# ShallowPostgresSaver keeps a single checkpoint per (thread_id, checkpoint_ns)
# and its checkpoints table has no parent_checkpoint_id column at all, so the
# parent case applies to the three PostgresSaver connection modes only.
PARENT_SAVER_NAMES = ["base", "pool", "pipe"]


def _cp(checkpoint_id: str) -> Checkpoint:
    value = empty_checkpoint()
    value["id"] = checkpoint_id
    return value


def _cfg(saver: Any, tid: str, checkpoint_id: str | None = None) -> dict[str, Any]:
    configurable: dict[str, Any] = {"thread_id": tid, "checkpoint_ns": ""}
    if checkpoint_id is not None:
        configurable["checkpoint_id"] = checkpoint_id
    return {"configurable": configurable}


_PARENT_SQL = (
    "SELECT parent_checkpoint_id FROM checkpoints"
    " WHERE thread_id = %s AND checkpoint_ns = %s AND checkpoint_id = %s"
)
_PATH_SQL = (
    "SELECT task_path FROM checkpoint_writes"
    " WHERE thread_id = %s AND checkpoint_ns = %s"
    " AND checkpoint_id = %s AND task_id = %s"
)


def _stored_parent(saver: Any, tid: str, checkpoint_id: str) -> str | None:
    with _sync_cursor(saver) as cur:
        cur.execute(_PARENT_SQL, (tid, "", checkpoint_id))
        row = cur.fetchone()
    return None if row is None else row["parent_checkpoint_id"]


def _stored_task_path(
    saver: Any, tid: str, checkpoint_id: str, task_id: str
) -> str | None:
    with _sync_cursor(saver) as cur:
        cur.execute(_PATH_SQL, (tid, "", checkpoint_id, task_id))
        row = cur.fetchone()
    return None if row is None else row["task_path"]


async def _astored_parent(saver: Any, tid: str, checkpoint_id: str) -> str | None:
    async with aget_connection(saver.conn) as conn:
        async with conn.cursor() as cur:
            await cur.execute(_PARENT_SQL, (tid, "", checkpoint_id))
            row = await cur.fetchone()
    return None if row is None else row["parent_checkpoint_id"]


async def _astored_task_path(
    saver: Any, tid: str, checkpoint_id: str, task_id: str
) -> str | None:
    async with aget_connection(saver.conn) as conn:
        async with conn.cursor() as cur:
            await cur.execute(_PATH_SQL, (tid, "", checkpoint_id, task_id))
            row = await cur.fetchone()
    return None if row is None else row["task_path"]


@pytest.mark.parametrize("saver_name", PARENT_SAVER_NAMES)
def test_reparent_upsert_keeps_parent_checkpoint_id(saver_name: str) -> None:
    with _saver(saver_name) as saver:
        tid = str(uuid4())
        cfg_a = saver.put(_cfg(saver, tid), _cp("checkpoint-a"), {}, {})
        cfg_second = saver.put(cfg_a, _cp("checkpoint-second"), {}, {})
        # re-parent checkpoint-b from checkpoint-a ...
        saver.put(cfg_a, _cp("checkpoint-b"), {}, {})
        assert _stored_parent(saver, tid, "checkpoint-b") == "checkpoint-a"
        # ... then overwrite the same checkpoint id with parent checkpoint-second
        saver.put(cfg_second, _cp("checkpoint-b"), {}, {})
        # read-back: the stored parent must be the one just written
        assert _stored_parent(saver, tid, "checkpoint-b") == "checkpoint-second"
        # and the contract-level view agrees
        tup = saver.get_tuple(_cfg(saver, tid, "checkpoint-b"))
        assert tup is not None
        assert tup.parent_config["configurable"]["checkpoint_id"] == "checkpoint-second"


@pytest.mark.parametrize("saver_name", SAVER_NAMES)
def test_reupsert_write_keeps_task_path(saver_name: str) -> None:
    with _saver(saver_name) as saver:
        tid = str(uuid4())
        cfg = saver.put(_cfg(saver, tid), empty_checkpoint(), {}, {})
        checkpoint_id = cfg["configurable"]["checkpoint_id"]
        # first write of task-a at z-path
        saver.put_writes(cfg, [(RESUME, "a-1")], "task-a", "z-path")
        assert _stored_task_path(saver, tid, checkpoint_id, "task-a") == "z-path"
        # a different task interleaves between task-a's two writes
        saver.put_writes(cfg, [(RESUME, "b-1")], "task-b", "a-path")
        # same (task_id, idx) re-upserted with an updated task_path
        saver.put_writes(cfg, [(RESUME, "a-2")], "task-a", "a-path")
        # read-back: the stored task_path must be the one just written
        assert _stored_task_path(saver, tid, checkpoint_id, "task-a") == "a-path"
        # and task_path keys pending_writes ordering, so the replay order follows
        tup = saver.get_tuple(cfg)
        assert tup is not None
        assert [write[0] for write in tup.pending_writes] == ["task-a", "task-b"]


@pytest.mark.parametrize("saver_name", PARENT_SAVER_NAMES)
async def test_areparent_upsert_keeps_parent_checkpoint_id(saver_name: str) -> None:
    async with _async_saver(saver_name) as saver:
        tid = str(uuid4())
        cfg_a = await saver.aput(_cfg(saver, tid), _cp("checkpoint-a"), {}, {})
        cfg_second = await saver.aput(cfg_a, _cp("checkpoint-second"), {}, {})
        await saver.aput(cfg_a, _cp("checkpoint-b"), {}, {})
        assert await _astored_parent(saver, tid, "checkpoint-b") == "checkpoint-a"
        await saver.aput(cfg_second, _cp("checkpoint-b"), {}, {})
        assert await _astored_parent(saver, tid, "checkpoint-b") == "checkpoint-second"
        tup = await saver.aget_tuple(_cfg(saver, tid, "checkpoint-b"))
        assert tup is not None
        assert tup.parent_config["configurable"]["checkpoint_id"] == "checkpoint-second"


@pytest.mark.parametrize("saver_name", SAVER_NAMES)
async def test_areupsert_write_keeps_task_path(saver_name: str) -> None:
    async with _async_saver(saver_name) as saver:
        tid = str(uuid4())
        cfg = await saver.aput(_cfg(saver, tid), empty_checkpoint(), {}, {})
        checkpoint_id = cfg["configurable"]["checkpoint_id"]
        await saver.aput_writes(cfg, [(RESUME, "a-1")], "task-a", "z-path")
        assert (
            await _astored_task_path(saver, tid, checkpoint_id, "task-a") == "z-path"
        )
        await saver.aput_writes(cfg, [(RESUME, "b-1")], "task-b", "a-path")
        await saver.aput_writes(cfg, [(RESUME, "a-2")], "task-a", "a-path")
        assert (
            await _astored_task_path(saver, tid, checkpoint_id, "task-a") == "a-path"
        )
        tup = await saver.aget_tuple(cfg)
        assert tup is not None
        assert [write[0] for write in tup.pending_writes] == ["task-a", "task-b"]
