"""Transcript storage in `SqliteSaver` (sync) and `AsyncSqliteSaver`."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import pytest
from langgraph.checkpoint.base import TranscriptConflictError
from langgraph.checkpoint.conformance.spec.test_transcript import (
    ALL_TRANSCRIPT_TESTS,
)
from langgraph.checkpoint.conformance.test_utils import (
    generate_checkpoint,
    generate_metadata,
)
from langgraph.checkpoint.serde.types import (
    _TranscriptEntry,
    _TranscriptRef,
    _TranscriptWrite,
)

from langgraph.checkpoint.sqlite import SqliteSaver, _transcript
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver


class _SyncAsAsync:
    """Lets the async conformance cases drive the sync `SqliteSaver`."""

    def __init__(self, saver: SqliteSaver) -> None:
        self.saver = saver

    async def aput(self, *args: Any) -> Any:
        return self.saver.put(*args)

    async def aget_tuple(self, config: Any) -> Any:
        return self.saver.get_tuple(config)

    async def aget_transcript(self, **kwargs: Any) -> Any:
        return self.saver.get_transcript(**kwargs)


@pytest.mark.parametrize("case", ALL_TRANSCRIPT_TESTS, ids=lambda t: t.__name__)
async def test_sync_saver_passes_transcript_conformance(case: Any) -> None:
    with SqliteSaver.from_conn_string(":memory:") as saver:
        await case(_SyncAsAsync(saver))


def _put(saver: SqliteSaver, thread: str, checkpoint_id: str, write: Any, parent=None):
    cfg: dict[str, Any] = {"configurable": {"thread_id": thread, "checkpoint_ns": ""}}
    if parent:
        cfg["configurable"]["checkpoint_id"] = parent
    return saver.put(
        cfg,
        generate_checkpoint(
            checkpoint_id=checkpoint_id,
            channel_values={"messages": write},
            channel_versions={"messages": 1},
        ),
        generate_metadata(),
        {"messages": 1},
    )


def _entries(*texts: str, start: int = 1) -> list[_TranscriptEntry]:
    return [_TranscriptEntry(start + i, t, t) for i, t in enumerate(texts)]


def test_entries_survive_a_new_connection(tmp_path: Path) -> None:
    db = str(tmp_path / "cp.sqlite")
    with SqliteSaver.from_conn_string(db) as saver:
        _put(saver, "t", "c1", _TranscriptWrite("tr", 0, 2, _entries("a", "b")))
    with SqliteSaver.from_conn_string(db) as saver:
        got = saver.get_transcript(
            config={"configurable": {"thread_id": "t", "checkpoint_ns": ""}},
            ref=_TranscriptRef("tr", 2),
        )
    assert [e.value for e in got.entries] == ["a", "b"]


def test_checkpoint_row_holds_the_pointer_not_the_entries() -> None:
    with SqliteSaver.from_conn_string(":memory:") as saver:
        big = "x" * 10_000
        _put(saver, "t", "c1", _TranscriptWrite("tr", 0, 1, _entries(big)))
        (size,) = saver.conn.execute(
            "SELECT length(checkpoint) FROM checkpoints"
        ).fetchone()
    assert size < 1_000


def test_a_second_saver_on_the_file_cannot_append_over_a_saved_entry(
    tmp_path: Path,
) -> None:
    """Two savers on one file that both append seq 2 after seq 1."""
    db = str(tmp_path / "cp.sqlite")
    with (
        SqliteSaver.from_conn_string(db) as first,
        SqliteSaver.from_conn_string(db) as second,
    ):
        _put(first, "t", "c1", _TranscriptWrite("tr", 0, 1, _entries("a")))
        _put(
            first, "t", "c2", _TranscriptWrite("tr", 1, 2, _entries("b", start=2)), "c1"
        )
        second.setup()
        with pytest.raises(TranscriptConflictError):
            _put(
                second,
                "t",
                "c3",
                _TranscriptWrite("tr", 1, 2, _entries("other", start=2)),
                "c1",
            )
        assert (
            second.get_tuple(
                {
                    "configurable": {
                        "thread_id": "t",
                        "checkpoint_ns": "",
                        "checkpoint_id": "c3",
                    }
                }
            )
            is None
        )


def test_integrity_error_on_insert_is_a_conflict_and_rolls_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A racing writer's row, inserted after the checks ran, fails the put."""

    with SqliteSaver.from_conn_string(":memory:") as saver:
        _put(saver, "t", "c1", _TranscriptWrite("tr", 0, 1, _entries("a")))
        real = _transcript._stored_entries

        def racing(*args: Any) -> Any:
            got = yield from real(*args)
            saver.conn.execute(
                "INSERT INTO transcript_entries VALUES ('t', '', 'tr', 2, 'x', 'null', NULL)"
            )
            return got

        monkeypatch.setattr(_transcript, "_stored_entries", racing)
        with pytest.raises(TranscriptConflictError):
            _put(
                saver,
                "t",
                "c2",
                _TranscriptWrite("tr", 1, 2, _entries("b", start=2)),
                "c1",
            )
        monkeypatch.undo()
        cfg = {"configurable": {"thread_id": "t", "checkpoint_ns": ""}}
        assert (
            saver.get_tuple(
                {**cfg, "configurable": {**cfg["configurable"], "checkpoint_id": "c2"}}
            )
            is None
        )
        assert saver.conn.execute(
            "SELECT COUNT(*) FROM transcript_entries"
        ).fetchone() == (1,)


async def test_async_integrity_error_on_insert_is_a_conflict_and_rolls_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Same as the sync case, through `AsyncSqliteSaver.aput`."""

    async with AsyncSqliteSaver.from_conn_string(":memory:") as saver:

        async def aput(checkpoint_id: str, write: Any, parent: str | None) -> Any:
            cfg: dict[str, Any] = {
                "configurable": {"thread_id": "t", "checkpoint_ns": ""}
            }
            if parent:
                cfg["configurable"]["checkpoint_id"] = parent
            return await saver.aput(
                cfg,
                generate_checkpoint(
                    checkpoint_id=checkpoint_id,
                    channel_values={"messages": write},
                    channel_versions={"messages": 1},
                ),
                generate_metadata(),
                {"messages": 1},
            )

        await aput("c1", _TranscriptWrite("tr", 0, 1, _entries("a")), None)
        real = _transcript._stored_entries

        def racing(*args: Any) -> Any:
            got = yield from real(*args)
            yield (
                "INSERT INTO transcript_entries "
                "VALUES ('t', '', 'tr', 2, 'x', 'null', NULL)",
                (),
            )
            return got

        monkeypatch.setattr(_transcript, "_stored_entries", racing)
        with pytest.raises(TranscriptConflictError):
            await aput("c2", _TranscriptWrite("tr", 1, 2, _entries("b", start=2)), "c1")
        monkeypatch.undo()

        cfg = {"configurable": {"thread_id": "t", "checkpoint_ns": ""}}
        assert (
            await saver.aget_tuple(
                {"configurable": {**cfg["configurable"], "checkpoint_id": "c2"}}
            )
            is None
        )
        async with saver.conn.execute("SELECT COUNT(*) FROM transcript_entries") as cur:
            assert await cur.fetchone() == (1,)
        # The saver still works after the rollback.
        await aput("c2", _TranscriptWrite("tr", 1, 2, _entries("b", start=2)), "c1")
        got = await saver.aget_transcript(config=cfg, ref=_TranscriptRef("tr", 2))
        assert [e.value for e in got.entries] == ["a", "b"]


def test_delete_thread_removes_its_transcripts() -> None:
    with SqliteSaver.from_conn_string(":memory:") as saver:
        _put(saver, "t", "c1", _TranscriptWrite("tr", 0, 1, _entries("a")))
        _put(saver, "u", "c1", _TranscriptWrite("tr", 0, 1, _entries("b")))
        saver.delete_thread("t")
        rows = saver.conn.execute(
            "SELECT thread_id FROM transcript_entries UNION ALL "
            "SELECT thread_id FROM transcripts"
        ).fetchall()
    assert rows == [("u",), ("u",)]


async def test_async_delete_thread_removes_its_transcripts() -> None:
    async with AsyncSqliteSaver.from_conn_string(":memory:") as saver:
        cfg = {"configurable": {"thread_id": "t", "checkpoint_ns": ""}}
        await saver.aput(
            cfg,
            generate_checkpoint(
                channel_values={
                    "messages": _TranscriptWrite("tr", 0, 1, _entries("a"))
                },
                channel_versions={"messages": 1},
            ),
            generate_metadata(),
            {"messages": 1},
        )
        await saver.adelete_thread("t")
        with pytest.raises(ValueError):
            await saver.aget_transcript(config=cfg, ref=_TranscriptRef("tr", 1))


def test_database_from_before_transcripts_gets_the_tables(tmp_path: Path) -> None:
    db = str(tmp_path / "old.sqlite")
    conn = sqlite3.connect(db)
    conn.executescript(
        """
        CREATE TABLE checkpoints (thread_id TEXT NOT NULL, checkpoint_ns TEXT NOT NULL DEFAULT '',
            checkpoint_id TEXT NOT NULL, parent_checkpoint_id TEXT, type TEXT, checkpoint BLOB,
            metadata BLOB, PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id));
        CREATE TABLE writes (thread_id TEXT NOT NULL, checkpoint_ns TEXT NOT NULL DEFAULT '',
            checkpoint_id TEXT NOT NULL, task_id TEXT NOT NULL, idx INTEGER NOT NULL,
            channel TEXT NOT NULL, type TEXT, value BLOB,
            PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id, task_id, idx));
        """
    )
    conn.close()
    with SqliteSaver.from_conn_string(db) as saver:
        _put(saver, "t", "c1", _TranscriptWrite("tr", 0, 1, _entries("a")))
        got = saver.get_transcript(
            config={"configurable": {"thread_id": "t", "checkpoint_ns": ""}},
            ref=_TranscriptRef("tr", 1),
        )
    assert [e.value for e in got.entries] == ["a"]
