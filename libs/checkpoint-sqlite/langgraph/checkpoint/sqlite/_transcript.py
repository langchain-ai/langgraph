from __future__ import annotations

from typing import Any

from aiosqlite import Cursor
from langgraph.checkpoint.base import (
    ChannelVersions,
    SerializerProtocol,
    TranscriptConflictError,
)
from langgraph.checkpoint.serde.types import (
    _Transcript,
    _TranscriptEntry,
    _TranscriptRef,
    _TranscriptWrite,
)

_TRANSCRIPT_SCHEMA = (
    """
CREATE TABLE IF NOT EXISTS transcripts (
    thread_id TEXT NOT NULL,
    checkpoint_ns TEXT NOT NULL,
    transcript_id TEXT NOT NULL,
    parent_transcript_id TEXT,
    fork_seq INTEGER,
    PRIMARY KEY (thread_id, checkpoint_ns, transcript_id)
)
""",
    """
CREATE TABLE IF NOT EXISTS transcript_entries (
    thread_id TEXT NOT NULL,
    checkpoint_ns TEXT NOT NULL,
    transcript_id TEXT NOT NULL,
    seq INTEGER NOT NULL,
    message_id TEXT NOT NULL,
    type TEXT NOT NULL,
    value BLOB NOT NULL,
    PRIMARY KEY (thread_id, checkpoint_ns, transcript_id, seq)
)
""",
)


async def create_tables(cur: Cursor) -> None:
    for statement in _TRANSCRIPT_SCHEMA:
        await cur.execute(statement)


async def tables_exist(cur: Cursor) -> bool:
    await cur.execute(
        "SELECT 1 FROM sqlite_master WHERE type = ? AND name = ?",
        ("table", "transcripts"),
    )
    return await cur.fetchone() is not None


def empty_transcript(ref: _TranscriptRef) -> _Transcript:
    if ref.head != 0:
        raise ValueError(
            f"transcript {ref.transcript_id}: no entries through head {ref.head}"
        )
    return _Transcript(ref.transcript_id, [], False)


def transcript_writes(values: dict[str, Any]) -> dict[str, _TranscriptWrite]:
    return {
        k: _TranscriptWrite(v.transcript_id, v.head, v.head)
        if isinstance(v, _TranscriptRef)
        else v
        for k, v in values.items()
        if isinstance(v, (_TranscriptWrite, _TranscriptRef))
    }


async def _checkpoint_values(
    cur: Cursor,
    serde: SerializerProtocol,
    scope: tuple[str, str],
    checkpoint_id: str | None,
) -> dict[str, Any] | None:
    if checkpoint_id is None:
        return None
    await cur.execute(
        "SELECT type, checkpoint FROM checkpoints WHERE thread_id = ? AND checkpoint_ns = ? AND checkpoint_id = ?",
        (*scope, checkpoint_id),
    )
    row = await cur.fetchone()
    return (
        None if row is None else serde.loads_typed(tuple(row)).get("channel_values", {})
    )


async def _transcript_info(
    cur: Cursor, scope: tuple[str, str], transcript_id: str
) -> tuple[str | None, int | None, int] | None:
    await cur.execute(
        """SELECT t.parent_transcript_id, t.fork_seq, COALESCE((
            SELECT MAX(e.seq) FROM transcript_entries e
            WHERE (e.thread_id, e.checkpoint_ns, e.transcript_id) = (t.thread_id, t.checkpoint_ns, t.transcript_id)
        ), t.fork_seq, 0)
        FROM transcripts t WHERE (t.thread_id, t.checkpoint_ns, t.transcript_id) = (?, ?, ?)""",
        (*scope, transcript_id),
    )
    return await cur.fetchone()


async def put_transcripts(
    cur: Cursor,
    serde: SerializerProtocol,
    scope: tuple[str, str],
    checkpoint_id: str,
    parent_id: str | None,
    writes: dict[str, _TranscriptWrite],
    new_versions: ChannelVersions,
) -> dict[str, _TranscriptRef] | None:
    refs = {k: _TranscriptRef(w.transcript_id, w.head) for k, w in writes.items()}
    if len({r.transcript_id for r in refs.values()}) != len(refs):
        raise ValueError("a checkpoint cannot write a transcript twice")
    for w in writes.values():
        if any(
            not isinstance(e.message_id, str) or not e.message_id for e in w.entries
        ):
            raise ValueError(
                f"transcript {w.transcript_id}: entries need a non-empty message_id"
            )

    saved = await _checkpoint_values(cur, serde, scope, checkpoint_id)
    if saved is not None:
        if {k: v for k, v in saved.items() if isinstance(v, _TranscriptRef)} != refs:
            raise ValueError(
                f"replay of checkpoint {checkpoint_id} changes its transcript pointers"
            )
        for w in writes.values():
            if w.entries:
                seqs = [e.seq for e in w.entries]
                await cur.execute(
                    """SELECT seq, message_id FROM transcript_entries
                    WHERE (thread_id, checkpoint_ns, transcript_id) = (?, ?, ?) AND seq BETWEEN ? AND ?""",
                    (*scope, w.transcript_id, min(seqs), max(seqs)),
                )
                stored = {seq: message_id for seq, message_id in await cur.fetchall()}
                if any(stored.get(e.seq) != e.message_id for e in w.entries):
                    raise TranscriptConflictError(
                        f"replay of checkpoint {checkpoint_id} changes entries of transcript {w.transcript_id}"
                    )
        return None

    parent = await _checkpoint_values(cur, serde, scope, parent_id) or {}
    parent_heads = {
        v.transcript_id: v.head
        for k in writes
        if isinstance(v := parent.get(k), _TranscriptRef)
    }
    for k, w in writes.items():
        tid = w.transcript_id
        if (w.parent_transcript_id is None) != (w.fork_seq is None):
            raise ValueError(
                f"transcript {tid}: parent_transcript_id and fork_seq go together"
            )
        info = await _transcript_info(cur, scope, tid)
        if (
            info is not None
            and w.parent_transcript_id is not None
            and info[:2] != (w.parent_transcript_id, w.fork_seq)
        ):
            raise ValueError(f"transcript {tid}: fork point differs from its own")
        if k not in new_versions:
            if info is None or w.entries or not 0 <= w.base == w.head <= info[2]:
                raise ValueError(
                    f"transcript {tid}: a carried pointer must name stored entries without appending"
                )
            continue
        if w.head - w.base != len(w.entries) or any(
            e.seq != seq for seq, e in enumerate(w.entries, w.base + 1)
        ):
            raise ValueError(
                f"transcript {tid}: entries must be seqs {w.base + 1}..{w.head}"
            )

        if info is None:
            if w.base != (w.fork_seq or 0):
                raise ValueError(
                    f"transcript {tid}: base of a new transcript must be its fork_seq or 0"
                )
            if w.parent_transcript_id is not None and w.fork_seq is not None:
                parent_info = await _transcript_info(cur, scope, w.parent_transcript_id)
                if parent_info is None or not 0 <= w.fork_seq <= min(
                    parent_heads.get(w.parent_transcript_id, -1), parent_info[2]
                ):
                    raise ValueError(
                        f"transcript {tid}: the parent checkpoint does not point at {w.parent_transcript_id} through fork_seq {w.fork_seq}"
                    )
            await cur.execute(
                "INSERT INTO transcripts VALUES (?, ?, ?, ?, ?)",
                (*scope, tid, w.parent_transcript_id, w.fork_seq),
            )
        else:
            if w.base != parent_heads.get(tid):
                raise ValueError(
                    f"transcript {tid}: base must match the parent checkpoint's head"
                )
            if w.entries and w.base < info[2]:
                raise TranscriptConflictError(
                    f"transcript {tid} already holds an entry in {w.base + 1}..{w.head}"
                )

        if w.entries:
            await cur.executemany(
                "INSERT INTO transcript_entries VALUES (?, ?, ?, ?, ?, ?, ?)",
                [
                    (*scope, tid, e.seq, e.message_id, *serde.dumps_typed(e.value))
                    for e in w.entries
                ],
            )
    return refs


async def get_transcript(
    cur: Cursor, serde: SerializerProtocol, scope: tuple[str, str], ref: _TranscriptRef
) -> _Transcript:
    await cur.execute(
        """WITH RECURSIVE lineage(transcript_id, head, parent_id, fork_seq) AS (
            SELECT transcript_id, :head, parent_transcript_id, fork_seq FROM transcripts
            WHERE thread_id = :thread AND checkpoint_ns = :ns AND transcript_id = :tid
            UNION ALL
            SELECT t.transcript_id, MIN(l.head, l.fork_seq), t.parent_transcript_id, t.fork_seq
            FROM lineage l JOIN transcripts t ON t.transcript_id = l.parent_id
            WHERE t.thread_id = :thread AND t.checkpoint_ns = :ns
        )
        SELECT e.seq, e.message_id, e.type, e.value FROM lineage l
        JOIN transcript_entries e ON e.transcript_id = l.transcript_id
        WHERE e.thread_id = :thread AND e.checkpoint_ns = :ns AND e.seq <= l.head
        UNION ALL
        SELECT 0, NULL, NULL, NULL WHERE EXISTS (
            SELECT 1 FROM transcript_entries
            WHERE thread_id = :thread AND checkpoint_ns = :ns AND transcript_id = :tid AND seq > :head
        )
        ORDER BY 1""",
        {
            "thread": scope[0],
            "ns": scope[1],
            "tid": ref.transcript_id,
            "head": ref.head,
        },
    )
    rows = await cur.fetchall()
    has_later_entries = bool(rows and rows[0][0] == 0)
    entries = [
        _TranscriptEntry(seq, mid, serde.loads_typed((type_, value)))
        for seq, mid, type_, value in rows[has_later_entries:]
    ]
    if len(entries) != ref.head:
        raise ValueError(
            f"transcript {ref.transcript_id}: {len(entries)} entries through head {ref.head}"
        )
    return _Transcript(ref.transcript_id, entries, has_later_entries)
