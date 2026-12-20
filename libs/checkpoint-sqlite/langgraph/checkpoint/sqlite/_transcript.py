"""Transcript storage shared by `SqliteSaver` and `AsyncSqliteSaver`.

The checks follow `InMemorySaver`. They are written as generators that yield
`(sql, params)` reads and receive the fetched rows, so the sync and async savers
run the same logic with their own connections.
"""

from __future__ import annotations

from collections.abc import Generator, Iterable, Mapping
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import ChannelVersions, TranscriptConflictError
from langgraph.checkpoint.serde.base import SerializerProtocol
from langgraph.checkpoint.serde.types import (
    _Transcript,
    _TranscriptEntry,
    _TranscriptRef,
    _TranscriptWrite,
)

TRANSCRIPT_TABLES = """
CREATE TABLE IF NOT EXISTS transcripts (
    thread_id TEXT NOT NULL,
    checkpoint_ns TEXT NOT NULL DEFAULT '',
    transcript_id TEXT NOT NULL,
    parent_transcript_id TEXT,
    fork_seq INTEGER,
    PRIMARY KEY (thread_id, checkpoint_ns, transcript_id)
);
CREATE TABLE IF NOT EXISTS transcript_entries (
    thread_id TEXT NOT NULL,
    checkpoint_ns TEXT NOT NULL DEFAULT '',
    transcript_id TEXT NOT NULL,
    seq INTEGER NOT NULL,
    message_id TEXT NOT NULL,
    type TEXT,
    value BLOB,
    PRIMARY KEY (thread_id, checkpoint_ns, transcript_id, seq)
);
"""

INSERT_CHECKPOINT = (
    "INSERT OR REPLACE INTO checkpoints (thread_id, checkpoint_ns, checkpoint_id, "
    "parent_checkpoint_id, type, checkpoint, metadata) VALUES (?, ?, ?, ?, ?, ?, ?)"
)
INSERT_TRANSCRIPT = (
    "INSERT OR IGNORE INTO transcripts (thread_id, checkpoint_ns, transcript_id, "
    "parent_transcript_id, fork_seq) VALUES (?, ?, ?, ?, ?)"
)
# A plain INSERT: a row another writer stored first at the same seq fails the
# primary key, and the saver turns that into `TranscriptConflictError`.
INSERT_ENTRY = (
    "INSERT INTO transcript_entries (thread_id, checkpoint_ns, transcript_id, seq, "
    "message_id, type, value) VALUES (?, ?, ?, ?, ?, ?, ?)"
)
DELETE_THREAD_TRANSCRIPTS = (
    "DELETE FROM transcripts WHERE thread_id = ?",
    "DELETE FROM transcript_entries WHERE thread_id = ?",
)

Read = tuple[str, tuple[Any, ...]]
Rows = list[tuple[Any, ...]]
# (transcript_id, parent_transcript_id, fork_seq), then entry rows
TranscriptRow = tuple[str, str | None, int | None]
EntryRow = tuple[str, str, str, int, str, str, bytes]


class TranscriptPlan:
    """What a `put` stores: the checkpoint values and the transcript rows."""

    __slots__ = ("values", "transcripts", "entries")

    def __init__(
        self,
        values: dict[str, Any],
        transcripts: list[tuple[str, str, str, str | None, int | None]],
        entries: list[EntryRow],
    ) -> None:
        self.values = values
        self.transcripts = transcripts
        self.entries = entries


def _checkpoint_refs(
    serde: SerializerProtocol,
    thread_id: str,
    checkpoint_ns: str,
    checkpoint_id: str,
    channels: Iterable[str],
) -> Generator[Read, Rows, dict[str, _TranscriptRef] | None]:
    """The transcript pointers a stored checkpoint holds, or None if not stored."""
    rows = yield (
        "SELECT type, checkpoint FROM checkpoints WHERE thread_id = ? "
        "AND checkpoint_ns = ? AND checkpoint_id = ?",
        (thread_id, checkpoint_ns, checkpoint_id),
    )
    if not rows:
        return None
    values = serde.loads_typed(rows[0]).get("channel_values") or {}
    return {k: values[k] for k in channels if isinstance(values.get(k), _TranscriptRef)}


def _fork(
    thread_id: str, checkpoint_ns: str, transcript_id: str
) -> Generator[Read, Rows, tuple[bool, tuple[str, int] | None]]:
    """Whether the transcript is stored, and its fork point."""
    rows = yield (
        "SELECT parent_transcript_id, fork_seq FROM transcripts WHERE thread_id = ? "
        "AND checkpoint_ns = ? AND transcript_id = ?",
        (thread_id, checkpoint_ns, transcript_id),
    )
    if not rows:
        return False, None
    parent, fork_seq = rows[0]
    return True, None if parent is None else (parent, fork_seq)


def _last_seq(
    thread_id: str,
    checkpoint_ns: str,
    transcript_id: str,
    fork: tuple[str, int] | None,
) -> Generator[Read, Rows, int]:
    """The seq of the transcript's last entry, counting a fork's shared prefix."""
    rows = yield (
        "SELECT COUNT(*) FROM transcript_entries WHERE thread_id = ? "
        "AND checkpoint_ns = ? AND transcript_id = ?",
        (thread_id, checkpoint_ns, transcript_id),
    )
    return (fork[1] if fork else 0) + rows[0][0]


def _stored_entries(
    thread_id: str, checkpoint_ns: str, transcript_id: str, low: int, high: int
) -> Generator[Read, Rows, dict[int, str]]:
    """seq -> message_id of the transcript's own entries in `low..high`."""
    rows = yield (
        "SELECT seq, message_id FROM transcript_entries WHERE thread_id = ? "
        "AND checkpoint_ns = ? AND transcript_id = ? AND seq BETWEEN ? AND ?",
        (thread_id, checkpoint_ns, transcript_id, low, high),
    )
    return {seq: mid for seq, mid in rows}


def holds_transcript(values: Mapping[str, Any]) -> bool:
    """Whether a checkpoint's values hold a transcript write or pointer."""
    return any(
        isinstance(v, (_TranscriptWrite, _TranscriptRef)) for v in values.values()
    )


def plan_put(
    serde: SerializerProtocol,
    config: RunnableConfig,
    checkpoint_id: str,
    values: Mapping[str, Any],
    new_versions: ChannelVersions,
) -> Generator[Read, Rows, TranscriptPlan]:
    """Check each `_TranscriptWrite` and replace it with its pointer.

    Mirrors `InMemorySaver._put_transcripts`. Nothing is written here: the saver
    stores the returned rows in the same transaction as the checkpoint. A bare
    `_TranscriptRef` is checked as a write with no entries.
    """
    writes = {
        k: _TranscriptWrite(v.transcript_id, v.head, v.head)
        if isinstance(v, _TranscriptRef)
        else v
        for k, v in values.items()
        if isinstance(v, (_TranscriptWrite, _TranscriptRef))
    }
    if not writes:
        return TranscriptPlan(dict(values), [], [])
    stored_values = {
        **values,
        **{k: _TranscriptRef(w.transcript_id, w.head) for k, w in writes.items()},
    }
    thread_id = str(config["configurable"]["thread_id"])
    checkpoint_ns = config["configurable"]["checkpoint_ns"]
    for w in writes.values():
        for e in w.entries:
            if not (isinstance(e.message_id, str) and e.message_id):
                raise ValueError(
                    f"transcript {w.transcript_id}: entry {e.seq} needs a non-empty "
                    "message_id"
                )

    stored_refs = yield from _checkpoint_refs(
        serde, thread_id, checkpoint_ns, checkpoint_id, writes
    )
    if stored_refs is not None:
        # A replay of a stored checkpoint: it must point where it pointed, at
        # entries that are already there.
        for k, w in writes.items():
            if stored_refs.get(k) != _TranscriptRef(w.transcript_id, w.head):
                raise ValueError(
                    f"replay of checkpoint {checkpoint_id} changes the pointer on {k}"
                )
            if not w.entries:
                continue
            seqs = [e.seq for e in w.entries]
            stored = yield from _stored_entries(
                thread_id, checkpoint_ns, w.transcript_id, min(seqs), max(seqs)
            )
            for e in w.entries:
                if stored.get(e.seq) != e.message_id:
                    raise TranscriptConflictError(
                        f"replay of checkpoint {checkpoint_id} changes entry {e.seq} "
                        f"of transcript {w.transcript_id}"
                    )
        return TranscriptPlan(stored_values, [], [])

    parent_id = config["configurable"].get("checkpoint_id")
    parent_refs = (
        (
            yield from _checkpoint_refs(
                serde, thread_id, checkpoint_ns, parent_id, writes
            )
        )
        if parent_id
        else None
    ) or {}
    parent_heads = {r.transcript_id: r.head for r in parent_refs.values()}

    staged: set[str] = set()
    transcripts: list[tuple[str, str, str, str | None, int | None]] = []
    entries: list[EntryRow] = []
    for k, w in writes.items():
        tid = w.transcript_id
        if tid in staged:
            raise ValueError(f"transcript {tid}: written twice in one put")
        staged.add(tid)
        if w.entries and k not in new_versions:
            raise ValueError(f"transcript {tid}: entries on unversioned channel {k}")
        if (w.parent_transcript_id is None) != (w.fork_seq is None):
            raise ValueError(
                f"transcript {tid}: parent_transcript_id and fork_seq go together"
            )
        given = (
            None
            if w.parent_transcript_id is None
            else (w.parent_transcript_id, w.fork_seq)
        )
        exists, fork = yield from _fork(thread_id, checkpoint_ns, tid)
        if exists:
            if given is not None and given != fork:
                raise ValueError(f"transcript {tid}: fork point differs from its own")
            if k not in new_versions:
                last = yield from _last_seq(thread_id, checkpoint_ns, tid, fork)
                if not (w.base == w.head and 0 <= w.head <= last):
                    raise ValueError(
                        f"transcript {tid}: a carried pointer must name stored "
                        f"entries, got head {w.head}"
                    )
                continue
            if tid not in parent_heads:
                raise ValueError(
                    f"transcript {tid}: the parent checkpoint does not point at it"
                )
            if w.base != parent_heads[tid]:
                raise ValueError(
                    f"transcript {tid}: base {w.base} is not the parent "
                    f"checkpoint's head {parent_heads[tid]}"
                )
        else:
            if k not in new_versions:
                raise ValueError(
                    f"transcript {tid}: a carried pointer must name a stored transcript"
                )
            if given is not None:
                parent_exists, parent_fork = yield from _fork(
                    thread_id, checkpoint_ns, given[0]
                )
                parent_last = (
                    (
                        yield from _last_seq(
                            thread_id, checkpoint_ns, given[0], parent_fork
                        )
                    )
                    if parent_exists
                    else -1
                )
                if not (parent_exists and 0 <= given[1] <= parent_last):
                    raise ValueError(
                        f"transcript {tid}: no stored parent entry at fork_seq {given[1]}"
                    )
                if parent_heads.get(given[0], -1) < given[1]:
                    raise ValueError(
                        f"transcript {tid}: the parent checkpoint does not point at "
                        f"{given[0]} through fork_seq {given[1]}"
                    )
            fork = given
            if w.base != (given[1] if given else 0):
                raise ValueError(
                    f"transcript {tid}: base of a new transcript must be its "
                    f"fork_seq or 0, got {w.base}"
                )
            transcripts.append(
                (
                    thread_id,
                    checkpoint_ns,
                    tid,
                    fork[0] if fork else None,
                    fork[1] if fork else None,
                )
            )
        base = w.base
        seqs = [e.seq for e in w.entries]
        if w.head < base or seqs != list(range(base + 1, w.head + 1)):
            raise ValueError(
                f"transcript {tid}: entries must be seqs {base + 1}..{w.head}, got {seqs}"
            )
        if seqs:
            stored = yield from _stored_entries(
                thread_id, checkpoint_ns, tid, base + 1, w.head
            )
            if stored:
                raise TranscriptConflictError(
                    f"transcript {tid} already holds an entry in {base + 1}..{w.head}"
                )
        entries.extend(
            (
                thread_id,
                checkpoint_ns,
                tid,
                e.seq,
                e.message_id,
                *serde.dumps_typed(e.value),
            )
            for e in w.entries
        )
    return TranscriptPlan(stored_values, transcripts, entries)


def plan_get(
    serde: SerializerProtocol, config: RunnableConfig, ref: _TranscriptRef
) -> Generator[Read, Rows, _Transcript]:
    """Read entries `1..ref.head`, following forks to their parents' prefixes.

    Mirrors `InMemorySaver.get_transcript`.
    """
    thread_id = str(config["configurable"]["thread_id"])
    checkpoint_ns = config["configurable"].get("checkpoint_ns", "")
    later = yield (
        "SELECT 1 FROM transcript_entries WHERE thread_id = ? AND checkpoint_ns = ? "
        "AND transcript_id = ? AND seq > ? LIMIT 1",
        (thread_id, checkpoint_ns, ref.transcript_id, ref.head),
    )
    entries: list[_TranscriptEntry] = []
    transcript_id: str | None = ref.transcript_id
    head = ref.head
    while transcript_id is not None:
        _, fork = yield from _fork(thread_id, checkpoint_ns, transcript_id)
        floor = fork[1] if fork else 0
        if head > floor:
            rows = yield (
                "SELECT seq, message_id, type, value FROM transcript_entries "
                "WHERE thread_id = ? AND checkpoint_ns = ? AND transcript_id = ? "
                "AND seq > ? AND seq <= ?",
                (thread_id, checkpoint_ns, transcript_id, floor, head),
            )
            entries += [
                _TranscriptEntry(seq, mid, serde.loads_typed((type_, value)))
                for seq, mid, type_, value in rows
            ]
        transcript_id, head = (fork[0], min(head, fork[1])) if fork else (None, 0)
    if len(entries) != ref.head:
        raise ValueError(
            f"transcript {ref.transcript_id}: {len(entries)} entries through head {ref.head}"
        )
    return _Transcript(
        ref.transcript_id, sorted(entries, key=lambda e: e.seq), bool(later)
    )


def run_sync(gen: Generator[Read, Rows, Any], cur: Any) -> Any:
    """Drive a plan with a `sqlite3` cursor."""
    try:
        query = next(gen)
        while True:
            cur.execute(*query)
            query = gen.send(cur.fetchall())
    except StopIteration as done:
        return done.value


async def run_async(gen: Generator[Read, Rows, Any], cur: Any) -> Any:
    """Drive a plan with an `aiosqlite` cursor."""
    try:
        query = next(gen)
        while True:
            await cur.execute(*query)
            query = gen.send(list(await cur.fetchall()))
    except StopIteration as done:
        return done.value
