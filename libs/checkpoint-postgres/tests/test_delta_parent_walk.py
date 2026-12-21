"""Unit tests for ancestor walking in Postgres `get_delta_channel_history`.

Verifies that `PostgresSaver.get_delta_channel_history` and
`AsyncPostgresSaver.aget_delta_channel_history` follow `parent_checkpoint_id`
even when an ancestor's `checkpoint_id` sorts lexicographically above its
child's (e.g. UUIDv4/custom IDs or cross-worker clock skew), while keeping the
paged fast path intact for monotonic chains.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator, Generator, Sequence
from contextlib import asynccontextmanager, contextmanager
from typing import Any

import pytest
from langgraph.checkpoint.base import (
    BaseCheckpointSaver,
    CheckpointTuple,
    DeltaChannelHistory,
    writes_sort_key,
)
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.serde.types import _DeltaSnapshot

from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

CHANNEL = "items"
THREAD_ID = "t1"
NS = ""


class _FakePostgresDB:
    """In-memory subset of Postgres tables and SQL filters for delta history."""

    def __init__(self) -> None:
        self.serde = JsonPlusSerializer()
        self.checkpoints: dict[tuple[str, str, str], dict[str, Any]] = {}
        self.blobs: dict[tuple[str, str, str, str], tuple[str, bytes | None]] = {}
        self.writes: list[dict[str, Any]] = []
        self.queries: list[tuple[str, str, list[Any]]] = []

    def put_checkpoint(
        self,
        *,
        checkpoint_id: str,
        parent_checkpoint_id: str | None,
        channel_values: dict[str, Any] | None = None,
        channel_versions: dict[str, str] | None = None,
        thread_id: str = THREAD_ID,
        checkpoint_ns: str = NS,
    ) -> dict[str, Any]:
        """Insert a checkpoint row following `PostgresSaver.put`'s storage split."""
        inline_values: dict[str, Any] = {}
        versions = dict(channel_versions or {})
        for ch, val in (channel_values or {}).items():
            if isinstance(val, _DeltaSnapshot):
                inline_values[ch] = True
                ver = versions[ch]
                self.blobs[(thread_id, checkpoint_ns, ch, ver)] = (
                    self.serde.dumps_typed(val)
                )
            elif val is None or isinstance(val, (str, int, float, bool)):
                inline_values[ch] = val
            else:
                ver = versions[ch]
                self.blobs[(thread_id, checkpoint_ns, ch, ver)] = (
                    self.serde.dumps_typed(val)
                )

        self.checkpoints[(thread_id, checkpoint_ns, checkpoint_id)] = {
            "thread_id": thread_id,
            "checkpoint_ns": checkpoint_ns,
            "checkpoint_id": checkpoint_id,
            "parent_checkpoint_id": parent_checkpoint_id,
            "channel_values": inline_values,
            "channel_versions": versions,
        }
        return {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": checkpoint_ns,
                "checkpoint_id": checkpoint_id,
            }
        }

    def put_writes(
        self,
        checkpoint_id: str,
        writes: Sequence[tuple[str, Any]],
        task_id: str = "task-1",
        task_path: str = "",
        *,
        thread_id: str = THREAD_ID,
        checkpoint_ns: str = NS,
    ) -> None:
        for idx, (ch, val) in enumerate(writes):
            type_tag, blob = self.serde.dumps_typed(val)
            self.writes.append(
                {
                    "thread_id": thread_id,
                    "checkpoint_ns": checkpoint_ns,
                    "checkpoint_id": checkpoint_id,
                    "task_id": task_id,
                    "task_path": task_path,
                    "idx": idx,
                    "channel": ch,
                    "type": type_tag,
                    "blob": blob,
                }
            )

    def get_tuple(self, config: dict[str, Any]) -> CheckpointTuple | None:
        cfg = config["configurable"]
        tid = cfg["thread_id"]
        ns = cfg.get("checkpoint_ns", "")
        cid = cfg.get("checkpoint_id")
        if not cid:
            matching = [
                row
                for row in self.checkpoints.values()
                if row["thread_id"] == tid and row["checkpoint_ns"] == ns
            ]
            if not matching:
                return None
            row = max(matching, key=lambda r: r["checkpoint_id"])
            cid = row["checkpoint_id"]
        else:
            row = self.checkpoints.get((tid, ns, cid))
            if row is None:
                return None

        values = dict(row["channel_values"])
        for ch, ver in row["channel_versions"].items():
            blob = self.blobs.get((tid, ns, ch, ver))
            if blob is not None and blob[0] != "empty":
                values[ch] = self.serde.loads_typed((blob[0], blob[1] or b""))

        pending = [
            w
            for w in self.writes
            if w["thread_id"] == tid
            and w["checkpoint_ns"] == ns
            and w["checkpoint_id"] == cid
        ]
        pending.sort(
            key=lambda w: writes_sort_key(w["task_path"], w["task_id"], w["idx"])
        )
        loaded_writes = [
            (w["task_id"], w["channel"], self.serde.loads_typed((w["type"], w["blob"])))
            for w in pending
        ]
        parent_cfg = (
            {
                "configurable": {
                    "thread_id": tid,
                    "checkpoint_ns": ns,
                    "checkpoint_id": row["parent_checkpoint_id"],
                }
            }
            if row["parent_checkpoint_id"]
            else None
        )
        return CheckpointTuple(
            config={
                "configurable": {
                    "thread_id": tid,
                    "checkpoint_ns": ns,
                    "checkpoint_id": cid,
                }
            },
            checkpoint={
                "v": 4,
                "id": cid,
                "ts": "",
                "channel_values": values,
                "channel_versions": dict(row["channel_versions"]),
                "versions_seen": {},
                "updated_channels": None,
            },
            metadata={"source": "loop", "step": 0, "parents": {}},
            parent_config=parent_cfg,
            pending_writes=loaded_writes,
        )

    def execute_sql(self, sql: str, params: Sequence[Any]) -> list[dict[str, Any]]:
        param_list = list(params)
        if "FROM checkpoints WHERE thread_id = %s AND checkpoint_ns = %s" in sql:
            return self._exec_stage1(sql, param_list)
        if "FROM checkpoint_writes" in sql or "FROM checkpoint_blobs" in sql:
            return self._exec_stage2(sql, param_list)
        raise AssertionError(f"Unexpected SQL: {sql}")

    def _exec_stage1(self, sql: str, params: list[Any]) -> list[dict[str, Any]]:
        num_channels = sql.count(" AS ver_")
        assert num_channels > 0, f"Malformed stage-1 SQL: {sql}"

        channels: list[str] = []
        for i in range(num_channels):
            ch_params = params[i * 4 : (i + 1) * 4]
            assert len(set(ch_params)) == 1, f"Mismatched channel params: {ch_params}"
            channels.append(ch_params[0])

        tail = params[num_channels * 4 :]
        tid, ns = tail[0], tail[1]
        base_rows = [
            r
            for r in self.checkpoints.values()
            if r["thread_id"] == tid and r["checkpoint_ns"] == ns
        ]

        if "AND checkpoint_id = ANY(%s)" in sql:
            assert len(tail) == 3, f"Expected 3 tail params for by-ids SQL, got {tail}"
            ids = set(tail[2])
            self.queries.append(("stage1_by_ids", sql, params))
            matched = [r for r in base_rows if r["checkpoint_id"] in ids]
        elif "ORDER BY checkpoint_id DESC LIMIT %s" in sql:
            assert len(tail) == 4, f"Expected 4 tail params for paged SQL, got {tail}"
            cursor_cid, limit = tail[2], tail[3]
            self.queries.append(("stage1_paged", sql, params))
            if "AND checkpoint_id <= %s" in sql:
                matched = [r for r in base_rows if r["checkpoint_id"] <= cursor_cid]
            elif "AND checkpoint_id < %s" in sql:
                matched = [r for r in base_rows if r["checkpoint_id"] < cursor_cid]
            else:
                raise AssertionError(f"Missing cursor predicate in paged SQL: {sql}")
            matched.sort(key=lambda r: r["checkpoint_id"], reverse=True)
            matched = matched[:limit]
        else:
            raise AssertionError(f"Unsupported stage-1 SQL shape: {sql}")

        out: list[dict[str, Any]] = []
        for r in matched:
            row: dict[str, Any] = {
                "checkpoint_id": r["checkpoint_id"],
                "parent_checkpoint_id": r["parent_checkpoint_id"],
            }
            for i, ch in enumerate(channels):
                ver = r["channel_versions"].get(ch)
                blob = self.blobs.get((tid, ns, ch, ver)) if ver is not None else None
                row[f"ver_{i}"] = ver
                row[f"hb_{i}"] = blob is not None and blob[0] != "empty"
                row[f"inline_{i}"] = r["channel_values"].get(ch)
            out.append(row)
        return out

    def _exec_stage2(self, sql: str, params: list[Any]) -> list[dict[str, Any]]:
        self.queries.append(("stage2", sql, params))
        branches = sql.split(" UNION ALL ")
        assert len(params) == len(branches) * 4, (
            f"Expected {len(branches) * 4} stage-2 params, got {len(params)}"
        )
        out: list[dict[str, Any]] = []
        for idx, branch in enumerate(branches):
            tid, ns, ch, fourth = params[idx * 4 : (idx + 1) * 4]
            if "FROM checkpoint_writes" in branch:
                cids = set(fourth)
                for w in self.writes:
                    if (
                        w["thread_id"] == tid
                        and w["checkpoint_ns"] == ns
                        and w["channel"] == ch
                        and w["checkpoint_id"] in cids
                    ):
                        out.append(
                            {
                                "_kind": "w",
                                "checkpoint_id": w["checkpoint_id"],
                                "channel": w["channel"],
                                "type": w["type"],
                                "blob": w["blob"],
                                "task_id": w["task_id"],
                                "task_path": w["task_path"],
                                "idx": w["idx"],
                                "version": None,
                            }
                        )
            elif "FROM checkpoint_blobs" in branch:
                ver = fourth
                blob = self.blobs.get((tid, ns, ch, ver))
                if blob is not None:
                    out.append(
                        {
                            "_kind": "b",
                            "checkpoint_id": None,
                            "channel": ch,
                            "type": blob[0],
                            "blob": blob[1],
                            "task_id": None,
                            "task_path": None,
                            "idx": None,
                            "version": ver,
                        }
                    )
            else:
                raise AssertionError(f"Unsupported stage-2 branch: {branch}")
        return out


class _FakeSyncCursor:
    def __init__(self, db: _FakePostgresDB) -> None:
        self._db = db
        self._rows: list[dict[str, Any]] = []

    def execute(self, sql: str, params: Sequence[Any]) -> None:
        self._rows = self._db.execute_sql(sql, params)

    def fetchall(self) -> list[dict[str, Any]]:
        return list(self._rows)


class _FakeAsyncCursor:
    def __init__(self, db: _FakePostgresDB) -> None:
        self._db = db
        self._rows: list[dict[str, Any]] = []

    async def execute(self, sql: str, params: Sequence[Any]) -> None:
        self._rows = self._db.execute_sql(sql, params)

    async def fetchall(self) -> list[dict[str, Any]]:
        return list(self._rows)


def _make_sync_saver(db: _FakePostgresDB) -> PostgresSaver:
    saver = PostgresSaver.__new__(PostgresSaver)
    saver.serde = db.serde

    @contextmanager
    def _cursor(*, pipeline: bool = False) -> Generator[_FakeSyncCursor, None, None]:
        del pipeline
        yield _FakeSyncCursor(db)

    saver._cursor = _cursor  # type: ignore[method-assign]
    saver.get_tuple = db.get_tuple  # type: ignore[method-assign]
    return saver


def _make_async_saver(db: _FakePostgresDB) -> AsyncPostgresSaver:
    saver = AsyncPostgresSaver.__new__(AsyncPostgresSaver)
    saver.serde = db.serde

    @asynccontextmanager
    async def _cursor(
        *, pipeline: bool = False
    ) -> AsyncGenerator[_FakeAsyncCursor, None]:
        del pipeline
        yield _FakeAsyncCursor(db)

    async def _aget_tuple(config: dict[str, Any]) -> CheckpointTuple | None:
        return db.get_tuple(config)

    saver._cursor = _cursor  # type: ignore[method-assign]
    saver.aget_tuple = _aget_tuple  # type: ignore[method-assign]
    return saver


PARENT_ID_ORDERS = [
    pytest.param("cp_z_parent", "cp_a_child", id="parent_id_sorts_above_child"),
    pytest.param("cp_a_parent", "cp_z_child", id="parent_id_sorts_below_child"),
]

SEED_VALUES = [
    pytest.param("inline-seed", id="inline_primitive_seed"),
    pytest.param(["blob-seed"], id="blob_plain_value_seed"),
    pytest.param(_DeltaSnapshot(["snap-seed"]), id="blob_delta_snapshot_seed"),
]


@pytest.mark.parametrize(("root_id", "child_id"), PARENT_ID_ORDERS)
@pytest.mark.parametrize("seed_value", SEED_VALUES)
def test_sync_walk_reaches_parent_whatever_the_id_order(
    root_id: str, child_id: str, seed_value: Any
) -> None:
    db = _FakePostgresDB()
    db.put_checkpoint(
        checkpoint_id=root_id,
        parent_checkpoint_id=None,
        channel_values={CHANNEL: seed_value},
        channel_versions={CHANNEL: "v1"},
    )
    db.put_writes(root_id, [(CHANNEL, "write-root")], task_id="t1")
    child = db.put_checkpoint(
        checkpoint_id=child_id,
        parent_checkpoint_id=root_id,
        channel_versions={CHANNEL: "v2"},
    )
    saver = _make_sync_saver(db)

    got = saver.get_delta_channel_history(config=child, channels=[CHANNEL])
    reference = BaseCheckpointSaver.get_delta_channel_history(
        saver, config=child, channels=[CHANNEL]
    )

    assert got[CHANNEL]["writes"] == [("t1", CHANNEL, "write-root")]
    if isinstance(seed_value, _DeltaSnapshot):
        assert isinstance(got[CHANNEL].get("seed"), _DeltaSnapshot)
        assert got[CHANNEL]["seed"].value == seed_value.value
        assert isinstance(reference[CHANNEL].get("seed"), _DeltaSnapshot)
        assert got[CHANNEL]["seed"].value == reference[CHANNEL]["seed"].value
    else:
        assert got[CHANNEL].get("seed") == seed_value
        assert got[CHANNEL] == reference[CHANNEL]

    by_ids_queries = [q for q in db.queries if q[0] == "stage1_by_ids"]
    if root_id < child_id:
        assert by_ids_queries == [], "monotonic chain should not issue by-ids fallback"
    else:
        assert len(by_ids_queries) == 1


@pytest.mark.parametrize(("root_id", "child_id"), PARENT_ID_ORDERS)
@pytest.mark.parametrize("seed_value", SEED_VALUES)
async def test_async_walk_reaches_parent_whatever_the_id_order(
    root_id: str, child_id: str, seed_value: Any
) -> None:
    db = _FakePostgresDB()
    db.put_checkpoint(
        checkpoint_id=root_id,
        parent_checkpoint_id=None,
        channel_values={CHANNEL: seed_value},
        channel_versions={CHANNEL: "v1"},
    )
    db.put_writes(root_id, [(CHANNEL, "write-root")], task_id="t1")
    child = db.put_checkpoint(
        checkpoint_id=child_id,
        parent_checkpoint_id=root_id,
        channel_versions={CHANNEL: "v2"},
    )
    saver = _make_async_saver(db)

    got = await saver.aget_delta_channel_history(config=child, channels=[CHANNEL])
    reference = await BaseCheckpointSaver.aget_delta_channel_history(
        saver, config=child, channels=[CHANNEL]
    )

    assert got[CHANNEL]["writes"] == [("t1", CHANNEL, "write-root")]
    if isinstance(seed_value, _DeltaSnapshot):
        assert isinstance(got[CHANNEL].get("seed"), _DeltaSnapshot)
        assert got[CHANNEL]["seed"].value == seed_value.value
        assert isinstance(reference[CHANNEL].get("seed"), _DeltaSnapshot)
        assert got[CHANNEL]["seed"].value == reference[CHANNEL]["seed"].value
    else:
        assert got[CHANNEL].get("seed") == seed_value
        assert got[CHANNEL] == reference[CHANNEL]

    by_ids_queries = [q for q in db.queries if q[0] == "stage1_by_ids"]
    if root_id < child_id:
        assert by_ids_queries == [], "monotonic chain should not issue by-ids fallback"
    else:
        assert len(by_ids_queries) == 1


def test_sync_walk_reaches_root_of_long_chain_with_descending_ids() -> None:
    steps = 15
    db = _FakePostgresDB()
    parent_id: str | None = None
    for idx in range(steps):
        cid = f"id-{steps - idx:03d}"
        values = {CHANNEL: "seed"} if idx == 0 else {}
        db.put_checkpoint(
            checkpoint_id=cid,
            parent_checkpoint_id=parent_id,
            channel_values=values,
            channel_versions={CHANNEL: f"v{idx}"},
        )
        db.put_writes(cid, [(CHANNEL, f"w{idx}")], task_id="t1")
        parent_id = cid

    assert parent_id is not None
    head = {
        "configurable": {
            "thread_id": THREAD_ID,
            "checkpoint_ns": NS,
            "checkpoint_id": parent_id,
        }
    }
    saver = _make_sync_saver(db)
    got = saver.get_delta_channel_history(config=head, channels=[CHANNEL])

    expected: DeltaChannelHistory = {
        "writes": [("t1", CHANNEL, f"w{i}") for i in range(steps - 1)],
        "seed": "seed",
    }
    assert got[CHANNEL] == expected


async def test_async_walk_reaches_root_of_long_chain_with_descending_ids() -> None:
    steps = 15
    db = _FakePostgresDB()
    parent_id: str | None = None
    for idx in range(steps):
        cid = f"id-{steps - idx:03d}"
        values = {CHANNEL: "seed"} if idx == 0 else {}
        db.put_checkpoint(
            checkpoint_id=cid,
            parent_checkpoint_id=parent_id,
            channel_values=values,
            channel_versions={CHANNEL: f"v{idx}"},
        )
        db.put_writes(cid, [(CHANNEL, f"w{idx}")], task_id="t1")
        parent_id = cid

    assert parent_id is not None
    head = {
        "configurable": {
            "thread_id": THREAD_ID,
            "checkpoint_ns": NS,
            "checkpoint_id": parent_id,
        }
    }
    saver = _make_async_saver(db)
    got = await saver.aget_delta_channel_history(config=head, channels=[CHANNEL])

    expected: DeltaChannelHistory = {
        "writes": [("t1", CHANNEL, f"w{i}") for i in range(steps - 1)],
        "seed": "seed",
    }
    assert got[CHANNEL] == expected


@pytest.mark.parametrize("page_size", [1, 2, 1024])
def test_sync_mixed_order_chain_across_pages(
    page_size: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Clock-skewed parent above target followed by older ancestors across pages.

    Chain (oldest -> newest):
        cp_01 (seed) -> cp_02 -> cp_03 -> cp_04 -> cp_99 (skewed) -> cp_05 (target)
    """
    monkeypatch.setattr("langgraph.checkpoint.postgres._DELTA_PAGE_SIZE", page_size)
    db = _FakePostgresDB()
    order = ["cp_01", "cp_02", "cp_03", "cp_04", "cp_99", "cp_05"]
    parent_id: str | None = None
    for idx, cid in enumerate(order):
        db.put_checkpoint(
            checkpoint_id=cid,
            parent_checkpoint_id=parent_id,
            channel_values={CHANNEL: ["seed"]} if idx == 0 else {},
            channel_versions={CHANNEL: f"v{idx}"},
        )
        db.put_writes(cid, [(CHANNEL, f"w-{cid}")], task_id="t1")
        parent_id = cid

    head = {
        "configurable": {
            "thread_id": THREAD_ID,
            "checkpoint_ns": NS,
            "checkpoint_id": "cp_05",
        }
    }
    saver = _make_sync_saver(db)
    got = saver.get_delta_channel_history(config=head, channels=[CHANNEL])

    assert got[CHANNEL]["seed"] == ["seed"]
    assert [w[2] for w in got[CHANNEL]["writes"]] == [
        "w-cp_01",
        "w-cp_02",
        "w-cp_03",
        "w-cp_04",
        "w-cp_99",
    ]


@pytest.mark.parametrize("page_size", [1, 2, 1024])
async def test_async_mixed_order_chain_across_pages(
    page_size: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("langgraph.checkpoint.postgres.aio._DELTA_PAGE_SIZE", page_size)
    db = _FakePostgresDB()
    order = ["cp_01", "cp_02", "cp_03", "cp_04", "cp_99", "cp_05"]
    parent_id: str | None = None
    for idx, cid in enumerate(order):
        db.put_checkpoint(
            checkpoint_id=cid,
            parent_checkpoint_id=parent_id,
            channel_values={CHANNEL: ["seed"]} if idx == 0 else {},
            channel_versions={CHANNEL: f"v{idx}"},
        )
        db.put_writes(cid, [(CHANNEL, f"w-{cid}")], task_id="t1")
        parent_id = cid

    head = {
        "configurable": {
            "thread_id": THREAD_ID,
            "checkpoint_ns": NS,
            "checkpoint_id": "cp_05",
        }
    }
    saver = _make_async_saver(db)
    got = await saver.aget_delta_channel_history(config=head, channels=[CHANNEL])

    assert got[CHANNEL]["seed"] == ["seed"]
    assert [w[2] for w in got[CHANNEL]["writes"]] == [
        "w-cp_01",
        "w-cp_02",
        "w-cp_03",
        "w-cp_04",
        "w-cp_99",
    ]


async def test_multi_channel_independent_seeds_with_out_of_order_ancestors() -> None:
    """Two channels seeded at different depths along a non-monotonic chain."""
    db = _FakePostgresDB()
    # cp_z1 (seed for a) -> cp_m2 (seed for b) -> cp_z3 -> cp_a4 (target)
    db.put_checkpoint(
        checkpoint_id="cp_z1",
        parent_checkpoint_id=None,
        channel_values={"a": ["seed-a"]},
        channel_versions={"a": "va1", "b": "vb1"},
    )
    db.put_writes("cp_z1", [("a", "a1"), ("b", "b1")], task_id="t1")

    db.put_checkpoint(
        checkpoint_id="cp_m2",
        parent_checkpoint_id="cp_z1",
        channel_values={"b": "seed-b"},
        channel_versions={"a": "va2", "b": "vb2"},
    )
    db.put_writes("cp_m2", [("a", "a2"), ("b", "b2")], task_id="t1")

    db.put_checkpoint(
        checkpoint_id="cp_z3",
        parent_checkpoint_id="cp_m2",
        channel_versions={"a": "va3", "b": "vb3"},
    )
    db.put_writes("cp_z3", [("a", "a3"), ("b", "b3")], task_id="t1")

    head = db.put_checkpoint(
        checkpoint_id="cp_a4",
        parent_checkpoint_id="cp_z3",
        channel_versions={"a": "va4", "b": "vb4"},
    )
    db.put_writes("cp_a4", [("a", "a4"), ("b", "b4")], task_id="t1")

    sync_res = _make_sync_saver(db).get_delta_channel_history(
        config=head, channels=["a", "b"]
    )
    async_res = await _make_async_saver(db).aget_delta_channel_history(
        config=head, channels=["a", "b"]
    )

    for res in (sync_res, async_res):
        assert res["a"]["seed"] == ["seed-a"]
        assert [w[2] for w in res["a"]["writes"]] == ["a1", "a2", "a3"]
        assert res["b"]["seed"] == "seed-b"
        assert [w[2] for w in res["b"]["writes"]] == ["b2", "b3"]


async def test_dangling_parent_terminates_without_infinite_loop() -> None:
    """A missing parent row stops the walk cleanly without looping."""
    db = _FakePostgresDB()
    db.put_checkpoint(
        checkpoint_id="cp_z_parent",
        parent_checkpoint_id="cp_missing_ancestor",
        channel_versions={CHANNEL: "v1"},
    )
    db.put_writes("cp_z_parent", [(CHANNEL, "w-parent")], task_id="t1")
    head = db.put_checkpoint(
        checkpoint_id="cp_a_child",
        parent_checkpoint_id="cp_z_parent",
        channel_versions={CHANNEL: "v2"},
    )

    sync_res = _make_sync_saver(db).get_delta_channel_history(
        config=head, channels=[CHANNEL]
    )
    async_res = await _make_async_saver(db).aget_delta_channel_history(
        config=head, channels=[CHANNEL]
    )

    for res in (sync_res, async_res):
        assert "seed" not in res[CHANNEL]
        assert res[CHANNEL]["writes"] == [("t1", CHANNEL, "w-parent")]


async def test_cycle_in_parent_chain_terminates() -> None:
    """A corrupted cyclic parent chain terminates instead of looping forever."""
    db = _FakePostgresDB()
    # 2-node cycle: cp_a -> cp_z -> cp_a
    db.put_checkpoint(
        checkpoint_id="cp_z",
        parent_checkpoint_id="cp_a",
        channel_versions={CHANNEL: "v1"},
    )
    db.put_writes("cp_z", [(CHANNEL, "w-z")], task_id="t1")
    head = db.put_checkpoint(
        checkpoint_id="cp_a",
        parent_checkpoint_id="cp_z",
        channel_versions={CHANNEL: "v2"},
    )
    db.put_writes("cp_a", [(CHANNEL, "w-a")], task_id="t1")

    sync_res = _make_sync_saver(db).get_delta_channel_history(
        config=head, channels=[CHANNEL]
    )
    async_res = await _make_async_saver(db).aget_delta_channel_history(
        config=head, channels=[CHANNEL]
    )

    for res in (sync_res, async_res):
        assert "seed" not in res[CHANNEL]
        # Target's own write is never included; cycle stops before revisiting cp_a.
        assert res[CHANNEL]["writes"] == [("t1", CHANNEL, "w-z")]


def test_skewed_parent_does_not_scan_unrelated_older_pages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When the parent sorts above target and is itself the seed, stop after resolving it
    rather than paging through all older checkpoints below target first.
    """
    monkeypatch.setattr("langgraph.checkpoint.postgres._DELTA_PAGE_SIZE", 2)
    db = _FakePostgresDB()
    # Unrelated older checkpoints below target
    for i in range(1, 10):
        db.put_checkpoint(
            checkpoint_id=f"cp_{i:02d}",
            parent_checkpoint_id=f"cp_{i - 1:02d}" if i > 1 else None,
            channel_versions={CHANNEL: f"v{i}"},
        )
    # Parent sorts above target and holds the seed
    db.put_checkpoint(
        checkpoint_id="cp_99_parent",
        parent_checkpoint_id="cp_09",
        channel_values={CHANNEL: "seed"},
        channel_versions={CHANNEL: "v99"},
    )
    db.put_writes("cp_99_parent", [(CHANNEL, "w-99")], task_id="t1")
    head = db.put_checkpoint(
        checkpoint_id="cp_10_target",
        parent_checkpoint_id="cp_99_parent",
        channel_versions={CHANNEL: "v100"},
    )

    saver = _make_sync_saver(db)
    got = saver.get_delta_channel_history(config=head, channels=[CHANNEL])

    assert got[CHANNEL] == {"writes": [("t1", CHANNEL, "w-99")], "seed": "seed"}
    paged_queries = [q for q in db.queries if q[0] == "stage1_paged"]
    assert len(paged_queries) == 1, (
        f"expected 1 paged query before resolving skewed parent, got {len(paged_queries)}"
    )


async def test_self_cycle_and_ancestor_cycle_terminate() -> None:
    """Self-referential targets and cycles among ancestors terminate safely."""
    db_self = _FakePostgresDB()
    self_head = db_self.put_checkpoint(
        checkpoint_id="cp_self",
        parent_checkpoint_id="cp_self",
        channel_values={CHANNEL: "target-seed"},
        channel_versions={CHANNEL: "v1"},
    )
    db_self.put_writes("cp_self", [(CHANNEL, "w-self")], task_id="t1")

    for res in (
        _make_sync_saver(db_self).get_delta_channel_history(
            config=self_head, channels=[CHANNEL]
        ),
        await _make_async_saver(db_self).aget_delta_channel_history(
            config=self_head, channels=[CHANNEL]
        ),
    ):
        assert res[CHANNEL] == {"writes": []}

    db_loop = _FakePostgresDB()
    db_loop.put_checkpoint(
        checkpoint_id="cp_y",
        parent_checkpoint_id="cp_z",
        channel_versions={CHANNEL: "v1"},
    )
    db_loop.put_writes("cp_y", [(CHANNEL, "w-y")], task_id="t1")
    db_loop.put_checkpoint(
        checkpoint_id="cp_z",
        parent_checkpoint_id="cp_y",
        channel_versions={CHANNEL: "v2"},
    )
    db_loop.put_writes("cp_z", [(CHANNEL, "w-z")], task_id="t1")
    loop_head = db_loop.put_checkpoint(
        checkpoint_id="cp_a",
        parent_checkpoint_id="cp_z",
        channel_versions={CHANNEL: "v3"},
    )

    for res in (
        _make_sync_saver(db_loop).get_delta_channel_history(
            config=loop_head, channels=[CHANNEL]
        ),
        await _make_async_saver(db_loop).aget_delta_channel_history(
            config=loop_head, channels=[CHANNEL]
        ),
    ):
        assert "seed" not in res[CHANNEL]
        assert [w[2] for w in res[CHANNEL]["writes"]] == ["w-y", "w-z"]


async def test_multi_channel_one_seeded_one_dangling_parent() -> None:
    """One channel seeds on an out-of-order parent while another hits a dangling parent."""
    db = _FakePostgresDB()
    db.put_checkpoint(
        checkpoint_id="cp_z_parent",
        parent_checkpoint_id="cp_missing",
        channel_values={"a": "seed-a"},
        channel_versions={"a": "va1", "b": "vb1"},
    )
    db.put_writes("cp_z_parent", [("a", "wa"), ("b", "wb")], task_id="t1")
    head = db.put_checkpoint(
        checkpoint_id="cp_a_child",
        parent_checkpoint_id="cp_z_parent",
        channel_versions={"a": "va2", "b": "vb2"},
    )

    for res in (
        _make_sync_saver(db).get_delta_channel_history(
            config=head, channels=["a", "b"]
        ),
        await _make_async_saver(db).aget_delta_channel_history(
            config=head, channels=["a", "b"]
        ),
    ):
        assert res["a"] == {"writes": [("t1", "a", "wa")], "seed": "seed-a"}
        assert res["b"] == {"writes": [("t1", "b", "wb")]}


async def test_by_ids_fallback_isolates_thread_and_namespace() -> None:
    """Fallback primary-key lookup stays scoped to `(thread_id, checkpoint_ns)`."""
    db = _FakePostgresDB()
    # Same checkpoint_id in a different thread and a different namespace
    db.put_checkpoint(
        checkpoint_id="cp_z_parent",
        parent_checkpoint_id=None,
        channel_values={CHANNEL: "wrong-thread-seed"},
        channel_versions={CHANNEL: "v1"},
        thread_id="other-thread",
        checkpoint_ns=NS,
    )
    db.put_checkpoint(
        checkpoint_id="cp_z_parent",
        parent_checkpoint_id=None,
        channel_values={CHANNEL: "wrong-ns-seed"},
        channel_versions={CHANNEL: "v1"},
        thread_id=THREAD_ID,
        checkpoint_ns="other-ns",
    )
    head = db.put_checkpoint(
        checkpoint_id="cp_a_child",
        parent_checkpoint_id="cp_z_parent",
        channel_versions={CHANNEL: "v2"},
    )

    for res in (
        _make_sync_saver(db).get_delta_channel_history(config=head, channels=[CHANNEL]),
        await _make_async_saver(db).aget_delta_channel_history(
            config=head, channels=[CHANNEL]
        ),
    ):
        assert res[CHANNEL] == {"writes": []}


async def test_monotonic_walk_reads_nothing_newer_and_handles_missing_target() -> None:
    """Monotonic chain never issues by-ids fallback or reads rows newer than target."""
    db = _FakePostgresDB()
    parent_id: str | None = None
    configs: list[dict[str, Any]] = []
    for step in range(6):
        cid = f"cp_{step:02d}"
        cfg = db.put_checkpoint(
            checkpoint_id=cid,
            parent_checkpoint_id=parent_id,
            channel_values={CHANNEL: ["seed"]} if step == 1 else {},
            channel_versions={CHANNEL: f"v{step}"},
        )
        db.put_writes(cid, [(CHANNEL, f"w{step}")], task_id="t1")
        configs.append(cfg)
        parent_id = cid

    saver = _make_sync_saver(db)
    got = saver.get_delta_channel_history(config=configs[3], channels=[CHANNEL])
    assert got[CHANNEL]["seed"] == ["seed"]
    assert [w[2] for w in got[CHANNEL]["writes"]] == ["w1", "w2"]
    assert [q for q in db.queries if q[0] == "stage1_by_ids"] == []

    # Missing target terminates immediately with empty history
    missing_cfg = {
        "configurable": {
            "thread_id": THREAD_ID,
            "checkpoint_ns": NS,
            "checkpoint_id": "cp_99_nonexistent",
        }
    }
    db.queries.clear()
    res_sync = saver.get_delta_channel_history(config=missing_cfg, channels=[CHANNEL])
    res_async = await _make_async_saver(db).aget_delta_channel_history(
        config=missing_cfg, channels=[CHANNEL]
    )
    assert res_sync[CHANNEL] == {"writes": []}
    assert res_async[CHANNEL] == {"writes": []}
    assert [q for q in db.queries if q[0] == "stage1_by_ids"] == []
