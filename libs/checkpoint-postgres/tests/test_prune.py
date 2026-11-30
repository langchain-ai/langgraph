import asyncio
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any
from uuid import uuid4

import pytest
from langgraph.checkpoint.base import empty_checkpoint
from langgraph.checkpoint.base.id import uuid6
from langgraph.checkpoint.conformance import validate
from langgraph.checkpoint.conformance.initializer import checkpointer_test
from langgraph.checkpoint.serde.types import TASKS, _DeltaSnapshot
from psycopg import AsyncConnection

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.checkpoint.postgres.base import (
    PRUNE_DELTA_ANCESTORS_SQL,
    PRUNE_DELTA_CHANNELS_SQL,
    PRUNE_HEADS_SQL,
    PRUNE_REFERENCED_BLOBS_SQL,
)
from tests.conftest import DEFAULT_POSTGRES_URI, DEFAULT_URI
from tests.test_async import _saver as _async_saver
from tests.test_sync import _saver as _sync_saver

SAVERS = ["base", "pool", "pipe", "aio_base", "aio_pool", "aio_pipe"]


@asynccontextmanager
async def _saver(name: str):
    if name.startswith("aio_"):
        async with _async_saver(name.removeprefix("aio_")) as saver:
            yield saver
    else:
        with _sync_saver(name) as saver:
            yield saver


async def _call(saver: Any, method: str, *args: Any, **kwargs: Any) -> Any:
    if isinstance(saver, AsyncPostgresSaver):
        return await getattr(saver, f"a{method}")(*args, **kwargs)
    return getattr(saver, method)(*args, **kwargs)


async def _rows(saver: Any, thread_id: str) -> dict[str, list[tuple]]:
    queries = {
        "checkpoints": "SELECT checkpoint_ns, checkpoint_id FROM checkpoints"
        " WHERE thread_id = %s ORDER BY 1, 2",
        "writes": "SELECT checkpoint_ns, checkpoint_id, task_id, idx"
        " FROM checkpoint_writes WHERE thread_id = %s ORDER BY 1, 2, 3, 4",
        "blobs": "SELECT checkpoint_ns, channel, version FROM checkpoint_blobs"
        " WHERE thread_id = %s ORDER BY 1, 2, 3",
    }
    rows = {}
    for table, sql in queries.items():
        if isinstance(saver, AsyncPostgresSaver):
            async with saver._cursor() as cur:
                await cur.execute(sql, (thread_id,))
                rows[table] = [tuple(r.values()) for r in await cur.fetchall()]
        else:
            with saver._cursor() as cur:
                cur.execute(sql, (thread_id,))
                rows[table] = [tuple(r.values()) for r in cur.fetchall()]
    return rows


async def _put(
    saver: Any,
    thread_id: str,
    parent: dict | None,
    step: int,
    values: dict[str, Any],
    versions: dict[str, str],
    *,
    ns: str = "",
    metadata: dict[str, Any] | None = None,
    v: int = 4,
    checkpoint_id: str | None = None,
) -> dict:
    config = {"configurable": {"thread_id": thread_id, "checkpoint_ns": ns}}
    if parent is not None:
        config["configurable"]["checkpoint_id"] = parent["configurable"][
            "checkpoint_id"
        ]
    checkpoint = empty_checkpoint()
    checkpoint.update(
        v=v,
        id=checkpoint_id or str(uuid6(clock_seq=step)),
        channel_values=values,
        channel_versions=versions,
    )
    new_versions = {k: versions[k] for k in values}
    return await _call(
        saver,
        "put",
        config,
        checkpoint,
        {"source": "loop", "step": step, "parents": {}, **(metadata or {})},
        new_versions,
    )


async def _three_checkpoints(
    saver: Any,
    thread_id: str,
    ns: str = "",
    metadata: dict[str, Any] | None = None,
) -> dict:
    parent = None
    steps = [
        ({"a": [1], "s": ["shared"]}, {"a": "1", "s": "1"}),
        ({"a": [1, 2]}, {"a": "2", "s": "1"}),
        ({"a": [1, 2, 3]}, {"a": "3", "s": "1"}),
    ]
    for step, (values, versions) in enumerate(steps):
        parent = await _put(
            saver, thread_id, parent, step, values, versions, ns=ns, metadata=metadata
        )
        await _call(saver, "put_writes", parent, [("a", step)], str(uuid4()))
    return parent


@asynccontextmanager
async def _second_saver(saver: AsyncPostgresSaver):
    assert isinstance(saver.conn, AsyncConnection)
    uri = DEFAULT_POSTGRES_URI + saver.conn.info.dbname
    async with AsyncPostgresSaver.from_conn_string(uri) as other:
        yield other


def _run_once_after(
    saver: AsyncPostgresSaver,
    sql: str,
    action: Callable[[], Awaitable[Any]],
    *,
    nth: int = 1,
) -> None:
    seen = 0
    cursor = saver._cursor

    class Hooked:
        def __init__(self, cur: Any) -> None:
            self.cur = cur

        def __getattr__(self, name: str) -> Any:
            return getattr(self.cur, name)

        async def execute(self, query: Any, params: Any = None, **kwargs: Any) -> None:
            nonlocal seen
            await self.cur.execute(query, params, **kwargs)
            if query is sql:
                seen += 1
                if seen == nth:
                    await action()

    @asynccontextmanager
    async def hooked(**kwargs: Any):
        async with cursor(**kwargs) as cur:
            yield Hooked(cur)

    saver._cursor = hooked


async def _delta_thread(saver: Any, thread_id: str, evidence: str) -> None:
    if evidence == "counters":
        first = await _put(saver, thread_id, None, 0, {"m": [1]}, {"m": "1"})
        await _put(
            saver,
            thread_id,
            first,
            1,
            {},
            {"m": "2"},
            metadata={"counters_since_delta_snapshot": {"m": [1, 1]}},
        )
    elif evidence == "snapshot":
        first = await _put(
            saver, thread_id, None, 0, {"m": _DeltaSnapshot([1])}, {"m": "1"}
        )
        await _put(saver, thread_id, first, 1, {}, {"m": "2"})
    else:
        marker = {"delta_writes_versioned": True}
        first = await _put(
            saver, thread_id, None, 0, {"m": [1]}, {"m": "1"}, metadata=marker
        )
        await _put(
            saver, thread_id, first, 1, {"m": [1, 2]}, {"m": "2"}, metadata=marker
        )


@pytest.mark.parametrize("name", SAVERS)
async def test_keep_latest_keeps_each_namespace_head_with_its_writes_and_blobs(
    name: str,
) -> None:
    async with _saver(name) as saver:
        thread_id, other_id = str(uuid4()), str(uuid4())
        heads = {
            ns: await _three_checkpoints(saver, thread_id, ns) for ns in ("", "sub:1")
        }
        await _three_checkpoints(saver, other_id)
        before = {ns: await _call(saver, "get_tuple", h) for ns, h in heads.items()}
        other_before = await _rows(saver, other_id)

        await _call(saver, "prune", [thread_id])

        rows = await _rows(saver, thread_id)
        assert rows["checkpoints"] == [
            (ns, heads[ns]["configurable"]["checkpoint_id"]) for ns in ("", "sub:1")
        ]
        assert [(ns, cid) for ns, cid, *_ in rows["writes"]] == rows["checkpoints"]
        assert rows["blobs"] == [
            (ns, ch, ver)
            for ns in ("", "sub:1")
            for ch, ver in (("a", "3"), ("s", "1"))
        ]
        for ns, head in heads.items():
            assert await _call(saver, "get_tuple", head) == before[ns]._replace(
                parent_config=None
            )
        assert await _rows(saver, other_id) == other_before


@pytest.mark.parametrize("evidence", ["counters", "snapshot", "versioned"])
@pytest.mark.parametrize("name", SAVERS)
async def test_keep_latest_prunes_a_batch_with_a_delta_channel_thread(
    name: str, evidence: str
) -> None:
    async with _saver(name) as saver:
        ordinary_id, delta_id = str(uuid4()), str(uuid4())
        await _three_checkpoints(saver, ordinary_id)
        await _delta_thread(saver, delta_id, evidence)
        head = await _call(
            saver, "get_tuple", {"configurable": {"thread_id": delta_id}}
        )
        history = await _call(
            saver, "get_delta_channel_history", config=head.config, channels=["m"]
        )

        await _call(saver, "prune", [ordinary_id, delta_id])

        assert len((await _rows(saver, ordinary_id))["checkpoints"]) == 1
        assert len((await _rows(saver, delta_id))["checkpoints"]) == (
            1 if evidence == "versioned" else 2
        )
        loaded = await _call(saver, "get_tuple", head.config)
        assert loaded.checkpoint == head.checkpoint
        if evidence != "versioned":
            assert (
                await _call(
                    saver,
                    "get_delta_channel_history",
                    config=head.config,
                    channels=["m"],
                )
                == history
            )


@pytest.mark.parametrize("name", SAVERS)
async def test_keep_latest_prunes_a_thread_storing_a_plain_true(name: str) -> None:
    async with _saver(name) as saver:
        thread_id = str(uuid4())
        first = await _put(
            saver, thread_id, None, 0, {"flag": True, "a": [1]}, {"flag": "1", "a": "1"}
        )
        head = await _put(
            saver, thread_id, first, 1, {"flag": True}, {"flag": "2", "a": "1"}
        )

        await _call(saver, "prune", [thread_id])

        assert (await _rows(saver, thread_id))["checkpoints"] == [
            ("", head["configurable"]["checkpoint_id"])
        ]


@pytest.mark.parametrize("name", SAVERS)
@pytest.mark.parametrize("seed", ["snapshot", "blob", "inline"])
async def test_keep_latest_preserves_each_channels_seed_and_only_on_path_writes(
    name: str, seed: str
) -> None:
    async with _saver(name) as saver:
        thread_id = str(uuid4())
        obsolete = await _put(
            saver,
            thread_id,
            None,
            0,
            {"m": ["old"], "slow": ["old"]},
            {"m": "0", "slow": "0"},
        )
        value = {"snapshot": _DeltaSnapshot([1]), "blob": [1], "inline": 1}[seed]
        start = await _put(
            saver,
            thread_id,
            obsolete,
            1,
            {"m": value, "slow": value},
            {"m": "1", "slow": "1"},
        )
        middle = await _put(saver, thread_id, start, 2, {}, {"m": "2", "slow": "2"})
        await _call(saver, "put_writes", middle, [("m", 2), ("slow", 20)], "on-path")
        fork = await _put(
            saver,
            thread_id,
            start,
            3,
            {"m": [999], "slow": [999]},
            {"m": "fork", "slow": "fork"},
        )
        await _call(saver, "put_writes", fork, [("m", 999)], "off-path")
        fast_seed = await _put(
            saver,
            thread_id,
            middle,
            4,
            {"m": _DeltaSnapshot([1, 2])},
            {"m": "3", "slow": "3"},
        )
        await _call(
            saver, "put_writes", fast_seed, [("m", 3), ("slow", 30)], "on-path-2"
        )
        head = await _put(
            saver,
            thread_id,
            fast_seed,
            5,
            {},
            {"m": "4", "slow": "4"},
            metadata={"counters_since_delta_snapshot": {"m": [1, 1], "slow": [3, 3]}},
        )
        before = await _call(
            saver, "get_delta_channel_history", config=head, channels=["m", "slow"]
        )

        await _call(saver, "prune", [thread_id])

        assert (
            await _call(
                saver, "get_delta_channel_history", config=head, channels=["m", "slow"]
            )
            == before
        )
        assert (await _rows(saver, thread_id))["checkpoints"] == [
            ("", c["configurable"]["checkpoint_id"])
            for c in (start, middle, fast_seed, head)
        ]
        assert all(
            version not in {"0", "fork"}
            for _, _, version in (await _rows(saver, thread_id))["blobs"]
        )
        await _call(saver, "prune", [thread_id])
        assert (
            await _call(
                saver, "get_delta_channel_history", config=head, channels=["m", "slow"]
            )
            == before
        )


@pytest.mark.parametrize("name", ["base", "aio_base"])
@pytest.mark.parametrize("damage", ["missing", "cycle", "budget"])
async def test_keep_latest_rolls_back_invalid_or_excessive_delta_ancestry(
    name: str, damage: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with _saver(name) as saver:
        thread_id = str(uuid4())
        await _delta_thread(saver, thread_id, "counters")
        head = await _call(
            saver, "get_tuple", {"configurable": {"thread_id": thread_id}}
        )
        if damage == "budget":
            monkeypatch.setattr(
                "langgraph.checkpoint.postgres.base._PRUNE_MAX_ANCESTORS", 1
            )
        else:
            parent = "missing" if damage == "missing" else head.checkpoint["id"]
            sql = "UPDATE checkpoints SET parent_checkpoint_id = %s WHERE thread_id = %s AND checkpoint_id = %s"
            params = (parent, thread_id, head.checkpoint["id"])
            if isinstance(saver, AsyncPostgresSaver):
                async with saver._cursor() as cur:
                    await cur.execute(sql, params)
            else:
                with saver._cursor() as cur:
                    cur.execute(sql, params)
        before = await _rows(saver, thread_id)

        with pytest.raises(ValueError, match="Cannot prune thread"):
            await _call(saver, "prune", [thread_id])

        assert await _rows(saver, thread_id) == before


async def test_keep_latest_batches_delta_ancestry_for_all_namespaces() -> None:
    async with _saver("aio_base") as saver:
        thread_id = str(uuid4())
        for ns in ["", *[f"sub{i}" for i in range(12)]]:
            seed = await _put(
                saver, thread_id, None, 0, {"m": _DeltaSnapshot([1])}, {"m": "1"}, ns=ns
            )
            await _put(
                saver,
                thread_id,
                seed,
                1,
                {},
                {"m": "2"},
                ns=ns,
                metadata={"counters_since_delta_snapshot": {"m": [1, 1]}},
            )

        async def second_walk() -> None:
            pytest.fail("ancestry discovery must be batched across namespaces")

        _run_once_after(saver, PRUNE_DELTA_ANCESTORS_SQL, second_walk, nth=2)
        await saver.aprune([thread_id])
        assert len((await _rows(saver, thread_id))["checkpoints"]) == 26


async def test_keep_latest_keeps_all_channels_when_versioned_coexists_with_named_delta() -> (
    None
):
    async with _saver("aio_base") as saver:
        thread_id = str(uuid4())
        js_seed = await _put(
            saver,
            thread_id,
            None,
            0,
            {"m": _DeltaSnapshot([1]), "js_only": [10]},
            {"m": "1", "js_only": "1"},
            metadata={"delta_writes_versioned": True},
        )
        middle = await _put(
            saver,
            thread_id,
            js_seed,
            1,
            {"m": _DeltaSnapshot([1, 2])},
            {"m": "2", "js_only": "2"},
            metadata={"counters_since_delta_snapshot": {"m": [1, 1]}},
        )
        await saver.aput_writes(middle, [("js_only", 20)], "task-1")
        head = await _put(
            saver,
            thread_id,
            middle,
            2,
            {},
            {"m": "3", "js_only": "3"},
            metadata={"counters_since_delta_snapshot": {"m": [1, 1]}},
        )
        before = await saver.aget_delta_channel_history(
            config=head, channels=["m", "js_only"]
        )

        await saver.aprune([thread_id])

        assert (
            await saver.aget_delta_channel_history(
                config=head, channels=["m", "js_only"]
            )
            == before
        )
        assert (await _rows(saver, thread_id))["checkpoints"] == [
            ("", c["configurable"]["checkpoint_id"]) for c in (js_seed, middle, head)
        ]


async def test_keep_latest_skips_delta_ancestry_walk_for_finished_subgraph_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with _saver("aio_base") as saver:
        thread_id = str(uuid4())
        old_root = await _put(
            saver, thread_id, None, 0, {"m": _DeltaSnapshot([1])}, {"m": "1"}
        )
        old_root_id = old_root["configurable"]["checkpoint_id"]
        for i in range(4):
            ns = f"sub:call-{i}"
            s0 = await _put(
                saver,
                thread_id,
                None,
                0,
                {"sub_m": _DeltaSnapshot([i])},
                {"sub_m": "1"},
                ns=ns,
                metadata={"parents": {"": old_root_id}},
            )
            await _put(
                saver,
                thread_id,
                s0,
                1,
                {},
                {"sub_m": "2"},
                ns=ns,
                metadata={
                    "parents": {"": old_root_id},
                    "counters_since_delta_snapshot": {"sub_m": [1, 1]},
                },
            )
        new_root = await _put(
            saver, thread_id, old_root, 1, {"m": _DeltaSnapshot([2])}, {"m": "2"}
        )
        # Budget is tight enough that walking the doomed subgraph calls would fail.
        monkeypatch.setattr(
            "langgraph.checkpoint.postgres.base._PRUNE_MAX_ANCESTORS", 2
        )

        await saver.aprune([thread_id])

        assert (await _rows(saver, thread_id))["checkpoints"] == [
            ("", new_root["configurable"]["checkpoint_id"])
        ]


async def test_keep_latest_ignores_null_delta_counters_metadata() -> None:
    async with _saver("aio_base") as saver:
        thread_id = str(uuid4())
        first = await _put(
            saver,
            thread_id,
            None,
            0,
            {"a": [1]},
            {"a": "1"},
            metadata={"counters_since_delta_snapshot": None},
        )
        head = await _put(
            saver,
            thread_id,
            first,
            1,
            {"a": [2]},
            {"a": "2"},
            metadata={"counters_since_delta_snapshot": None},
        )

        await saver.aprune([thread_id])

        assert (await _rows(saver, thread_id))["checkpoints"] == [
            ("", head["configurable"]["checkpoint_id"])
        ]


async def test_keep_latest_preserves_never_snapshotted_delta_thread() -> None:
    async with _saver("aio_base") as saver:
        thread_id = str(uuid4())
        c0 = await _put(
            saver,
            thread_id,
            None,
            0,
            {},
            {"m": "1"},
            metadata={"counters_since_delta_snapshot": {"m": [1, 1]}},
        )
        await saver.aput_writes(c0, [("m", 1)], "t-0")
        c1 = await _put(
            saver,
            thread_id,
            c0,
            1,
            {},
            {"m": "2"},
            metadata={"counters_since_delta_snapshot": {"m": [2, 2]}},
        )
        await saver.aput_writes(c1, [("m", 2)], "t-1")
        before = await saver.aget_delta_channel_history(config=c1, channels=["m"])

        await saver.aprune([thread_id])

        assert (await _rows(saver, thread_id))["checkpoints"] == [
            ("", c["configurable"]["checkpoint_id"]) for c in (c0, c1)
        ]
        assert (
            await saver.aget_delta_channel_history(config=c1, channels=["m"]) == before
        )


async def test_keep_latest_batch_keeps_prior_pruned_thread_when_later_delta_thread_fails() -> (
    None
):
    async with _saver("aio_base") as saver:
        ok_id, broken_id = str(uuid4()), str(uuid4())
        await _three_checkpoints(saver, ok_id)
        await _delta_thread(saver, broken_id, "counters")
        head = await saver.aget_tuple({"configurable": {"thread_id": broken_id}})
        assert head is not None
        async with saver._cursor() as cur:
            await cur.execute(
                "UPDATE checkpoints SET parent_checkpoint_id = %s WHERE thread_id = %s AND checkpoint_id = %s",
                ("missing", broken_id, head.checkpoint["id"]),
            )
        broken_before = await _rows(saver, broken_id)

        with pytest.raises(ValueError, match="missing delta ancestor"):
            await saver.aprune([ok_id, broken_id])

        assert len((await _rows(saver, ok_id))["checkpoints"]) == 1
        assert await _rows(saver, broken_id) == broken_before


@pytest.mark.parametrize("name", SAVERS)
async def test_keep_latest_keeps_the_parent_holding_a_pre_v4_heads_sends(
    name: str,
) -> None:
    async with _saver(name) as saver:
        thread_id = str(uuid4())
        first = await _put(saver, thread_id, None, 0, {}, {}, v=1)
        await _call(saver, "put_writes", first, [(TASKS, "send-1")], str(uuid4()))
        second = await _put(saver, thread_id, first, 1, {}, {}, v=1)
        head = await _put(saver, thread_id, second, 2, {}, {}, v=1)
        await _call(saver, "put_writes", second, [(TASKS, "send-2")], str(uuid4()))

        await _call(saver, "prune", [thread_id])

        assert (await _rows(saver, thread_id))["checkpoints"] == [
            ("", second["configurable"]["checkpoint_id"]),
            ("", head["configurable"]["checkpoint_id"]),
        ]
        loaded = await _call(saver, "get_tuple", head)
        assert loaded.checkpoint["channel_values"][TASKS] == ["send-2"]
        assert loaded.parent_config == second
        assert (await _call(saver, "get_tuple", second)).parent_config is None


@pytest.mark.parametrize("name", SAVERS)
async def test_delete_removes_every_row_of_the_threads(name: str) -> None:
    async with _saver(name) as saver:
        ordinary_id, delta_id, other_id = str(uuid4()), str(uuid4()), str(uuid4())
        await _three_checkpoints(saver, ordinary_id)
        await _delta_thread(saver, delta_id, "counters")
        await _three_checkpoints(saver, other_id)
        other_before = await _rows(saver, other_id)

        await _call(saver, "prune", [ordinary_id, delta_id], strategy="delete")

        empty = {"checkpoints": [], "writes": [], "blobs": []}
        assert await _rows(saver, ordinary_id) == empty
        assert await _rows(saver, delta_id) == empty
        assert await _rows(saver, other_id) == other_before


@pytest.mark.parametrize("name", SAVERS)
async def test_unknown_strategy_changes_nothing(name: str) -> None:
    async with _saver(name) as saver:
        thread_id = str(uuid4())
        await _three_checkpoints(saver, thread_id)
        before = await _rows(saver, thread_id)

        with pytest.raises(ValueError, match="keep_all"):
            await _call(saver, "prune", [thread_id], strategy="keep_all")

        assert await _rows(saver, thread_id) == before


async def test_async_saver_prune_runs_from_another_thread_only() -> None:
    async with _saver("aio_base") as saver:
        thread_id = str(uuid4())
        head = await _three_checkpoints(saver, thread_id)

        with pytest.raises(asyncio.InvalidStateError):
            saver.prune([thread_id])
        await asyncio.to_thread(saver.prune, [thread_id])

        assert (await _rows(saver, thread_id))["checkpoints"] == [
            ("", head["configurable"]["checkpoint_id"])
        ]


async def test_prune_conformance() -> None:
    @checkpointer_test(name="AsyncPostgresSaver")
    async def postgres_saver():
        async with AsyncPostgresSaver.from_conn_string(DEFAULT_URI) as saver:
            await saver.setup()
            yield saver

    report = await validate(postgres_saver, capabilities={"prune"})

    prune = report.results["prune"]
    if not prune.passed:
        details = "\n".join(prune.failures)
        pytest.fail(f"Capability prune failed (passed={prune.passed}):\n{details}")


@pytest.mark.parametrize("strategy", ["keep_latest", "delete"])
@pytest.mark.parametrize("name", ["base", "aio_base"])
async def test_prune_rejects_a_single_thread_id_string(
    name: str, strategy: str
) -> None:
    async with _saver(name) as saver:
        for thread_id in ("ab", "a", "b"):
            await _three_checkpoints(saver, thread_id)
        before = [await _rows(saver, t) for t in ("ab", "a", "b")]

        with pytest.raises(TypeError, match="not a str"):
            await _call(saver, "prune", "ab", strategy=strategy)

        assert [await _rows(saver, t) for t in ("ab", "a", "b")] == before


@pytest.mark.parametrize(
    "after", [PRUNE_HEADS_SQL, PRUNE_REFERENCED_BLOBS_SQL], ids=["heads", "blobs"]
)
async def test_keep_latest_keeps_a_checkpoint_saved_while_it_runs(after: str) -> None:
    async with _saver("aio_base") as saver, _second_saver(saver) as other:
        thread_id = str(uuid4())
        head = await _three_checkpoints(saver, thread_id)
        saved: list[dict] = []

        async def save_a_child() -> None:
            saved.append(
                await _put(
                    other, thread_id, head, 3, {"a": [1, 2, 3, 4]}, {"a": "4", "s": "1"}
                )
            )

        _run_once_after(saver, after, save_a_child)
        await saver.aprune([thread_id])

        loaded = await saver.aget_tuple(saved[0])
        assert loaded is not None, "the checkpoint saved during the prune was deleted"
        assert loaded.checkpoint["channel_values"] == {
            "a": [1, 2, 3, 4],
            "s": ["shared"],
        }
        assert loaded.parent_config == head


async def test_keep_latest_keeps_a_thread_that_turns_delta_after_reading_the_heads() -> (
    None
):
    async with _saver("aio_base") as saver, _second_saver(saver) as other:
        thread_id = str(uuid4())
        head = await _three_checkpoints(saver, thread_id)

        async def save_a_delta_checkpoint() -> None:
            await _put(
                other,
                thread_id,
                head,
                3,
                {},
                {"a": "4", "s": "1"},
                metadata={"counters_since_delta_snapshot": {"a": [1, 1]}},
            )

        _run_once_after(saver, PRUNE_HEADS_SQL, save_a_delta_checkpoint)
        await saver.aprune([thread_id])

        assert len((await _rows(saver, thread_id))["checkpoints"]) == 2


async def test_keep_latest_keeps_the_history_of_a_delta_checkpoint_saved_after_the_thread_check() -> (
    None
):
    async with _saver("aio_base") as saver, _second_saver(saver) as other:
        thread_id = str(uuid4())
        head = await _three_checkpoints(saver, thread_id)
        saved: list[dict] = []

        async def save_a_delta_checkpoint() -> None:
            saved.append(
                await _put(
                    other,
                    thread_id,
                    head,
                    3,
                    {},
                    {"a": "4", "s": "1"},
                    metadata={"counters_since_delta_snapshot": {"a": [1, 1]}},
                )
            )

        _run_once_after(saver, PRUNE_DELTA_CHANNELS_SQL, save_a_delta_checkpoint)
        await saver.aprune([thread_id])

        assert (await _rows(saver, thread_id))["checkpoints"] == [
            ("", head["configurable"]["checkpoint_id"]),
            ("", saved[0]["configurable"]["checkpoint_id"]),
        ]
        history = await saver.aget_delta_channel_history(
            config=saved[0], channels=["a"]
        )
        assert history["a"]["seed"] == [1, 2, 3]
        assert [value for _, _, value in history["a"]["writes"]] == [2]


@pytest.mark.parametrize("name", SAVERS)
async def test_keep_latest_deletes_a_subgraph_call_with_the_checkpoint_it_started_from(
    name: str,
) -> None:
    async with _saver(name) as saver:
        thread_id = str(uuid4())
        older = await _put(saver, thread_id, None, 0, {}, {})
        head = await _put(saver, thread_id, older, 1, {}, {})
        unsaved = str(uuid6(clock_seq=2))
        started_from = {
            "finished:1": older["configurable"]["checkpoint_id"],
            "interrupted:2": head["configurable"]["checkpoint_id"],
            "running:3": unsaved,
            "checkpointer_true": older["configurable"]["checkpoint_id"],
        }
        for ns, root in started_from.items():
            await _three_checkpoints(
                saver, thread_id, ns, metadata={"parents": {"": root}}
            )

        await _call(saver, "prune", [thread_id])

        rows = await _rows(saver, thread_id)
        assert {ns for ns, *_ in rows["checkpoints"]} == {
            "",
            "interrupted:2",
            "running:3",
            "checkpointer_true",
        }
        assert {ns for ns, *_ in rows["writes"]} == {
            "interrupted:2",
            "running:3",
            "checkpointer_true",
        }
        assert {ns for ns, *_ in rows["blobs"]} == {
            "interrupted:2",
            "running:3",
            "checkpointer_true",
        }


async def test_keep_latest_keeps_a_checkpoint_saved_meanwhile_whatever_its_id() -> None:
    async with _saver("aio_base") as saver, _second_saver(saver) as other:
        thread_id = str(uuid4())
        head = await _three_checkpoints(saver, thread_id)
        lower_id = "0" + head["configurable"]["checkpoint_id"][1:]
        saved: list[dict] = []

        async def save_a_child_with_a_lower_id() -> None:
            child = await _put(
                other,
                thread_id,
                head,
                3,
                {"a": [1, 2, 3, 4]},
                {"a": "4", "s": "1"},
                checkpoint_id=lower_id,
            )
            await _call(other, "put_writes", child, [("a", 4)], str(uuid4()))
            saved.append(child)

        _run_once_after(saver, PRUNE_HEADS_SQL, save_a_child_with_a_lower_id)
        await saver.aprune([thread_id])

        loaded = await saver.aget_tuple(saved[0])
        assert loaded is not None, "the checkpoint saved during the prune was deleted"
        assert loaded.checkpoint["channel_values"] == {
            "a": [1, 2, 3, 4],
            "s": ["shared"],
        }
        assert [value for _, _, value in loaded.pending_writes or []] == [4]


@pytest.mark.parametrize("name", SAVERS)
async def test_keep_latest_keeps_writes_saved_before_their_checkpoint(
    name: str,
) -> None:
    async with _saver(name) as saver:
        thread_id = str(uuid4())
        head = await _three_checkpoints(saver, thread_id)
        next_id = str(uuid6(clock_seq=3))
        next_config = {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": "",
                "checkpoint_id": next_id,
            }
        }
        await _call(saver, "put_writes", next_config, [("a", 4)], str(uuid4()))

        await _call(saver, "prune", [thread_id])
        await _put(
            saver, thread_id, head, 3, {}, {"a": "3", "s": "1"}, checkpoint_id=next_id
        )

        loaded = await _call(saver, "get_tuple", next_config)
        assert [value for _, _, value in loaded.pending_writes] == [4]
