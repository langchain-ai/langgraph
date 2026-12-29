import asyncio
from collections.abc import Awaitable, Callable, Collection, Sequence
from contextlib import asynccontextmanager
from typing import Any
from uuid import uuid4

import pytest
from langgraph.checkpoint.base import empty_checkpoint
from langgraph.checkpoint.base.id import uuid6
from langgraph.checkpoint.conformance import validate
from langgraph.checkpoint.conformance.initializer import checkpointer_test
from langgraph.checkpoint.serde.types import TASKS, _DeltaSnapshot
from psycopg import AsyncConnection, AsyncCursor, Cursor

from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.checkpoint.postgres.base import (
    PRUNE_CHAIN_SQL,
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


async def _sql(saver: Any, sql: str, *params: Any) -> list[tuple]:
    if isinstance(saver, AsyncPostgresSaver):
        async with saver._cursor() as cur:
            await cur.execute(sql, params)
            return [tuple(r.values()) for r in await cur.fetchall()]
    with saver._cursor() as cur:
        cur.execute(sql, params)
        return [tuple(r.values()) for r in cur.fetchall()]


async def _rows(saver: Any, thread_id: str) -> dict[str, list[tuple]]:
    queries = {
        "checkpoints": "SELECT checkpoint_ns, checkpoint_id FROM checkpoints"
        " WHERE thread_id = %s ORDER BY 1, 2",
        "writes": "SELECT checkpoint_ns, checkpoint_id, task_id, idx"
        " FROM checkpoint_writes WHERE thread_id = %s ORDER BY 1, 2, 3, 4",
        "blobs": "SELECT checkpoint_ns, channel, version FROM checkpoint_blobs"
        " WHERE thread_id = %s ORDER BY 1, 2, 3",
    }
    return {t: await _sql(saver, sql, thread_id) for t, sql in queries.items()}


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
) -> None:
    done = False
    cursor = saver._cursor

    class Hooked:
        def __init__(self, cur: Any) -> None:
            self.cur = cur

        def __getattr__(self, name: str) -> Any:
            return getattr(self.cur, name)

        async def execute(self, query: Any, params: Any = None, **kwargs: Any) -> None:
            nonlocal done
            await self.cur.execute(query, params, **kwargs)
            if query is sql and not done:
                done = True
                await action()

    @asynccontextmanager
    async def hooked(**kwargs: Any):
        async with cursor(**kwargs) as cur:
            yield Hooked(cur)

    saver._cursor = hooked


def _counters(*channels: str) -> dict[str, Any]:
    return {"counters_since_delta_snapshot": dict.fromkeys(channels, (1, 1))}


async def _delta_thread(
    saver: Any,
    thread_id: str,
    channels: dict[str, str],
    *,
    value: Any = _DeltaSnapshot("snapshot"),
    metadata: Callable[[int], dict[str, Any]] | None = None,
    v: int = 4,
) -> list[dict]:
    """One checkpoint per character of each channel's line: `s` stores a value for
    the channel, `w` holds a write to it, `b` both, and `x` has a new version of
    it with neither.
    """
    configs: list[dict] = []
    versions: dict[str, str] = {}
    last: dict[str, str] = {}
    for i, column in enumerate(zip(*channels.values(), strict=True)):
        marks = dict(zip(channels, column, strict=True))
        for ch, mark in marks.items():
            if mark in "sbx" or last.get(ch, ".") in "wb":
                versions[ch] = str(i)
        config = await _put(
            saver,
            thread_id,
            configs[-1] if configs else None,
            i,
            {ch: value for ch, mark in marks.items() if mark in "sb"},
            versions.copy(),
            metadata=metadata(i) if metadata else _counters(*channels),
            v=v,
        )
        if writes := [(ch, f"{ch}{i}") for ch, mark in marks.items() if mark in "wb"]:
            await _call(saver, "put_writes", config, writes, str(uuid4()))
        configs.append(config)
        last = marks
    return configs


async def _read(saver: Any, config: dict, channels: Collection[str]) -> dict[str, Any]:
    """What LangGraph reads each channel from: its stored value, or its history."""
    loaded = await _call(saver, "get_tuple", config)
    values = loaded.checkpoint["channel_values"]
    history = await _call(
        saver,
        "get_delta_channel_history",
        config=config,
        channels=[ch for ch in channels if ch not in values],
    )
    return {**values, **history}


async def _links(saver: Any, configs: Sequence[dict]) -> list[tuple]:
    """Each checkpoint left with its parent, both by index, and its row version."""
    ids = [c["configurable"]["checkpoint_id"] for c in configs]
    index = {cid: i for i, cid in enumerate(ids)}
    rows = await _sql(
        saver,
        "SELECT checkpoint_id, parent_checkpoint_id, xmin::text FROM checkpoints"
        " WHERE checkpoint_id = ANY(%s) ORDER BY 1",
        ids,
    )
    return [(index[cid], index.get(parent), xmin) for cid, parent, xmin in rows]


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


@pytest.mark.parametrize(
    "channels, kept",
    [
        pytest.param({"m": "wb..w."}, [1, 4, 5], id="back to the snapshot"),
        pytest.param({"m": "w.w."}, [0, 2, 3], id="never stored"),
        pytest.param({"m": "wws"}, [2], id="stored by the head"),
        pytest.param({"m": "sxw."}, [0, 2, 3], id="stored where nothing wrote"),
        pytest.param({"m": "s.."}, [0, 2], id="the head has the snapshot's version"),
        pytest.param({"m": "s..w."}, [0, 3, 4], id="stored under the same version"),
        pytest.param(
            {"m": "ww.b.w.", "f": ".bw....", "unused": "......."},
            [1, 2, 3, 5, 6],
            id="several channels",
        ),
    ],
)
@pytest.mark.parametrize("name", SAVERS)
async def test_keep_latest_keeps_what_the_head_reads_its_delta_channels_from(
    name: str, channels: dict[str, str], kept: list[int]
) -> None:
    async with _saver(name) as saver:
        ordinary_id, delta_id = str(uuid4()), str(uuid4())
        await _three_checkpoints(saver, ordinary_id)
        configs = await _delta_thread(saver, delta_id, channels)
        head = configs[-1]
        head_id = head["configurable"]["checkpoint_id"]
        branch = await _put(
            saver,
            delta_id,
            configs[0],
            99,
            {},
            {"m": "branch"},
            checkpoint_id="0" + head_id[1:],
        )
        await _call(saver, "put_writes", branch, [("m", "branch")], str(uuid4()))
        loaded = [await _call(saver, "get_tuple", c) for c in configs]
        before = await _read(saver, head, channels)

        await _call(saver, "prune", [ordinary_id, delta_id])

        links = await _links(saver, [*configs, branch])
        assert [link[:2] for link in links] == list(
            zip(kept, [None, *kept[:-1]], strict=True)
        )
        assert await _read(saver, head, channels) == before
        for i in kept:
            after = await _call(saver, "get_tuple", configs[i])
            assert after == loaded[i]._replace(parent_config=after.parent_config)
        assert len((await _rows(saver, ordinary_id))["checkpoints"]) == 1

        await _call(saver, "prune", [delta_id])
        assert await _links(saver, [*configs, branch]) == links, "a row changed"


@pytest.mark.parametrize(
    "value, kept",
    [
        ([1], [1, 2, 3]),
        (0, [1, 2, 3]),
        ("", [1, 2, 3]),
        (False, [1, 2, 3]),
        (None, [0, 1, 2, 3]),
    ],
)
async def test_keep_latest_stops_at_a_plain_value_but_not_at_null_or_an_empty_blob(
    value: Any, kept: list[int]
) -> None:
    async with _saver("base") as saver:
        thread_id = str(uuid4())
        configs = await _delta_thread(saver, thread_id, {"m": "wbw."}, value=value)
        # LangGraph.js saves a blob even for a version with no value.
        for version in ("2", "3"):
            await _sql(
                saver,
                "INSERT INTO checkpoint_blobs (thread_id, channel, version, type)"
                " VALUES (%s, 'm', %s, 'empty') RETURNING 1",
                thread_id,
                version,
            )
        before = await _read(saver, configs[-1], ["m"])

        await _call(saver, "prune", [thread_id])

        assert [i for i, *_ in await _links(saver, configs)] == kept
        assert await _read(saver, configs[-1], ["m"]) == before


# Metadata by who saved the checkpoint: a run, an update, or an update by a release
# older than langgraph 1.2.13 (JS 1.5.0), which has no counters. Each run here ends
# on a snapshot of `m`, so it doesn't name it.
NAMED = {
    "r": _counters("f"),
    "u": {"source": "update", **_counters("m")},
    "o": {"source": "update"},
}
MARK = {"delta_writes_versioned": True}
MARKED = {"r": MARK, "o": {"source": "update", **MARK}}


@pytest.mark.parametrize(
    "line, saved_by, metadata, kept",
    [
        pytest.param("sb.", "rro", NAMED, [1, 2], id="old update"),
        pytest.param("sbw.", "rroo", NAMED, [1, 2, 3], id="old updates"),
        pytest.param("sb.s", "rror", NAMED, [3], id="old update, then a run"),
        pytest.param("sw..", "rrru", NAMED, [1, 3], id="update"),
        pytest.param("sss", "rrr", MARKED, [2], id="no names, run"),
        pytest.param("sb.", "rro", MARKED, [1, 2], id="no names, old update"),
        pytest.param("w.w.", "oooo", MARKED, [0, 1, 2, 3], id="no names, no run"),
    ],
)
async def test_keep_latest_keeps_the_history_of_a_channel_nothing_names(
    line: str, saved_by: str, metadata: dict[str, dict], kept: list[int]
) -> None:
    async with _saver("base") as saver:
        thread_id = str(uuid4())
        configs = await _delta_thread(
            saver,
            thread_id,
            {"m": line},
            value=["snapshot"],
            metadata=lambda i: metadata[saved_by[i]],
        )
        before = await _read(saver, configs[-1], ["m"])

        for _ in range(2):
            await _call(saver, "prune", [thread_id])

            assert [i for i, *_ in await _links(saver, configs)] == kept
            assert await _read(saver, configs[-1], ["m"]) == before


@pytest.mark.parametrize(
    "line, value, names, oldest, counters",
    [
        pytest.param("wws", [1], ".m.", 2, {"m": [0, 0]}, id="only the head left"),
        pytest.param(
            "w..", None, "fm.", 0, {"f": [1, 1], "m": [0, 0]}, id="history left"
        ),
        pytest.param(
            "bw.", _DeltaSnapshot(1), "...", 0, {"m": [0, 0]}, id="snapshot marker"
        ),
    ],
)
async def test_keep_latest_names_the_delta_channels_for_the_next_prune(
    line: str, value: Any, names: str, oldest: int, counters: dict[str, list[int]]
) -> None:
    async with _saver("base") as saver:
        thread_id = str(uuid4())
        configs = await _delta_thread(
            saver,
            thread_id,
            {"m": line},
            value=value,
            metadata=lambda i: {} if names[i] == "." else _counters(names[i]),
        )

        await _call(saver, "prune", [thread_id])

        loaded = await _call(saver, "get_tuple", configs[oldest])
        assert loaded.metadata["counters_since_delta_snapshot"] == counters
        await _call(saver, "put_writes", configs[-1], [("m", "new")], str(uuid4()))
        head = await _put(
            saver,
            thread_id,
            configs[-1],
            3,
            {},
            {"m": "3"},
            metadata={"source": "update"},
        )
        before = await _read(saver, head, ["m"])

        await _call(saver, "prune", [thread_id])

        assert await _read(saver, head, ["m"]) == before
        assert before["m"]["writes"][-1][2] == "new"


@pytest.mark.parametrize("loop", [False, True])
async def test_keep_latest_ends_at_a_parent_that_is_missing_or_loops(
    loop: bool,
) -> None:
    async with _saver("base") as saver:
        configs = await _delta_thread(
            saver, str(uuid4()), {"m": "b.w.", "unused": "...."}
        )
        ids = [c["configurable"]["checkpoint_id"] for c in configs]
        await _sql(
            saver,
            "UPDATE checkpoints SET parent_checkpoint_id = %s"
            " WHERE checkpoint_id = %s RETURNING 1",
            ids[-1] if loop else "missing",
            ids[0],
        )
        before = await _read(saver, configs[-1], ["m"])

        await _call(saver, "prune", [configs[0]["configurable"]["thread_id"]])

        links = await _links(saver, configs)
        assert [link[:2] for link in links] == [(0, None), (2, 0), (3, 2)]
        assert await _read(saver, configs[-1], ["m"]) == before


@pytest.mark.parametrize("root", [None, "missing"])
@pytest.mark.parametrize("name", ["base", "aio_base"])
async def test_history_read_survives_a_prune_between_any_two_statements(
    name: str, root: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    for module in ("postgres", "postgres.aio"):
        monkeypatch.setattr(f"langgraph.checkpoint.{module}._DELTA_PAGE_SIZE", 2)
    cursor = Cursor if name == "base" else AsyncCursor
    execute = cursor.execute
    async with _saver(name) as saver:
        uri = DEFAULT_POSTGRES_URI + saver.conn.info.dbname

        async def read_with_a_prune_before(statement: int) -> bool:
            """Whether the read got to that statement."""
            thread_id = str(uuid4())
            lines = {"m": "wb.w....", "f": "w..w...."}
            configs = await _delta_thread(saver, thread_id, lines)
            await _sql(
                saver,
                "UPDATE checkpoints SET parent_checkpoint_id = %s WHERE thread_id = %s"
                " AND parent_checkpoint_id IS NULL RETURNING 1",
                root,
                thread_id,
            )
            before = await _read(saver, configs[-1], lines)
            ran = 0

            def hooked(*args: Any, **kwargs: Any) -> Any:
                nonlocal ran
                ran += 1
                if ran == statement:
                    with PostgresSaver.from_conn_string(uri) as pruner:
                        pruner.prune([thread_id])
                return execute(*args, **kwargs)

            with monkeypatch.context() as patch:
                patch.setattr(cursor, "execute", hooked)
                assert await _read(saver, configs[-1], lines) == before, statement
            if ran < statement:
                return False
            assert [i for i, *_ in await _links(saver, configs)] == [0, 1, 3, 7]
            return True

        statement = 1
        while await read_with_a_prune_before(statement):
            statement += 1
        assert statement > 6, "the read should take several pages"


@pytest.mark.parametrize("name", ["base", "aio_base"])
async def test_history_read_follows_a_parent_whose_id_sorts_above_its_childs(
    name: str,
) -> None:
    async with _saver(name) as saver:
        thread_id = str(uuid4())
        parent = await _put(saver, thread_id, None, 0, {}, {}, checkpoint_id="2")
        await _call(saver, "put_writes", parent, [("m", "written")], str(uuid4()))
        head = await _put(
            saver, thread_id, parent, 1, {}, {"m": "1"}, checkpoint_id="1"
        )

        history = await _call(
            saver, "get_delta_channel_history", config=head, channels=["m"]
        )

        assert [value for *_, value in history["m"]["writes"]] == ["written"]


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


@pytest.mark.parametrize("line, kept", [("...", [1, 2]), ("w..", [0, 1, 2])])
@pytest.mark.parametrize("name", SAVERS)
async def test_keep_latest_keeps_the_parent_holding_a_pre_v4_heads_sends(
    name: str, line: str, kept: list[int]
) -> None:
    async with _saver(name) as saver:
        thread_id = str(uuid4())
        configs = await _delta_thread(saver, thread_id, {"m": line}, v=1)
        first, second, head = configs
        await _call(saver, "put_writes", first, [(TASKS, "send-1")], str(uuid4()))
        await _call(saver, "put_writes", second, [(TASKS, "send-2")], str(uuid4()))

        await _call(saver, "prune", [thread_id])

        links = await _links(saver, configs)
        assert [link[:2] for link in links] == list(
            zip(kept, [None, *kept[:-1]], strict=True)
        )
        loaded = await _call(saver, "get_tuple", head)
        assert loaded.checkpoint["channel_values"][TASKS] == ["send-2"]


@pytest.mark.parametrize("name", SAVERS)
async def test_delete_removes_every_row_of_the_threads(name: str) -> None:
    async with _saver(name) as saver:
        ordinary_id, delta_id, other_id = str(uuid4()), str(uuid4()), str(uuid4())
        await _three_checkpoints(saver, ordinary_id)
        await _delta_thread(saver, delta_id, {"m": "wb."})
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


@pytest.mark.parametrize(
    "after", [PRUNE_HEADS_SQL, PRUNE_CHAIN_SQL], ids=["heads", "chain"]
)
async def test_keep_latest_keeps_the_history_of_a_delta_checkpoint_saved_while_it_runs(
    after: str,
) -> None:
    async with _saver("aio_base") as saver, _second_saver(saver) as other:
        thread_id = str(uuid4())
        configs = await _delta_thread(saver, thread_id, {"m": "wb.w."})
        saved: list[dict] = []

        async def save_a_child() -> None:
            await other.aput_writes(configs[-1], [("m", "new")], str(uuid4()))
            saved.append(
                await _put(
                    other,
                    thread_id,
                    configs[-1],
                    5,
                    {},
                    {"m": "5"},
                    metadata=_counters("m"),
                )
            )

        _run_once_after(saver, after, save_a_child)
        await saver.aprune([thread_id])

        assert [i for i, *_ in await _links(saver, configs)] == [1, 3, 4]
        history = (await _read(saver, saved[0], ["m"]))["m"]
        assert history["seed"] == _DeltaSnapshot("snapshot")
        assert [value for _, _, value in history["writes"]] == ["m1", "m3", "new"]


async def test_keep_latest_keeps_the_history_of_a_thread_that_turns_delta_while_it_runs() -> (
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
                    metadata=_counters("a"),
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


@pytest.mark.parametrize("line", ["..", "w."], ids=["deleted", "kept as history"])
@pytest.mark.parametrize("name", SAVERS)
async def test_keep_latest_deletes_a_subgraph_call_with_the_checkpoint_it_started_from(
    name: str, line: str
) -> None:
    async with _saver(name) as saver:
        thread_id = str(uuid4())
        older, head = configs = await _delta_thread(saver, thread_id, {"m": line})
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

        assert len(await _links(saver, configs)) == (2 if line == "w." else 1)
        rows = await _rows(saver, thread_id)
        for table in ("checkpoints", "writes", "blobs"):
            assert {ns for ns, *_ in rows[table]} - {""} == {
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
