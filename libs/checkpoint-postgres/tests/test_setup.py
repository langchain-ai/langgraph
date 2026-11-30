# type: ignore

import asyncio
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from uuid import uuid4

import pytest
from psycopg import AsyncConnection, Connection
from psycopg.errors import ActiveSqlTransaction, AdminShutdown, DivisionByZero
from psycopg.rows import dict_row

from langgraph.checkpoint.postgres import (
    PostgresSaver,
    ShallowPostgresSaver,
    _internal,
)
from langgraph.checkpoint.postgres.aio import (
    AsyncPostgresSaver,
    AsyncShallowPostgresSaver,
)
from tests.conftest import DEFAULT_POSTGRES_URI

REPLICAS = 4
SYNC_SAVERS = [PostgresSaver, ShallowPostgresSaver]
ASYNC_SAVERS = [AsyncPostgresSaver, AsyncShallowPostgresSaver]
NO_LOCK_WARNING = "Could not get the migrations lock"


@pytest.fixture
def database() -> Iterator[str]:
    """URI of a new, empty database."""
    name = f"test_{uuid4().hex[:16]}"
    with Connection.connect(DEFAULT_POSTGRES_URI, autocommit=True) as conn:
        conn.execute(f"CREATE DATABASE {name}")
    try:
        yield DEFAULT_POSTGRES_URI + name
    finally:
        with Connection.connect(DEFAULT_POSTGRES_URI, autocommit=True) as conn:
            conn.execute(f"DROP DATABASE {name} WITH (FORCE)")


def _applied_migrations(database: str) -> list[int]:
    with Connection.connect(database) as conn:
        rows = conn.execute("SELECT v FROM checkpoint_migrations ORDER BY v").fetchall()
    return [row[0] for row in rows]


def _advisory_locks(database: str) -> int:
    with Connection.connect(database) as conn:
        return conn.execute(
            "SELECT count(*) FROM pg_locks WHERE locktype = 'advisory' AND database ="
            " (SELECT oid FROM pg_database WHERE datname = current_database())"
        ).fetchone()[0]


def _open_transactions(database: str) -> int:
    with Connection.connect(database) as conn:
        return conn.execute(
            "SELECT count(*) FROM pg_stat_activity WHERE datname = current_database()"
            " AND pid <> pg_backend_pid() AND state <> 'idle'"
        ).fetchone()[0]


@contextmanager
def _lock_held_elsewhere(database: str) -> Iterator[None]:
    """Another session holds the migrations lock and does not release it."""
    with Connection.connect(database, autocommit=True) as conn:
        conn.execute("SELECT pg_advisory_lock(%s)", (_internal.MIGRATIONS_LOCK_ID,))
        yield


@pytest.mark.parametrize("saver_cls", SYNC_SAVERS)
def test_concurrent_setup(saver_cls: type, database: str) -> None:
    def replica() -> None:
        with saver_cls.from_conn_string(database) as saver:
            saver.setup()

    with ThreadPoolExecutor(REPLICAS) as executor:
        for future in [executor.submit(replica) for _ in range(REPLICAS)]:
            future.result()

    assert _applied_migrations(database) == list(range(len(saver_cls.MIGRATIONS)))


@pytest.mark.parametrize("saver_cls", ASYNC_SAVERS)
async def test_concurrent_asetup(saver_cls: type, database: str) -> None:
    async def replica() -> None:
        async with saver_cls.from_conn_string(database) as saver:
            await saver.setup()

    await asyncio.gather(*(replica() for _ in range(REPLICAS)))

    assert _applied_migrations(database) == list(range(len(saver_cls.MIGRATIONS)))


@pytest.mark.parametrize("saver_cls", SYNC_SAVERS)
def test_setup_releases_lock(saver_cls: type, database: str) -> None:
    class FailingMigration(saver_cls):
        MIGRATIONS = [*saver_cls.MIGRATIONS, "SELECT 1/0"]

    with saver_cls.from_conn_string(database) as saver:
        saver.setup()
        assert _advisory_locks(database) == 0

    with FailingMigration.from_conn_string(database) as saver:
        with pytest.raises(DivisionByZero):
            saver.setup()
        assert _advisory_locks(database) == 0


@pytest.mark.parametrize("saver_cls", ASYNC_SAVERS)
async def test_asetup_releases_lock(saver_cls: type, database: str) -> None:
    class FailingMigration(saver_cls):
        MIGRATIONS = [*saver_cls.MIGRATIONS, "SELECT 1/0"]

    async with saver_cls.from_conn_string(database) as saver:
        await saver.setup()
        assert _advisory_locks(database) == 0

    async with FailingMigration.from_conn_string(database) as saver:
        with pytest.raises(DivisionByZero):
            await saver.setup()
        assert _advisory_locks(database) == 0


@pytest.mark.parametrize("pipeline", [False, True])
@pytest.mark.parametrize("saver_cls", SYNC_SAVERS)
def test_setup_takes_no_lock_when_migrated(
    saver_cls: type,
    pipeline: bool,
    database: str,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    # with no time to wait, a `setup()` that asks for the lock logs the warning
    monkeypatch.setattr(_internal, "MIGRATIONS_LOCK_TIMEOUT", 0)
    with saver_cls.from_conn_string(database) as saver:
        saver.setup()
    with (
        saver_cls.from_conn_string(database, pipeline=pipeline) as saver,
        _lock_held_elsewhere(database),
    ):
        saver.setup()
        assert _open_transactions(database) == 0
    assert NO_LOCK_WARNING not in caplog.text


@pytest.mark.parametrize("pipeline", [False, True])
@pytest.mark.parametrize("saver_cls", ASYNC_SAVERS)
async def test_asetup_takes_no_lock_when_migrated(
    saver_cls: type,
    pipeline: bool,
    database: str,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(_internal, "MIGRATIONS_LOCK_TIMEOUT", 0)
    async with saver_cls.from_conn_string(database) as saver:
        await saver.setup()
    async with saver_cls.from_conn_string(database, pipeline=pipeline) as saver:
        with _lock_held_elsewhere(database):
            await saver.setup()
            assert _open_transactions(database) == 0
    assert NO_LOCK_WARNING not in caplog.text


@pytest.mark.parametrize("saver_cls", SYNC_SAVERS)
def test_setup_migrates_without_lock_after_timeout(
    saver_cls: type,
    database: str,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(_internal, "MIGRATIONS_LOCK_TIMEOUT", 0.3)
    with _lock_held_elsewhere(database):
        with saver_cls.from_conn_string(database) as saver:
            saver.setup()
        # the other session's lock is still its own
        assert _advisory_locks(database) == 1
    assert NO_LOCK_WARNING in caplog.text
    assert _applied_migrations(database) == list(range(len(saver_cls.MIGRATIONS)))


@pytest.mark.parametrize("saver_cls", ASYNC_SAVERS)
async def test_asetup_migrates_without_lock_after_timeout(
    saver_cls: type,
    database: str,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(_internal, "MIGRATIONS_LOCK_TIMEOUT", 0.3)
    with _lock_held_elsewhere(database):
        async with saver_cls.from_conn_string(database) as saver:
            await saver.setup()
        assert _advisory_locks(database) == 1
    assert NO_LOCK_WARNING in caplog.text
    assert _applied_migrations(database) == list(range(len(saver_cls.MIGRATIONS)))


@pytest.mark.parametrize("pipeline", [False, True])
@pytest.mark.parametrize("saver_cls", SYNC_SAVERS)
def test_setup_in_transaction_or_pipeline_takes_no_lock(
    saver_cls: type,
    pipeline: bool,
    database: str,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Polling for the lock would keep this connection's transaction open, and
    # an open transaction blocks the index build of the session that holds it.
    monkeypatch.setattr(_internal, "MIGRATIONS_LOCK_TIMEOUT", 0)
    with (
        _lock_held_elsewhere(database),
        Connection.connect(database, autocommit=pipeline, row_factory=dict_row) as conn,
    ):
        # as before: these connections cannot run `CREATE INDEX CONCURRENTLY`
        with pytest.raises(ActiveSqlTransaction):
            if pipeline:
                with conn.pipeline() as pipe:
                    saver_cls(conn, pipe).setup()
            else:
                saver_cls(conn).setup()
        assert _advisory_locks(database) == 1
    assert NO_LOCK_WARNING not in caplog.text


@pytest.mark.parametrize("pipeline", [False, True])
@pytest.mark.parametrize("saver_cls", ASYNC_SAVERS)
async def test_asetup_in_transaction_or_pipeline_takes_no_lock(
    saver_cls: type,
    pipeline: bool,
    database: str,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(_internal, "MIGRATIONS_LOCK_TIMEOUT", 0)
    with _lock_held_elsewhere(database):
        async with await AsyncConnection.connect(
            database, autocommit=pipeline, row_factory=dict_row
        ) as conn:
            with pytest.raises(ActiveSqlTransaction):
                if pipeline:
                    async with conn.pipeline() as pipe:
                        await saver_cls(conn, pipe).setup()
                else:
                    await saver_cls(conn).setup()
        assert _advisory_locks(database) == 1
    assert NO_LOCK_WARNING not in caplog.text


def _tables(database: str, schema: str) -> int:
    with Connection.connect(database) as conn:
        return conn.execute(
            "SELECT count(*) FROM pg_tables WHERE schemaname = %s", (schema,)
        ).fetchone()[0]


def _tenant_uri(database: str) -> str:
    """The database with a schema of its own ahead of `public` on the search path."""
    with Connection.connect(database, autocommit=True) as conn:
        conn.execute("CREATE SCHEMA tenant")
    return database + "?options=-csearch_path%3Dtenant,public"


@pytest.mark.parametrize("saver_cls", SYNC_SAVERS)
def test_setup_creates_tables_in_current_schema(saver_cls: type, database: str) -> None:
    with saver_cls.from_conn_string(database) as saver:
        saver.setup()
    # the migrated tables in `public` are also on this connection's search path
    with saver_cls.from_conn_string(_tenant_uri(database)) as saver:
        saver.setup()
    assert _tables(database, "tenant") == _tables(database, "public") > 0


@pytest.mark.parametrize("saver_cls", ASYNC_SAVERS)
async def test_asetup_creates_tables_in_current_schema(
    saver_cls: type, database: str
) -> None:
    async with saver_cls.from_conn_string(database) as saver:
        await saver.setup()
    async with saver_cls.from_conn_string(_tenant_uri(database)) as saver:
        await saver.setup()
    assert _tables(database, "tenant") == _tables(database, "public") > 0


@pytest.mark.parametrize("saver_cls", SYNC_SAVERS)
def test_setup_raises_why_connection_closed(saver_cls: type, database: str) -> None:
    class KilledMidMigration(saver_cls):
        MIGRATIONS = [
            *saver_cls.MIGRATIONS,
            "SELECT pg_terminate_backend(pg_backend_pid())",
        ]

    with pytest.raises(AdminShutdown):
        with KilledMidMigration.from_conn_string(database) as saver:
            saver.setup()


@pytest.mark.parametrize("saver_cls", ASYNC_SAVERS)
async def test_asetup_raises_why_connection_closed(
    saver_cls: type, database: str
) -> None:
    class KilledMidMigration(saver_cls):
        MIGRATIONS = [
            *saver_cls.MIGRATIONS,
            "SELECT pg_terminate_backend(pg_backend_pid())",
        ]

    with pytest.raises(AdminShutdown):
        async with KilledMidMigration.from_conn_string(database) as saver:
            await saver.setup()
