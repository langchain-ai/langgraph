"""Shared async utility functions for the Postgres checkpoint & storage classes."""

import asyncio
import time
from collections.abc import AsyncGenerator, Sequence
from contextlib import asynccontextmanager
from typing import cast

from psycopg import AsyncConnection, AsyncCursor, AsyncPipeline
from psycopg.rows import DictRow
from psycopg_pool import AsyncConnectionPool

from langgraph.checkpoint.postgres import _internal

Conn = AsyncConnection[DictRow] | AsyncConnectionPool[AsyncConnection[DictRow]]


@asynccontextmanager
async def get_connection(
    conn: Conn,
) -> AsyncGenerator[AsyncConnection[DictRow], None]:
    if isinstance(conn, AsyncConnection):
        yield conn
    elif isinstance(conn, AsyncConnectionPool):
        async with conn.connection() as conn:
            yield conn
    else:
        raise TypeError(f"Invalid connection type: {type(conn)}")


async def migrations_applied(
    cur: AsyncCursor[DictRow], migrations: Sequence[str]
) -> bool:
    """Whether every migration is recorded as applied. Creates nothing."""
    # only the schema that `CREATE TABLE` would use, not the whole search path
    await cur.execute(
        "SELECT to_regclass(quote_ident(current_schema()) || '.checkpoint_migrations')"
        " IS NOT NULL AS found"
    )
    if not cast(DictRow, await cur.fetchone())["found"]:
        return False
    await cur.execute("SELECT v FROM checkpoint_migrations ORDER BY v DESC LIMIT 1")
    row = await cur.fetchone()
    return row is not None and row["v"] >= len(migrations) - 1


@asynccontextmanager
async def migrations_lock(
    cur: AsyncCursor[DictRow], pipe: AsyncPipeline | None
) -> AsyncGenerator[None, None]:
    """Hold the advisory lock that makes concurrent `setup()` calls take turns.

    See `_internal.migrations_lock`.
    """
    if pipe is not None or not cur.connection.autocommit:
        yield
        return
    deadline = time.monotonic() + _internal.MIGRATIONS_LOCK_TIMEOUT
    try:
        while True:
            await cur.execute(
                "SELECT pg_try_advisory_lock(%s) AS locked",
                (_internal.MIGRATIONS_LOCK_ID,),
            )
            if cast(DictRow, await cur.fetchone())["locked"]:
                break
            if time.monotonic() > deadline:
                _internal.logger.warning(
                    "Could not get the migrations lock in %s seconds, another "
                    "session holds it. Running migrations without it.",
                    _internal.MIGRATIONS_LOCK_TIMEOUT,
                )
                break
            await asyncio.sleep(0.1)
        yield
    finally:
        if not cur.connection.closed:
            await cur.execute(
                "SELECT pg_advisory_unlock(%s)", (_internal.MIGRATIONS_LOCK_ID,)
            )
