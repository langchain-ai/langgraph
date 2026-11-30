"""Shared utility functions for the Postgres checkpoint & storage classes."""

import logging
import time
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from typing import cast

from psycopg import Connection, Cursor, Pipeline
from psycopg.rows import DictRow
from psycopg_pool import ConnectionPool

logger = logging.getLogger(__name__)

Conn = Connection[DictRow] | ConnectionPool[Connection[DictRow]]

# Key of the advisory lock that `setup()` holds while it applies migrations.
MIGRATIONS_LOCK_ID = 7653699936046532965
# Seconds `setup()` waits for that lock before it migrates without it.
MIGRATIONS_LOCK_TIMEOUT = 30.0


@contextmanager
def get_connection(conn: Conn) -> Generator[Connection[DictRow], None, None]:
    if isinstance(conn, Connection):
        yield conn
    elif isinstance(conn, ConnectionPool):
        with conn.connection() as conn:
            yield conn
    else:
        raise TypeError(f"Invalid connection type: {type(conn)}")


def migrations_applied(cur: Cursor[DictRow], migrations: Sequence[str]) -> bool:
    """Whether every migration is recorded as applied. Creates nothing."""
    # only the schema that `CREATE TABLE` would use, not the whole search path
    cur.execute(
        "SELECT to_regclass(quote_ident(current_schema()) || '.checkpoint_migrations')"
        " IS NOT NULL AS found"
    )
    if not cast(DictRow, cur.fetchone())["found"]:
        return False
    cur.execute("SELECT v FROM checkpoint_migrations ORDER BY v DESC LIMIT 1")
    row = cur.fetchone()
    return row is not None and row["v"] >= len(migrations) - 1


@contextmanager
def migrations_lock(
    cur: Cursor[DictRow], pipe: Pipeline | None
) -> Generator[None, None, None]:
    """Hold the advisory lock that makes concurrent `setup()` calls take turns.

    The lock is session-level, because `CREATE INDEX CONCURRENTLY` cannot run in
    a transaction. It is polled for, because that statement waits for every
    open transaction to end, and a session blocked in `pg_advisory_lock` has
    one open: it would deadlock with the session that builds an index while
    holding the lock.

    A connection in a transaction or in a pipeline takes no lock. It cannot run
    the index migrations, and polling would keep its transaction open.
    """
    if pipe is not None or not cur.connection.autocommit:
        yield
        return
    deadline = time.monotonic() + MIGRATIONS_LOCK_TIMEOUT
    try:
        while True:
            cur.execute(
                "SELECT pg_try_advisory_lock(%s) AS locked", (MIGRATIONS_LOCK_ID,)
            )
            if cast(DictRow, cur.fetchone())["locked"]:
                break
            if time.monotonic() > deadline:
                # A lock nobody will release, for example one taken through a
                # transaction-mode pooler, must not block every later `setup()`.
                logger.warning(
                    "Could not get the migrations lock in %s seconds, another "
                    "session holds it. Running migrations without it.",
                    MIGRATIONS_LOCK_TIMEOUT,
                )
                break
            time.sleep(0.1)
        yield
    finally:
        # Also when the lock was not taken: an interrupted attempt may have
        # taken it, and unlocking a lock that is not held is harmless. A closed
        # connection has released it, and unlocking would hide why it closed.
        if not cur.connection.closed:
            cur.execute("SELECT pg_advisory_unlock(%s)", (MIGRATIONS_LOCK_ID,))
