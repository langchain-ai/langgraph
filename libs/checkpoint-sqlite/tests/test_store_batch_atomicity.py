"""Regression tests for #8590: a failed batch must not partially commit.

`_cursor` used to COMMIT in a `finally` block, so mutations made earlier in the
batch (e.g. a TTL refresh from a GetOp) persisted even when a later operation
raised. These tests assert the whole batch rolls back on error.
"""

import pytest
from langgraph.store.base import GetOp, PutOp

from langgraph.store.sqlite import AsyncSqliteStore, SqliteStore
from langgraph.store.sqlite.base import _namespace_to_text

SENTINEL = "2000-01-01 00:00:00"
NAMESPACE = ("test",)
PREFIX = _namespace_to_text(NAMESPACE)
TTL_CONFIG = {"default_ttl": 10, "refresh_on_read": True}


def _failing_batch() -> list:
    # The GetOp runs a TTL-refresh UPDATE first; the PutOp then raises during
    # serialization because a set is not JSON-serializable.
    return [
        GetOp(namespace=NAMESPACE, key="key1", refresh_ttl=True),
        PutOp(namespace=NAMESPACE, key="key2", value={"unserializable": {1, 2, 3}}),
    ]


def test_batch_rolls_back_on_error() -> None:
    with SqliteStore.from_conn_string(":memory:", ttl=TTL_CONFIG) as store:
        store.setup()
        store.put(NAMESPACE, "key1", {"value": 1}, ttl=10)
        store.conn.execute(
            "UPDATE store SET expires_at = ? WHERE prefix = ? AND key = ?",
            (SENTINEL, PREFIX, "key1"),
        )

        with pytest.raises(TypeError):
            store.batch(_failing_batch())

        expires_at = store.conn.execute(
            "SELECT expires_at FROM store WHERE prefix = ? AND key = ?",
            (PREFIX, "key1"),
        ).fetchone()[0]
        assert expires_at == SENTINEL


async def test_abatch_rolls_back_on_error() -> None:
    async with AsyncSqliteStore.from_conn_string(":memory:", ttl=TTL_CONFIG) as store:
        await store.setup()
        await store.aput(NAMESPACE, "key1", {"value": 1}, ttl=10)
        await store.conn.execute(
            "UPDATE store SET expires_at = ? WHERE prefix = ? AND key = ?",
            (SENTINEL, PREFIX, "key1"),
        )

        with pytest.raises(TypeError):
            await store.abatch(_failing_batch())

        cur = await store.conn.execute(
            "SELECT expires_at FROM store WHERE prefix = ? AND key = ?",
            (PREFIX, "key1"),
        )
        row = await cur.fetchone()
        assert row[0] == SENTINEL
