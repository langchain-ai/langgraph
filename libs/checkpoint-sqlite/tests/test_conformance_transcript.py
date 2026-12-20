"""Run the transcript conformance capability against AsyncSqliteSaver."""

from __future__ import annotations

import pytest
from langgraph.checkpoint.conformance import validate
from langgraph.checkpoint.conformance.initializer import checkpointer_test

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver


@pytest.mark.asyncio
async def test_transcript_conformance():
    @checkpointer_test(name="AsyncSqliteSaver")
    async def sqlite_saver():
        async with AsyncSqliteSaver.from_conn_string(":memory:") as saver:
            yield saver

    report = await validate(sqlite_saver, capabilities={"transcript"})
    result = report.results["transcript"]
    assert result.passed, "\n".join(result.failures or [])
