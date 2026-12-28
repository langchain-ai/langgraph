"""Run channel history conformance capabilities against AsyncSqliteSaver."""

from __future__ import annotations

import pytest
from langgraph.checkpoint.conformance import validate
from langgraph.checkpoint.conformance.initializer import checkpointer_test

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver


@pytest.mark.asyncio
@pytest.mark.parametrize("capability", ["delta_channel_history", "transcript"])
async def test_channel_conformance(capability: str) -> None:
    @checkpointer_test(name="AsyncSqliteSaver")
    async def sqlite_saver():
        async with AsyncSqliteSaver.from_conn_string(":memory:") as saver:
            yield saver

    report = await validate(sqlite_saver, capabilities={capability})
    result = report.results[capability]
    assert result.passed is True and result.tests_passed > 0, result
