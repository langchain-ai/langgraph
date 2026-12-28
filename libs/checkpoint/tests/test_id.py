from __future__ import annotations

import pytest

from langgraph.checkpoint.base import id as id_module
from langgraph.checkpoint.base.id import uuid6


@pytest.fixture(autouse=True)
def _reset_last_timestamp(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(id_module, "_last_v6_timestamp", None)


def _set_clock(monkeypatch: pytest.MonkeyPatch, nanoseconds: int) -> None:
    monkeypatch.setattr(id_module.time, "time_ns", lambda: nanoseconds)


def test_uuid6_sorts_after_parent_when_clock_moves_backward(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_clock(monkeypatch, 1_800_000_000_000_000_000)
    parent = uuid6(clock_seq=1)

    # A later process whose clock is 1ms behind the parent's process.
    monkeypatch.setattr(id_module, "_last_v6_timestamp", None)
    _set_clock(monkeypatch, 1_800_000_000_000_000_000 - 1_000_000)
    child = uuid6(clock_seq=2, after=str(parent))

    assert str(child) > str(parent)


def test_uuid6_after_ignores_non_uuid6_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_clock(monkeypatch, 1_800_000_000_000_000_000)

    assert uuid6(after="not-a-uuid").version == 6
    assert uuid6(after="12345678-1234-5678-1234-567812345678").version == 6
