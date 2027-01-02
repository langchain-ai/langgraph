from __future__ import annotations

import importlib.util
import sys
from datetime import date
from uuid import UUID

import pytest

from langgraph_sdk import _json


@pytest.fixture
def stdlib_codec(monkeypatch):
    monkeypatch.setitem(sys.modules, "meteorjson", None)
    spec = importlib.util.spec_from_file_location("langgraph_stdlib_json", _json.__file__)
    assert spec is not None and spec.loader is not None
    codec = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(codec)
    return codec


def test_stdlib_codec_round_trips_sdk_payloads(stdlib_codec):
    event_id = UUID("12345678-1234-5678-1234-567812345678")
    payload = {1: "café", "date": date(2026, 12, 10), "id": event_id, "score": float("nan")}
    encoded = stdlib_codec.dumps(payload, option=stdlib_codec.OPT_NON_STR_KEYS)
    assert stdlib_codec.loads(memoryview(encoded)) == {
        "1": "café",
        "date": "2026-12-10",
        "id": str(event_id),
        "score": None,
    }


@pytest.mark.parametrize("payload", [b'{"text": "\xff"}', b'{"score": NaN}'])
def test_stdlib_codec_reports_invalid_json(stdlib_codec, payload):
    with pytest.raises(stdlib_codec.JSONDecodeError):
        stdlib_codec.loads(payload)
