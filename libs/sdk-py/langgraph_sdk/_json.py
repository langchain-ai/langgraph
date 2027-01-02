from __future__ import annotations

import dataclasses
import json
import math
from datetime import date, datetime, time
from enum import Enum
from uuid import UUID

try:
    from meteorjson import JSONDecodeError, OPT_NON_STR_KEYS, OPT_SERIALIZE_NUMPY, dumps, loads
except ImportError:
    from json import JSONDecodeError

    OPT_NON_STR_KEYS = 1
    OPT_SERIALIZE_NUMPY = 2

    def _key(value, option):
        if isinstance(value, str):
            return value
        if not option & OPT_NON_STR_KEYS:
            raise TypeError("Dict key must be str")
        if isinstance(value, Enum):
            return _key(value.value, option)
        if isinstance(value, (date, datetime, time, UUID)):
            return value.isoformat() if hasattr(value, "isoformat") else str(value)
        if value is None or isinstance(value, (bool, int, float)):
            return json.dumps(value).lower() if not isinstance(value, float) or math.isfinite(value) else "null"
        raise TypeError(f"Unsupported dict key type: {type(value).__name__}")

    def _normalize(value, default, option, active):
        if value is None or isinstance(value, (str, bool, int)):
            return value
        if isinstance(value, float):
            return value if math.isfinite(value) else None
        if isinstance(value, Enum):
            return _normalize(value.value, default, option, active)
        if isinstance(value, (date, datetime, time)):
            return value.isoformat()
        if isinstance(value, UUID):
            return str(value)
        identity = id(value)
        if identity in active:
            raise TypeError("Circular reference in JSON data")
        active.add(identity)
        try:
            if isinstance(value, dict):
                return {_key(key, option): _normalize(item, default, option, active) for key, item in value.items()}
            if isinstance(value, (list, tuple)):
                return [_normalize(item, default, option, active) for item in value]
            if dataclasses.is_dataclass(value) and not isinstance(value, type):
                items = {item.name: getattr(value, item.name) for item in dataclasses.fields(value)}
                return _normalize(items, default, option, active)
            if option & OPT_SERIALIZE_NUMPY and hasattr(value, "__array_interface__") and hasattr(value, "tolist"):
                return _normalize(value.tolist(), default, option, active)
            if default is not None:
                return _normalize(default(value), default, option, active)
            raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")
        finally:
            active.remove(identity)

    def dumps(value, default=None, option=None):
        return json.dumps(
            _normalize(value, default, option or 0, set()),
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")

    def _invalid_constant(value):
        raise JSONDecodeError("Invalid JSON constant", value, 0)

    def loads(value):
        if isinstance(value, (bytes, bytearray, memoryview)):
            try:
                value = bytes(value).decode("utf-8")
            except UnicodeDecodeError as error:
                raise JSONDecodeError("Invalid UTF-8 in JSON", "", 0) from error
        return json.loads(value, parse_constant=_invalid_constant)
