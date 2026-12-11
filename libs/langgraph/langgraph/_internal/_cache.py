from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence
from typing import Any

from langchain_core.messages import BaseMessage


def _is_hashable(obj: Any) -> bool:
    # isinstance(obj, Hashable) is true for any tuple, even one holding lists or messages
    try:
        hash(obj)
    except TypeError:
        return False
    return True


def _freeze(obj: Any, depth: int = 10) -> Hashable:
    if depth <= 0 or _is_hashable(obj):
        # already hashable, no need to freeze
        return obj
    elif isinstance(obj, BaseMessage):
        # every message gets a unique id, so keep ids out of the key like the chat model cache does
        return obj.model_copy(update={"id": None})
    elif isinstance(obj, Mapping):
        # sort keys so {"a":1,"b":2} == {"b":2,"a":1}
        return tuple(sorted((k, _freeze(v, depth - 1)) for k, v in obj.items()))
    elif isinstance(obj, Sequence):
        return tuple(_freeze(x, depth - 1) for x in obj)
    # numpy / pandas etc. can provide their own .tobytes()
    elif hasattr(obj, "tobytes"):
        return (
            type(obj).__name__,
            obj.tobytes(),
            obj.shape if hasattr(obj, "shape") else None,
        )
    return obj  # strings, ints, dataclasses with frozen=True, etc.


def default_cache_key(*args: Any, **kwargs: Any) -> str | bytes:
    """Default cache key function that uses the arguments and keyword arguments to generate a hashable key."""
    import pickle

    # protocol 5 strikes a good balance between speed and size
    return pickle.dumps((_freeze(args), _freeze(kwargs)), protocol=5, fix_imports=False)
