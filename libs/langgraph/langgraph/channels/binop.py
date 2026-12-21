import collections.abc
from collections.abc import Callable, Sequence
from functools import partial
from typing import Any, Generic, NotRequired, Required, Self

from langgraph.checkpoint.serde.types import _DeltaSnapshot

from langgraph._internal._constants import OVERWRITE
from langgraph._internal._typing import MISSING
from langgraph.channels.base import BaseChannel, Value
from langgraph.errors import (
    EmptyChannelError,
    ErrorCode,
    InvalidUpdateError,
    create_error_message,
)
from langgraph.types import Overwrite

__all__ = ("BinaryOperatorAggregate",)


class _IndexedMessageCache:
    """Tracks a channel's message list and its `id -> index` map across updates."""

    __slots__ = (
        "tracked_list",
        "snapshot",
        "snapshot_shared",
        "index",
        "obj_ids",
        "index_shared",
    )

    def __init__(self) -> None:
        self.tracked_list: list[Any] | None = None
        self.snapshot: list[Any] | None = None
        self.snapshot_shared: bool = False
        self.index: dict[str, int] | None = None
        self.obj_ids: set[int] | None = None
        self.index_shared: bool = False

    def invalidate(self) -> None:
        self.tracked_list = None
        self.snapshot = None
        self.snapshot_shared = False
        self.index = None
        self.obj_ids = None
        self.index_shared = False

    def take_working(
        self, current: Any
    ) -> tuple[list[Any], dict[str, int], set[int]] | None:
        if (
            self.index is None
            or self.obj_ids is None
            or current is not self.tracked_list
        ):
            return None
        try:
            if not (current == self.snapshot):
                return None
        except Exception:
            return None
        working = current.copy() if self.snapshot_shared else self.snapshot
        index = self.index.copy() if self.index_shared else self.index
        obj_ids = self.obj_ids.copy() if self.index_shared else self.obj_ids
        assert working is not None
        return working, index, obj_ids

    def store(
        self,
        result: list[Any],
        index: dict[str, int] | None,
        obj_ids: set[int] | None,
    ) -> None:
        if index is None or obj_ids is None:
            self.invalidate()
            return
        self.tracked_list = result
        self.snapshot = result.copy()
        self.snapshot_shared = False
        self.index = index
        self.obj_ids = obj_ids
        self.index_shared = False

    def fork(self, new_tracked_list: Any) -> "_IndexedMessageCache":
        forked = _IndexedMessageCache()
        if self.index is not None and self.obj_ids is not None:
            self.index_shared = True
            self.snapshot_shared = True
            forked.tracked_list = new_tracked_list
            forked.snapshot = self.snapshot
            forked.snapshot_shared = True
            forked.index = self.index
            forked.obj_ids = self.obj_ids
            forked.index_shared = True
        return forked


def _get_indexed_reducer(operator: Callable[..., Any]) -> Any:
    if (indexed := getattr(operator, "_langgraph_indexed_reducer", None)) is not None:
        return indexed
    if (
        isinstance(operator, partial)
        and not operator.args
        and (indexed := getattr(operator.func, "_langgraph_indexed_reducer", None))
        is not None
    ):
        kw = operator.keywords
        if not kw or (len(kw) == 1 and "format" in kw and kw["format"] is None):
            return indexed
    return None


# Adapted from typing_extensions
def _strip_extras(t):  # type: ignore[no-untyped-def]
    """Strips Annotated, Required and NotRequired from a given type."""
    if hasattr(t, "__origin__"):
        if t.__origin__ in (Required, NotRequired):
            return _strip_extras(t.__args__[0])
        return _strip_extras(t.__origin__)
    return t


def _get_overwrite(value: Any) -> tuple[bool, Any]:
    """Inspects the given value and returns (is_overwrite, overwrite_value).

    Recognises three forms:

    * The typed `Overwrite` dataclass instance.
    * The sentinel-keyed `{"__overwrite__": value}` dict form.
    * The dataclass-erased `{"value": ..., "type": "__overwrite__"}` form that
      results from JSON-serialising an `Overwrite` (e.g. an `orjson`-encoded
      state update routed through the LangGraph API server). This keeps the
      `Overwrite` semantics intact across JSON boundaries that strip dataclass
      types.
    """
    if isinstance(value, Overwrite):
        return True, value.value
    if isinstance(value, dict):
        if len(value) == 1 and OVERWRITE in value:
            return True, value[OVERWRITE]
        if value.get("type") == OVERWRITE and "value" in value:
            return True, value["value"]
    return False, None


def _operators_equal(a: Callable, b: Callable) -> bool:
    """Return True if two channel functions (reducers, `search_text`) match.

    An inline lambda in `Annotated` is a new object each time a subclass or
    forward reference re-evaluates it, so any pairing with a lambda is equal.
    """
    lam = "<lambda>"
    if getattr(a, "__name__", None) == lam or getattr(b, "__name__", None) == lam:
        return True
    # `==`, not `is`: each access to a bound method makes a new object.
    return a == b


class BinaryOperatorAggregate(Generic[Value], BaseChannel[Value, Value, Value]):
    """Stores the result of applying a binary operator to the current value and each new value.

    ```python
    import operator

    total = Channels.BinaryOperatorAggregate(int, operator.add)
    ```
    """

    __slots__ = ("value", "operator", "_indexed_reducer", "_idx")

    def __init__(self, typ: type[Value], operator: Callable[[Value, Value], Value]):
        super().__init__(typ)
        self.operator = operator
        self._indexed_reducer: Any = _get_indexed_reducer(operator)
        self._idx: _IndexedMessageCache | None = (
            _IndexedMessageCache() if self._indexed_reducer is not None else None
        )
        # special forms from typing or collections.abc are not instantiable
        # so we need to replace them with their concrete counterparts
        typ = _strip_extras(typ)
        if typ in (collections.abc.Sequence, collections.abc.MutableSequence):
            typ = list
        if typ in (collections.abc.Set, collections.abc.MutableSet):
            typ = set
        if typ in (collections.abc.Mapping, collections.abc.MutableMapping):
            typ = dict
        try:
            self.value = typ()
        except Exception:
            self.value = MISSING

    def __eq__(self, value: object) -> bool:
        return isinstance(value, BinaryOperatorAggregate) and _operators_equal(
            self.operator, value.operator
        )

    @property
    def ValueType(self) -> type[Value]:
        """The type of the value stored in the channel."""
        return self.typ

    @property
    def UpdateType(self) -> type[Value]:
        """The type of the update received by the channel."""
        return self.typ

    def copy(self) -> Self:
        """Return a copy of the channel."""
        empty = self.__class__(self.typ, self.operator)
        empty.key = self.key
        empty.value = self.value
        if self._idx is not None and self.value is self._idx.tracked_list:
            empty._idx = self._idx.fork(empty.value)
        return empty

    def from_checkpoint(self, checkpoint: Value) -> Self:
        empty = self.__class__(self.typ, self.operator)
        empty.key = self.key
        # A thread written while this field was a DeltaChannel stores snapshots.
        if isinstance(checkpoint, _DeltaSnapshot):
            checkpoint = checkpoint.value
        if checkpoint is not MISSING:
            empty.value = checkpoint
        return empty

    def update(self, values: Sequence[Value]) -> bool:
        if not values:
            return False
        if self._idx is not None:
            return self._update_indexed(values)
        if self.value is MISSING:
            self.value = values[0]
            values = values[1:]
        seen_overwrite: bool = False
        for value in values:
            is_overwrite, overwrite_value = _get_overwrite(value)
            if is_overwrite:
                if seen_overwrite:
                    msg = create_error_message(
                        message="Can receive only one Overwrite value per super-step.",
                        error_code=ErrorCode.INVALID_CONCURRENT_GRAPH_UPDATE,
                    )
                    raise InvalidUpdateError(msg)
                self.value = overwrite_value
                seen_overwrite = True
                continue
            if not seen_overwrite:
                self.value = self.operator(self.value, value)
        return True

    def _update_indexed(self, values: Sequence[Value]) -> bool:
        cache = self._idx
        assert cache is not None
        if self.value is MISSING:
            self.value = values[0]
            values = values[1:]
            cache.invalidate()
            if not values:
                return True
        seen_overwrite = False
        prepared = False
        cached: tuple[list[Any], dict[str, int], set[int]] | None = None
        merged: list[Any] | None = None
        index: dict[str, int] | None = None
        obj_ids: set[int] | None = None
        try:
            for value in values:
                is_overwrite, overwrite_value = _get_overwrite(value)
                if is_overwrite:
                    if seen_overwrite:
                        msg = create_error_message(
                            message="Can receive only one Overwrite value per super-step.",
                            error_code=ErrorCode.INVALID_CONCURRENT_GRAPH_UPDATE,
                        )
                        raise InvalidUpdateError(msg)
                    self.value = overwrite_value
                    seen_overwrite = True
                    cached = None
                    merged = None
                    index = None
                    obj_ids = None
                    continue
                if seen_overwrite:
                    continue
                if not prepared:
                    prepared = True
                    cached = cache.take_working(self.value)
                merged, index, obj_ids = self._indexed_reducer(
                    self.value, value, cached
                )
                self.value = merged  # type: ignore[assignment]
                cached = (
                    (merged, index, obj_ids)
                    if index is not None and obj_ids is not None
                    else None
                )
        except Exception:
            cache.invalidate()
            raise
        if not seen_overwrite and merged is not None:
            cache.store(merged, index, obj_ids)
        else:
            cache.invalidate()
        return True

    def get(self) -> Value:
        if self.value is MISSING:
            raise EmptyChannelError()
        return self.value

    def is_available(self) -> bool:
        return self.value is not MISSING

    def checkpoint(self) -> Value:
        return self.value
