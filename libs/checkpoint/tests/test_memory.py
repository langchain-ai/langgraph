import asyncio
import copy
import itertools
import logging
from pathlib import Path
from typing import Any

import pytest
from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel

from langgraph.checkpoint.base import (
    Checkpoint,
    CheckpointMetadata,
    create_checkpoint,
    empty_checkpoint,
)
from langgraph.checkpoint.memory import InMemorySaver, PersistentDict
from langgraph.checkpoint.serde.encrypted import EncryptedSerializer
from langgraph.checkpoint.serde.jsonplus import (
    JsonPlusSerializer,
    _msgpack_ext_hook_to_json,
    _warned_blocked_types,
    _warned_unregistered_types,
)
from langgraph.checkpoint.serde.types import (
    _Transcript,
    _TranscriptEntry,
    _TranscriptRef,
    _TranscriptWrite,
)


class MemoryPydantic(BaseModel):
    foo: str


@pytest.fixture(autouse=True)
def _reset_warned_types() -> None:
    # Warning dedup state is process-global; reset per-test so each case sees
    # a fresh slate and assertions about warning emission are stable.
    _warned_unregistered_types.clear()
    _warned_blocked_types.clear()


class TestMemorySaver:
    @pytest.fixture(autouse=True)
    def setup(self) -> None:
        self.memory_saver = InMemorySaver()

        # objects for test setup
        self.config_1: RunnableConfig = {
            "configurable": {
                "thread_id": "thread-1",
                "checkpoint_ns": "",
                "checkpoint_id": "1",
            }
        }
        self.config_2: RunnableConfig = {
            "configurable": {
                "thread_id": "thread-2",
                "checkpoint_ns": "",
                "checkpoint_id": "2",
            }
        }
        self.config_3: RunnableConfig = {
            "configurable": {
                "thread_id": "thread-2",
                "checkpoint_id": "2-inner",
                "checkpoint_ns": "inner",
            }
        }

        self.chkpnt_1: Checkpoint = empty_checkpoint()
        self.chkpnt_2: Checkpoint = create_checkpoint(self.chkpnt_1, {}, 1)
        self.chkpnt_3: Checkpoint = empty_checkpoint()

        self.metadata_1: CheckpointMetadata = {
            "source": "input",
            "step": 2,
            "writes": {},
            "score": 1,
        }
        self.metadata_2: CheckpointMetadata = {
            "source": "loop",
            "step": 1,
            "writes": {"foo": "bar"},
            "score": None,
        }
        self.metadata_3: CheckpointMetadata = {}

    def test_combined_metadata(self) -> None:
        config: RunnableConfig = {
            "configurable": {
                "thread_id": "thread-2",
                "checkpoint_ns": "",
                "__super_private_key": "super_private_value",
            },
            "metadata": {"run_id": "my_run_id"},
        }
        self.memory_saver.put(
            config, self.chkpnt_2, self.metadata_2, self.chkpnt_2["channel_versions"]
        )
        checkpoint = self.memory_saver.get_tuple(config)
        assert checkpoint is not None
        assert checkpoint.metadata == {
            **self.metadata_2,
            "run_id": "my_run_id",
        }

    async def test_search(self) -> None:
        # set up test
        # save checkpoints
        self.memory_saver.put(
            self.config_1,
            self.chkpnt_1,
            self.metadata_1,
            self.chkpnt_1["channel_versions"],
        )
        self.memory_saver.put(
            self.config_2,
            self.chkpnt_2,
            self.metadata_2,
            self.chkpnt_2["channel_versions"],
        )
        self.memory_saver.put(
            self.config_3,
            self.chkpnt_3,
            self.metadata_3,
            self.chkpnt_3["channel_versions"],
        )

        # call method / assertions
        query_1 = {"source": "input"}  # search by 1 key
        query_2 = {
            "step": 1,
            "writes": {"foo": "bar"},
        }  # search by multiple keys
        query_3: dict[str, Any] = {}  # search by no keys, return all checkpoints
        query_4 = {"source": "update", "step": 1}  # no match

        search_results_1 = list(self.memory_saver.list(None, filter=query_1))
        assert len(search_results_1) == 1
        assert search_results_1[0].metadata == self.metadata_1

        search_results_2 = list(self.memory_saver.list(None, filter=query_2))
        assert len(search_results_2) == 1
        assert search_results_2[0].metadata == self.metadata_2

        search_results_3 = list(self.memory_saver.list(None, filter=query_3))
        assert len(search_results_3) == 3

        search_results_4 = list(self.memory_saver.list(None, filter=query_4))
        assert len(search_results_4) == 0

        # search by config (defaults to checkpoints across all namespaces)
        search_results_5 = list(
            self.memory_saver.list({"configurable": {"thread_id": "thread-2"}})
        )
        assert len(search_results_5) == 2
        assert {
            search_results_5[0].config["configurable"]["checkpoint_ns"],
            search_results_5[1].config["configurable"]["checkpoint_ns"],
        } == {"", "inner"}

        # TODO: test before and limit params

    async def test_asearch(self) -> None:
        # set up test
        # save checkpoints
        self.memory_saver.put(
            self.config_1,
            self.chkpnt_1,
            self.metadata_1,
            self.chkpnt_1["channel_versions"],
        )
        self.memory_saver.put(
            self.config_2,
            self.chkpnt_2,
            self.metadata_2,
            self.chkpnt_2["channel_versions"],
        )
        self.memory_saver.put(
            self.config_3,
            self.chkpnt_3,
            self.metadata_3,
            self.chkpnt_3["channel_versions"],
        )

        # call method / assertions
        query_1 = {"source": "input"}  # search by 1 key
        query_2 = {
            "step": 1,
            "writes": {"foo": "bar"},
        }  # search by multiple keys
        query_3: dict[str, Any] = {}  # search by no keys, return all checkpoints
        query_4 = {"source": "update", "step": 1}  # no match

        search_results_1 = [
            c async for c in self.memory_saver.alist(None, filter=query_1)
        ]
        assert len(search_results_1) == 1
        assert search_results_1[0].metadata == self.metadata_1

        search_results_2 = [
            c async for c in self.memory_saver.alist(None, filter=query_2)
        ]
        assert len(search_results_2) == 1
        assert search_results_2[0].metadata == self.metadata_2

        search_results_3 = [
            c async for c in self.memory_saver.alist(None, filter=query_3)
        ]
        assert len(search_results_3) == 3

        search_results_4 = [
            c async for c in self.memory_saver.alist(None, filter=query_4)
        ]
        assert len(search_results_4) == 0


async def test_memory_saver() -> None:
    memory_saver = InMemorySaver()
    assert isinstance(memory_saver, InMemorySaver)

    async with memory_saver as async_memory_saver:
        assert async_memory_saver is memory_saver

    with memory_saver as sync_memory_saver:
        assert sync_memory_saver is memory_saver


def test_memory_saver_warns_on_unregistered_msgpack(
    caplog: pytest.LogCaptureFixture,
) -> None:
    serde = JsonPlusSerializer()
    memory_saver = InMemorySaver(serde=serde)
    obj = MemoryPydantic(foo="bar")

    checkpoint = empty_checkpoint()
    checkpoint["channel_values"] = {"foo": obj}
    checkpoint["channel_versions"] = {"foo": 1}

    config: RunnableConfig = {
        "configurable": {"thread_id": "thread-1", "checkpoint_ns": ""}
    }

    caplog.set_level(logging.WARNING, logger="langgraph.checkpoint.serde.jsonplus")
    new_config = memory_saver.put(config, checkpoint, {}, {"foo": 1})
    result = memory_saver.get_tuple(new_config)

    assert result is not None
    assert "unregistered type" in caplog.text.lower()
    assert result.checkpoint["channel_values"]["foo"] == obj


def test_memory_saver_allowlist_silences_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    serde = JsonPlusSerializer(
        allowed_msgpack_modules=[("tests.test_memory", "MemoryPydantic")]
    )
    memory_saver = InMemorySaver(serde=serde)
    obj = MemoryPydantic(foo="bar")

    checkpoint = empty_checkpoint()
    checkpoint["channel_values"] = {"foo": obj}
    checkpoint["channel_versions"] = {"foo": 1}

    config: RunnableConfig = {
        "configurable": {"thread_id": "thread-1", "checkpoint_ns": ""}
    }

    caplog.set_level(logging.WARNING, logger="langgraph.checkpoint.serde.jsonplus")
    new_config = memory_saver.put(config, checkpoint, {}, {"foo": 1})
    result = memory_saver.get_tuple(new_config)

    assert result is not None
    assert "unregistered type" not in caplog.text.lower()
    assert result.checkpoint["channel_values"]["foo"] == obj


def test_memory_saver_strict_blocks_unregistered(
    caplog: pytest.LogCaptureFixture,
) -> None:
    serde = JsonPlusSerializer(allowed_msgpack_modules=None)
    memory_saver = InMemorySaver(serde=serde)
    obj = MemoryPydantic(foo="bar")

    checkpoint = empty_checkpoint()
    checkpoint["channel_values"] = {"foo": obj}
    checkpoint["channel_versions"] = {"foo": 1}

    config: RunnableConfig = {
        "configurable": {"thread_id": "thread-1", "checkpoint_ns": ""}
    }

    caplog.set_level(logging.WARNING, logger="langgraph.checkpoint.serde.jsonplus")
    new_config = memory_saver.put(config, checkpoint, {}, {"foo": 1})
    result = memory_saver.get_tuple(new_config)

    assert result is not None
    assert "blocked" in caplog.text.lower()
    expected = obj.model_dump() if hasattr(obj, "model_dump") else obj.dict()
    assert result.checkpoint["channel_values"]["foo"] == expected


def test_memory_saver_with_allowlist_proxy_isolated() -> None:
    serde = JsonPlusSerializer(allowed_msgpack_modules=None)
    memory_saver = InMemorySaver(serde=serde)
    proxy = memory_saver.with_allowlist([("tests.test_memory", "MemoryPydantic")])

    obj = MemoryPydantic(foo="bar")

    checkpoint = empty_checkpoint()
    checkpoint["channel_values"] = {"foo": obj}
    checkpoint["channel_versions"] = {"foo": 1}

    config: RunnableConfig = {
        "configurable": {"thread_id": "thread-1", "checkpoint_ns": ""}
    }

    new_config = proxy.put(config, checkpoint, {}, {"foo": 1})

    proxied = proxy.get_tuple(new_config)
    assert proxied is not None
    assert proxied.checkpoint["channel_values"]["foo"] == obj

    direct = memory_saver.get_tuple(new_config)
    assert direct is not None
    expected = obj.model_dump() if hasattr(obj, "model_dump") else obj.dict()
    assert direct.checkpoint["channel_values"]["foo"] == expected


class TestInMemorySaverDeltaChannel:
    def test_load_blobs_omits_delta_channel(self) -> None:
        """_load_blobs omits delta channels (stored as 'empty'); reconstruction deferred."""
        saver = InMemorySaver()

        thread_id, ns, channel = "t1", "", "messages"
        v1 = "00000000000000000000000000000001.0000000000000000"

        saver.blobs[(thread_id, ns, channel, v1)] = ("empty", b"")

        result = saver._load_blobs(thread_id, ns, {channel: v1})
        assert channel not in result

    def test_get_channel_writes_collects_ancestor_writes_only(self) -> None:
        """`get_delta_channel_history` collects ancestor writes oldest→newest, and
        excludes writes stored at the target checkpoint itself (those are
        pending writes for the next step, applied separately by pregel).

        When the walk reaches the root without finding any stored value for
        the channel, the per-channel entry has no `seed` key (TypedDict
        absence indicates "start empty").
        """
        saver = InMemorySaver()
        serde = JsonPlusSerializer()

        thread_id, ns, channel = "t1", "", "messages"

        cp1 = empty_checkpoint()
        cp1["id"] = "cp1"
        cp2 = empty_checkpoint()
        cp2["id"] = "cp2"
        saver.storage[thread_id][ns] = {
            "cp1": (serde.dumps_typed(cp1), serde.dumps_typed({}), None),
            "cp2": (serde.dumps_typed(cp2), serde.dumps_typed({}), "cp1"),
        }
        # Writes stored at cp1 produced the cp1 snapshot; part of history.
        saver.writes[(thread_id, ns, "cp1")][("task1", 0)] = (
            "task1",
            channel,
            serde.dumps_typed({"content": "hi"}),
            "",
        )
        # Writes stored at cp2 are pending — they will produce cp3 when the
        # step that loaded cp2 completes. They MUST NOT appear in the
        # reconstructed snapshot value at cp2.
        saver.writes[(thread_id, ns, "cp2")][("task2", 0)] = (
            "task2",
            channel,
            serde.dumps_typed({"content": "pending"}),
            "",
        )

        config: RunnableConfig = {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": ns,
                "checkpoint_id": "cp2",
            }
        }
        result = saver.get_delta_channel_history(config=config, channels=[channel])[
            channel
        ]
        # Walk reached the root without finding a stored value → no `seed` key.
        assert "seed" not in result
        values = [v for _, _, v in result["writes"]]
        assert values == [{"content": "hi"}]

    def test_get_channel_writes_at_root_returns_empty(self) -> None:
        """Reconstructing the root checkpoint's state: no ancestors → []."""
        saver = InMemorySaver()
        serde = JsonPlusSerializer()
        thread_id, ns, channel = "t1", "", "messages"

        cp1 = empty_checkpoint()
        cp1["id"] = "cp1"
        saver.storage[thread_id][ns] = {
            "cp1": (serde.dumps_typed(cp1), serde.dumps_typed({}), None),
        }
        saver.writes[(thread_id, ns, "cp1")][("task1", 0)] = (
            "task1",
            channel,
            serde.dumps_typed({"content": "pending"}),
            "",
        )

        config: RunnableConfig = {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": ns,
                "checkpoint_id": "cp1",
            }
        }
        result = saver.get_delta_channel_history(config=config, channels=[channel])[
            channel
        ]
        # No ancestors → no seed found, no writes accumulated.
        assert "seed" not in result
        assert result["writes"] == []

    def test_get_channel_writes_without_checkpoint_id_reads_the_latest(self) -> None:
        saver = InMemorySaver()
        thread: RunnableConfig = {
            "configurable": {"thread_id": "t1", "checkpoint_ns": ""}
        }
        parent = saver.put(thread, empty_checkpoint(), {}, {})
        saver.put_writes(parent, [("messages", "hi")], "task1")
        saver.put(parent, empty_checkpoint(), {}, {})

        result = saver.get_delta_channel_history(config=thread, channels=["messages"])

        assert result == {"messages": {"writes": [("task1", "messages", "hi")]}}


class TestBaseFallbackGetChannelWrites:
    """Exercises the `BaseCheckpointSaver.get_delta_channel_history` default
    implementation — the path third-party savers inherit when they don't
    override `get_delta_channel_history` themselves.

    Regression guard for a bug where the fallback passed the caller's config
    (with `checkpoint_id`) straight to `self.list()`, which most savers
    collapse to a single row — causing the fallback to return `[]`.
    """

    def _build_saver_with_chain(self) -> tuple[InMemorySaver, str, str]:
        """Build an InMemorySaver with a 3-checkpoint chain and per-step writes
        for a `messages` channel.

        Returns `(saver, thread_id, namespace)`. The saver subclass deletes the
        InMemorySaver override so the base class fallback is exercised.
        """

        class _ThirdPartyStyleSaver(InMemorySaver):
            get_delta_channel_history = (
                InMemorySaver.__mro__[1].get_delta_channel_history  # type: ignore[attr-defined]
            )
            aget_delta_channel_history = (
                InMemorySaver.__mro__[1].aget_delta_channel_history  # type: ignore[attr-defined]
            )

        saver = _ThirdPartyStyleSaver()
        serde = JsonPlusSerializer()
        thread_id, ns, channel = "t1", "", "messages"

        cp0 = empty_checkpoint()
        cp0["id"] = "00000000000000000000000000000001.0000000000000000"
        cp1 = empty_checkpoint()
        cp1["id"] = "00000000000000000000000000000002.0000000000000000"
        cp2 = empty_checkpoint()
        cp2["id"] = "00000000000000000000000000000003.0000000000000000"
        saver.storage[thread_id][ns] = {
            cp0["id"]: (serde.dumps_typed(cp0), serde.dumps_typed({}), None),
            cp1["id"]: (serde.dumps_typed(cp1), serde.dumps_typed({}), cp0["id"]),
            cp2["id"]: (serde.dumps_typed(cp2), serde.dumps_typed({}), cp1["id"]),
        }
        # Writes under cp0 produced cp1's state; writes under cp1 produced cp2's.
        saver.writes[(thread_id, ns, cp0["id"])][("task1", 0)] = (
            "task1",
            channel,
            serde.dumps_typed({"content": "first"}),
            "",
        )
        saver.writes[(thread_id, ns, cp1["id"])][("task2", 0)] = (
            "task2",
            channel,
            serde.dumps_typed({"content": "second"}),
            "",
        )
        return saver, thread_id, ns

    def test_fallback_returns_ancestor_writes_oldest_first(self) -> None:
        saver, thread_id, ns = self._build_saver_with_chain()
        target_id = "00000000000000000000000000000003.0000000000000000"
        config: RunnableConfig = {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": ns,
                "checkpoint_id": target_id,
            }
        }

        result = saver.get_delta_channel_history(config=config, channels=["messages"])[
            "messages"
        ]

        # Walk reached root without a stored value → `seed` key absent.
        assert "seed" not in result
        values = [v for _, _, v in result["writes"]]
        assert values == [{"content": "first"}, {"content": "second"}]

    async def test_async_fallback_returns_ancestor_writes_oldest_first(self) -> None:
        saver, thread_id, ns = self._build_saver_with_chain()
        target_id = "00000000000000000000000000000003.0000000000000000"
        config: RunnableConfig = {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": ns,
                "checkpoint_id": target_id,
            }
        }

        result = (
            await saver.aget_delta_channel_history(config=config, channels=["messages"])
        )["messages"]

        assert "seed" not in result
        values = [v for _, _, v in result["writes"]]
        assert values == [{"content": "first"}, {"content": "second"}]

    async def test_async_fallback_concurrent_tasks_do_not_interfere(self) -> None:
        """Regression: the re-entrancy guard must be task-local, not thread-local.

        Two concurrent `aget_delta_channel_history` calls on the same event-loop
        thread must each see their full reconstructed writes. A
        `threading.local()` guard would let whichever task set it first
        short-circuit the other to `writes=[]`.
        """

        saver, thread_id, ns = self._build_saver_with_chain()

        # Force the two tasks to interleave across the `set(True)` boundary:
        # each `aget_tuple` yields control, so if the guard were thread-local
        # the second task would observe `active=True` set by the first.
        orig_aget_tuple = saver.aget_tuple

        async def slow_aget_tuple(config: RunnableConfig) -> Any:
            await asyncio.sleep(0)
            return await orig_aget_tuple(config)

        saver.aget_tuple = slow_aget_tuple  # type: ignore[method-assign]

        target_id = "00000000000000000000000000000003.0000000000000000"
        config: RunnableConfig = {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": ns,
                "checkpoint_id": target_id,
            }
        }

        results = await asyncio.gather(
            saver.aget_delta_channel_history(config=config, channels=["messages"]),
            saver.aget_delta_channel_history(config=config, channels=["messages"]),
        )

        expected_values = [{"content": "first"}, {"content": "second"}]
        for result_map in results:
            result = result_map["messages"]
            assert "seed" not in result
            values = [v for _, _, v in result["writes"]]
            assert values == expected_values


class TestPreDeltaBlobTerminator:
    """Verify the pre-delta blob terminator: when the ancestor walk hits a
    checkpoint whose blob for the channel is a real value, reconstruction
    seeds from it and stops. This guards

      * back-compat: a thread written by pre-delta code, then extended under
        delta — reconstruction must return the correct value without walking
        past the last pre-delta ancestor;
      * perf: without the terminator, every reconstruct-after-migration would
        walk all the way to the thread root.

    Under the new public API a found seed populates `seed` in the
    `DeltaChannelHistory` TypedDict; absence of the `seed` key means the walk
    reached root without finding a stored value.
    """

    def _build_mixed_thread(self) -> tuple[InMemorySaver, str, str, str, str]:
        """Four-checkpoint chain spanning the migration boundary:

        * `cp0` — pre-delta ancestor OLDER than the seed. Its write
          (`OLDER-WRITE`) is already folded into `cp1`'s stored value, so the
          walk must terminate at `cp1` and never reach it.
        * `cp1` — pre-delta, blob `["A"]`. That value is the state ENTERING
          `cp1`; the write stored under `cp1` (`PRE-DELTA-WRITE`) is what
          produced `cp2` and is NOT subsumed by the blob.
        * `cp2` — delta-era, no stored value, write `B`.
        * `cp3` — target, delta-era, write `PENDING-AT-TARGET`.

        Reconstructing at `cp3` must yield seed `["A"]` plus writes
        `["PRE-DELTA-WRITE", "B"]`.

        Returns `(saver, thread_id, ns, channel, cp3_id)`.
        """
        saver = InMemorySaver()
        serde = JsonPlusSerializer()
        thread_id, ns, channel = "t1", "", "messages"

        v0 = "00000000000000000000000000000000.0"
        v1 = "00000000000000000000000000000001.0"
        v2 = "00000000000000000000000000000002.0"
        v3 = "00000000000000000000000000000003.0"

        # Pre-delta: cp0 and cp1 stored real blobs for the channel.
        saver.blobs[(thread_id, ns, channel, v0)] = serde.dumps_typed([])
        saver.blobs[(thread_id, ns, channel, v1)] = serde.dumps_typed(["A"])
        # Delta-era: cp2 and cp3 store "empty"; real writes in checkpoint_writes.
        saver.blobs[(thread_id, ns, channel, v2)] = ("empty", b"")
        saver.blobs[(thread_id, ns, channel, v3)] = ("empty", b"")

        cp0 = empty_checkpoint()
        cp0["id"] = "cp0"
        cp0["channel_versions"][channel] = v0
        cp1 = empty_checkpoint()
        cp1["id"] = "cp1"
        cp1["channel_versions"][channel] = v1
        cp2 = empty_checkpoint()
        cp2["id"] = "cp2"
        cp2["channel_versions"][channel] = v2
        cp3 = empty_checkpoint()
        cp3["id"] = "cp3"
        cp3["channel_versions"][channel] = v3

        saver.storage[thread_id][ns] = {
            "cp0": (serde.dumps_typed(cp0), serde.dumps_typed({}), None),
            "cp1": (serde.dumps_typed(cp1), serde.dumps_typed({}), "cp0"),
            "cp2": (serde.dumps_typed(cp2), serde.dumps_typed({}), "cp1"),
            "cp3": (serde.dumps_typed(cp3), serde.dumps_typed({}), "cp2"),
        }
        # Write under cp0 is older than the seed — cp1's blob already folded
        # it in, and the terminator must stop before reaching it.
        saver.writes[(thread_id, ns, "cp0")][("task0", 0)] = (
            "task0",
            channel,
            serde.dumps_typed("OLDER-WRITE"),
            "",
        )
        # Write under cp1 postdates cp1's blob (it is what produced cp2, which
        # stores no value of its own) and MUST be replayed.
        saver.writes[(thread_id, ns, "cp1")][("task1", 0)] = (
            "task1",
            channel,
            serde.dumps_typed("PRE-DELTA-WRITE"),
            "",
        )
        saver.writes[(thread_id, ns, "cp2")][("task2", 0)] = (
            "task2",
            channel,
            serde.dumps_typed("B"),
            "",
        )
        saver.writes[(thread_id, ns, "cp3")][("task3", 0)] = (
            "task3",
            channel,
            serde.dumps_typed("PENDING-AT-TARGET"),
            "",
        )
        return saver, thread_id, ns, channel, "cp3"

    def test_seed_from_pre_delta_ancestor_blob(self) -> None:
        saver, thread_id, ns, channel, target = self._build_mixed_thread()
        config: RunnableConfig = {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": ns,
                "checkpoint_id": target,
            }
        }

        result = saver.get_delta_channel_history(config=config, channels=[channel])[
            channel
        ]

        # Seed came from the pre-delta blob at cp1.
        assert result["seed"] == ["A"]
        # The seed ancestor's own write and the delta-era write from cp2 both
        # replay through the reducer on top of the seed, oldest first. cp3 is
        # the target — its own write is pending for the NEXT step and must be
        # excluded.
        values = [v for _, _, v in result["writes"]]
        assert values == ["PRE-DELTA-WRITE", "B"]

    def test_seed_bounds_walk_without_dropping_its_own_writes(self) -> None:
        """The seed terminator bounds the walk: writes at ancestors OLDER than
        the seed are already folded into the seed value and must not be
        replayed. The seed ancestor's own write is not one of them — it
        postdates the stored value and produced the next checkpoint.
        """
        saver, thread_id, ns, channel, target = self._build_mixed_thread()
        config: RunnableConfig = {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": ns,
                "checkpoint_id": target,
            }
        }

        result = saver.get_delta_channel_history(config=config, channels=[channel])[
            channel
        ]

        values = [v for _, _, v in result["writes"]]
        # Older than the seed — subsumed by cp1's blob, so the walk stops first.
        assert "OLDER-WRITE" not in values
        # Stored AT the seed ancestor — not subsumed, so it must be replayed.
        assert "PRE-DELTA-WRITE" in values
        # And the pending write at the target is never folded in.
        assert "PENDING-AT-TARGET" not in values


def test_transcript_entries_round_trip_under_encryption() -> None:
    saver = InMemorySaver(
        serde=EncryptedSerializer.from_pycryptodome_aes(key=b"1234567890123456")
    )
    config: RunnableConfig = {"configurable": {"thread_id": "t", "checkpoint_ns": ""}}
    checkpoint = empty_checkpoint()
    checkpoint["channel_values"] = {
        "messages": _TranscriptWrite(
            "T", 0, 1, [_TranscriptEntry(1, "m1", {"text": "a"})]
        )
    }
    saver.put(config, checkpoint, {}, {"messages": 1})
    read = saver.get_transcript(config=config, ref=_TranscriptRef("T", 1))
    assert read.entries == [_TranscriptEntry(1, "m1", {"text": "a"})]


def test_transcript_entries_need_a_new_version() -> None:
    saver = InMemorySaver()
    config: RunnableConfig = {"configurable": {"thread_id": "t", "checkpoint_ns": ""}}
    checkpoint = empty_checkpoint()
    checkpoint["channel_values"] = {
        "messages": _TranscriptWrite("T", 0, 1, [_TranscriptEntry(1, "m1", "a")])
    }
    with pytest.raises(ValueError):
        saver.put(config, checkpoint, {}, {})


def test_transcript_failed_put_stores_no_entries() -> None:
    saver = InMemorySaver()
    config: RunnableConfig = {"configurable": {"thread_id": "t", "checkpoint_ns": ""}}
    checkpoint = empty_checkpoint()
    checkpoint["channel_values"] = {
        "messages": _TranscriptWrite("T", 0, 1, [_TranscriptEntry(1, "m1", "a")]),
        "other": object(),
    }
    with pytest.raises(TypeError):
        saver.put(config, checkpoint, {}, {"messages": 1, "other": 1})
    read = saver.get_transcript(config=config, ref=_TranscriptRef("T", 0))
    assert read == _Transcript("T", [], False)


def test_transcript_bare_ref_is_checked() -> None:
    saver = InMemorySaver()
    config: RunnableConfig = {"configurable": {"thread_id": "t", "checkpoint_ns": ""}}
    checkpoint = empty_checkpoint()
    checkpoint["channel_values"] = {"messages": _TranscriptRef("T", 5)}
    with pytest.raises(ValueError):
        saver.put(config, checkpoint, {}, {"messages": 1})


def test_transcripts_persist_with_factory(tmp_path: Path) -> None:
    def factory_for() -> Any:
        n = itertools.count()

        def factory(*args: Any) -> PersistentDict:
            d = PersistentDict(*args, filename=str(tmp_path / f"{next(n)}.pckl"))
            if Path(d.filename).exists():
                d.load()
            return d

        return factory

    config: RunnableConfig = {"configurable": {"thread_id": "t", "checkpoint_ns": ""}}
    checkpoint = empty_checkpoint()
    checkpoint["channel_values"] = {
        "messages": _TranscriptWrite("T", 0, 1, [_TranscriptEntry(1, "m1", "a")])
    }
    with InMemorySaver(factory=factory_for()) as saver:
        saver.put(config, checkpoint, {}, {"messages": 1})

    with InMemorySaver(factory=factory_for()) as saver:
        read = saver.get_transcript(config=config, ref=_TranscriptRef("T", 1))
    assert read.entries == [_TranscriptEntry(1, "m1", "a")]


def test_transcript_ref_round_trips() -> None:
    serde = JsonPlusSerializer(allowed_msgpack_modules=None)
    ref = _TranscriptRef("T", 2)
    assert serde.loads_typed(serde.dumps_typed(ref)) == ref
    assert serde.loads_typed(serde.dumps_typed({"messages": ref})) == {"messages": ref}
    as_json = JsonPlusSerializer(__unpack_ext_hook__=_msgpack_ext_hook_to_json)
    assert as_json.loads_typed(serde.dumps_typed({"messages": ref})) == {
        "messages": {"transcript_id": "T", "head": 2}
    }


@pytest.mark.parametrize("pickle_fallback", [False, True])
@pytest.mark.parametrize("nested", [False, True])
def test_transcript_write_is_not_serializable(
    nested: bool, pickle_fallback: bool
) -> None:
    write = _TranscriptWrite("T", 0, 1, [_TranscriptEntry(1, "m1", "a")])
    serde = JsonPlusSerializer(pickle_fallback=pickle_fallback)
    with pytest.raises(TypeError, match="does not store transcripts"):
        serde.dumps_typed({"messages": write} if nested else write)


def _snapshot_saver(saver: InMemorySaver) -> tuple[Any, Any, Any, Any]:
    return (
        copy.deepcopy(saver.storage),
        copy.deepcopy(saver.blobs),
        copy.deepcopy(saver.transcripts),
        copy.deepcopy(saver.transcript_entries),
    )


def test_transcript_initial_storage_and_identical_replay() -> None:
    saver = InMemorySaver()
    config: RunnableConfig = {"configurable": {"thread_id": "t", "checkpoint_ns": ""}}
    entry = _TranscriptEntry(1, "m1", "hello")
    cp = empty_checkpoint()
    cp["channel_versions"] = {"messages": 1}
    cp["channel_values"] = {"messages": _TranscriptWrite("T", 0, 1, [entry])}

    saved = saver.put(config, cp, {}, {"messages": 1})
    got = saver.get(saved)
    assert got is not None
    assert got["channel_values"] == {"messages": _TranscriptRef("T", 1)}
    assert saver.get_transcript(
        config=config, ref=_TranscriptRef("T", 1)
    ) == _Transcript("T", [entry], False)

    # Replay with identical _TranscriptWrite
    replayed = saver.put(config, cp, {}, {"messages": 1})
    assert replayed == saved
    got_after_write_replay = saver.get(saved)
    assert got_after_write_replay is not None
    assert got_after_write_replay["channel_values"] == {
        "messages": _TranscriptRef("T", 1)
    }
    assert saver.get_transcript(
        config=config, ref=_TranscriptRef("T", 1)
    ) == _Transcript("T", [entry], False)
    assert len(saver.transcript_entries[("t", "", "T")]) == 1

    # Replay with equivalent _TranscriptRef
    cp["channel_values"] = {"messages": _TranscriptRef("T", 1)}
    replayed_ref = saver.put(config, cp, {}, {"messages": 1})
    assert replayed_ref == saved
    assert saver.get_transcript(
        config=config, ref=_TranscriptRef("T", 1)
    ) == _Transcript("T", [entry], False)


def test_transcript_replay_omitting_channel_rejected() -> None:
    saver = InMemorySaver()
    config: RunnableConfig = {"configurable": {"thread_id": "t", "checkpoint_ns": ""}}
    entry = _TranscriptEntry(1, "m1", "hello")
    cp = empty_checkpoint()
    cp["channel_versions"] = {"messages": 1}
    cp["channel_values"] = {"messages": _TranscriptWrite("T", 0, 1, [entry])}

    saved = saver.put(config, cp, {}, {"messages": 1})
    before_snapshot = _snapshot_saver(saver)

    cp["channel_values"] = {}
    with pytest.raises(ValueError, match="changes the pointer on messages"):
        saver.put(config, cp, {}, {"messages": 1})

    got = saver.get(saved)
    assert got is not None
    assert got["channel_values"] == {"messages": _TranscriptRef("T", 1)}
    assert saver.get_transcript(
        config=config, ref=_TranscriptRef("T", 1)
    ) == _Transcript("T", [entry], False)
    assert _snapshot_saver(saver) == before_snapshot


def test_transcript_replay_incompatible_replacement_rejected() -> None:
    saver = InMemorySaver()
    config: RunnableConfig = {"configurable": {"thread_id": "t", "checkpoint_ns": ""}}
    entry = _TranscriptEntry(1, "m1", "hello")
    cp = empty_checkpoint()
    cp["channel_versions"] = {"messages": 1}
    cp["channel_values"] = {"messages": _TranscriptWrite("T", 0, 1, [entry])}

    saved = saver.put(config, cp, {}, {"messages": 1})
    before_snapshot = _snapshot_saver(saver)

    cp["channel_values"] = {"messages": "hello"}
    with pytest.raises(ValueError, match="changes the pointer on messages"):
        saver.put(config, cp, {}, {"messages": 1})

    got = saver.get(saved)
    assert got is not None
    assert got["channel_values"] == {"messages": _TranscriptRef("T", 1)}
    assert saver.get_transcript(
        config=config, ref=_TranscriptRef("T", 1)
    ) == _Transcript("T", [entry], False)
    assert _snapshot_saver(saver) == before_snapshot


def test_transcript_replay_omitting_one_of_multiple_channels_rejected() -> None:
    saver = InMemorySaver()
    config: RunnableConfig = {"configurable": {"thread_id": "t", "checkpoint_ns": ""}}
    e1 = _TranscriptEntry(1, "m1", "hello")
    e2 = _TranscriptEntry(1, "n1", "note")
    cp = empty_checkpoint()
    cp["channel_versions"] = {"messages": 1, "notes": 1}
    cp["channel_values"] = {
        "messages": _TranscriptWrite("T1", 0, 1, [e1]),
        "notes": _TranscriptWrite("T2", 0, 1, [e2]),
    }

    saved = saver.put(config, cp, {}, {"messages": 1, "notes": 1})
    before_snapshot = _snapshot_saver(saver)

    cp["channel_values"] = {"notes": _TranscriptWrite("T2", 0, 1, [e2])}
    with pytest.raises(ValueError, match="changes the pointer on messages"):
        saver.put(config, cp, {}, {"messages": 1, "notes": 1})

    got = saver.get(saved)
    assert got is not None
    assert got["channel_values"] == {
        "messages": _TranscriptRef("T1", 1),
        "notes": _TranscriptRef("T2", 1),
    }
    assert saver.get_transcript(
        config=config, ref=_TranscriptRef("T1", 1)
    ) == _Transcript("T1", [e1], False)
    assert saver.get_transcript(
        config=config, ref=_TranscriptRef("T2", 1)
    ) == _Transcript("T2", [e2], False)
    assert _snapshot_saver(saver) == before_snapshot


def test_ordinary_checkpoint_replay_compatible() -> None:
    saver = InMemorySaver()
    config: RunnableConfig = {"configurable": {"thread_id": "t", "checkpoint_ns": ""}}
    cp = empty_checkpoint()
    cp["channel_versions"] = {"count": 1}
    cp["channel_values"] = {"count": 1}

    saved = saver.put(config, cp, {}, {"count": 1})
    replayed = saver.put(config, cp, {}, {"count": 1})
    assert replayed == saved
    got = saver.get(saved)
    assert got is not None
    assert got["channel_values"] == {"count": 1}

    cp["channel_values"] = {}
    replayed_empty = saver.put(config, cp, {}, {"count": 1})
    assert replayed_empty == saved
    got_empty = saver.get(saved)
    assert got_empty is not None
    assert got_empty["channel_values"] == {}
