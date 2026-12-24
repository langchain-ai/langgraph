import pytest

from langgraph.checkpoint.base import empty_checkpoint
from langgraph.checkpoint.memory import InMemorySaver


@pytest.mark.parametrize("thread_id", [7, "7"])
def test_in_memory_saver_normalizes_int_thread_id(thread_id: int | str) -> None:
    saver = InMemorySaver()
    int_config = {"configurable": {"thread_id": 7}}
    str_config = {"configurable": {"thread_id": "7"}}
    checkpoint = empty_checkpoint()
    versions = {"__start__": "00000000000000000000000000000001.0.0000000000000000"}
    saver.put(
        {"configurable": {"thread_id": thread_id, "checkpoint_ns": ""}},
        checkpoint,
        {"source": "input", "step": 1},
        versions,
    )

    assert list(saver.storage) == ["7"]
    assert saver.get_tuple(int_config) is not None
    assert saver.get_tuple(str_config) is not None
    assert len(list(saver.list(int_config))) == 1
    assert len(list(saver.list(str_config))) == 1

    saver.put_writes(
        {
            "configurable": {
                "thread_id": 7,
                "checkpoint_ns": "",
                "checkpoint_id": checkpoint["id"],
            }
        },
        [("__start__", ["input"])],
        "task-1",
    )
    assert len(saver.writes) == 1
    assert saver.get_tuple(int_config).pending_writes  # type: ignore[union-attr]

    saver.delete_thread(7)
    assert list(saver.storage) == []
    assert saver.get_tuple(int_config) is None
    assert len(list(saver.list(int_config))) == 0
    assert len(saver.writes) == 0


async def test_in_memory_saver_adelete_thread_normalizes_int_thread_id() -> None:
    saver = InMemorySaver()
    config = {"configurable": {"thread_id": 7, "checkpoint_ns": ""}}
    saver.put(config, empty_checkpoint(), {"source": "input", "step": 1}, {})
    assert saver.get_tuple(config) is not None

    await saver.adelete_thread(7)
    assert list(saver.storage) == []
    assert saver.get_tuple(config) is None
