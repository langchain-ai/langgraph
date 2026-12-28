from langgraph._internal._constants import (
    CONFIG_KEY_RESUMING,
    CONFIG_KEY_SCRATCHPAD,
    NULL_TASK_ID,
    PULL,
    PUSH,
    RESUME,
    TASKS,
)
from langgraph._internal._runnable import RunnableCallable
from langgraph.channels.last_value import LastValue
from langgraph.channels.topic import Topic
from langgraph.pregel._algo import _scratchpad, prepare_next_tasks, task_path_str
from langgraph.pregel._checkpoint import channels_from_checkpoint, empty_checkpoint
from langgraph.pregel._loop import SyncPregelLoop
from langgraph.pregel._read import PregelNode
from langgraph.types import Send


def test_prepare_next_tasks() -> None:
    config = {}
    processes = {}
    checkpoint = empty_checkpoint()
    channels, managed = channels_from_checkpoint({}, checkpoint)

    assert (
        prepare_next_tasks(
            checkpoint,
            {},
            processes,
            channels,
            managed,
            config,
            0,
            -1,
            for_execution=False,
        )
        == {}
    )
    assert (
        prepare_next_tasks(
            checkpoint,
            {},
            processes,
            channels,
            managed,
            config,
            0,
            -1,
            for_execution=True,
            checkpointer=None,
            store=None,
            manager=None,
        )
        == {}
    )

    # TODO: add more tests


def test_tuple_str() -> None:
    push_path_a = (PUSH, 2)
    pull_path_a = (PULL, "abc")
    push_path_b = (PUSH, push_path_a, 1)
    push_path_c = (PUSH, push_path_b, 3)

    assert task_path_str(push_path_a) == f"~{PUSH}, 0000000002"
    assert task_path_str(push_path_b) == f"~{PUSH}, ~{PUSH}, 0000000002, 0000000001"
    assert (
        task_path_str(push_path_c)
        == f"~{PUSH}, ~{PUSH}, ~{PUSH}, 0000000002, 0000000001, 0000000003"
    )
    assert task_path_str(pull_path_a) == f"~{PULL}, abc"

    path_list = [push_path_b, push_path_a, pull_path_a, push_path_c]
    assert sorted(map(task_path_str, path_list)) == [
        f"~{PULL}, abc",
        f"~{PUSH}, 0000000002",
        f"~{PUSH}, ~{PUSH}, 0000000002, 0000000001",
        f"~{PUSH}, ~{PUSH}, ~{PUSH}, 0000000002, 0000000001, 0000000003",
    ]


def test_prepare_next_tasks_send_fetches_tasks_once() -> None:
    class _CountingTopic(Topic[Send]):
        __slots__ = ("get_calls",)

        def __init__(self, typ: type[Send] = Send, accumulate: bool = False) -> None:
            super().__init__(typ, accumulate)
            self.get_calls = 0

        def get(self) -> list[Send]:
            self.get_calls += 1
            return list(super().get())

    checkpoint = empty_checkpoint()
    specs = {TASKS: _CountingTopic()}
    channels, managed = channels_from_checkpoint(specs, checkpoint)
    sends = [Send("worker", {"i": i}) for i in range(5)]
    channels[TASKS].update(sends)

    worker = PregelNode(
        tags=[],
        triggers=[],
        channels=[],
        bound=RunnableCallable(lambda x: x),
    )
    processes = {"worker": worker}

    tasks = prepare_next_tasks(
        checkpoint,
        [],
        processes,
        channels,
        managed,
        {"configurable": {}},
        1,
        10,
        for_execution=True,
    )

    assert channels[TASKS].get_calls == 1
    assert [t.input for t in tasks.values()] == [{"i": i} for i in range(5)]


def test_scratchpad_resume_lookup_and_consume() -> None:
    checkpoint = empty_checkpoint()
    specs = {TASKS: Topic(Send, accumulate=False)}
    channels, managed = channels_from_checkpoint(specs, checkpoint)
    channels[TASKS].update([Send("worker", {"i": 0}), Send("worker", {"i": 1})])
    worker = PregelNode(
        tags=[],
        triggers=[],
        channels=[],
        bound=RunnableCallable(lambda x: x),
    )
    processes = {"worker": worker}

    preview = list(
        prepare_next_tasks(
            checkpoint,
            [],
            processes,
            channels,
            managed,
            {"configurable": {}},
            1,
            10,
            for_execution=False,
        ).values()
    )
    t0_id, t1_id = preview[0].id, preview[1].id

    existing_list = ["step1"]
    pending_writes = [
        (t0_id, RESUME, "scalar_a"),
        (t0_id, RESUME, "scalar_b"),
        (t1_id, RESUME, existing_list),
        (NULL_TASK_ID, RESUME, "global_1"),
        (NULL_TASK_ID, RESUME, "global_2"),
    ]

    prepared = list(
        prepare_next_tasks(
            checkpoint,
            pending_writes,
            processes,
            channels,
            managed,
            {"configurable": {}},
            1,
            10,
            for_execution=True,
        ).values()
    )
    sp0 = prepared[0].config["configurable"][CONFIG_KEY_SCRATCHPAD]
    sp1 = prepared[1].config["configurable"][CONFIG_KEY_SCRATCHPAD]

    assert sp0.resume == ["scalar_a"]
    assert sp1.resume is existing_list
    assert sp0.get_null_resume(False) == "global_1"
    assert sp0.get_null_resume(True) == "global_1"
    assert sp1.get_null_resume(True) is None

    # Standalone _scratchpad without prebuilt resume_writes matches identically.
    pending_direct = [
        (t0_id, RESUME, "direct_a"),
        (NULL_TASK_ID, RESUME, "direct_global"),
    ]
    sp_direct = _scratchpad(None, pending_direct, t0_id, "ns", None, 1, 10)
    assert sp_direct.resume == ["direct_a"]
    assert sp_direct.get_null_resume(True) == "direct_global"
    assert sp_direct.get_null_resume(True) is None


def test_put_writes_skips_copy_for_new_tasks_and_replaces_existing() -> None:
    with SyncPregelLoop(
        None,
        stream=None,
        config={
            "configurable": {
                "thread_id": "t-put-writes",
                CONFIG_KEY_RESUMING: True,
            },
            "recursion_limit": 10,
        },
        store=None,
        cache=None,
        checkpointer=None,
        nodes={},
        specs={"a": LastValue(int)},
        input_keys=[],
        output_keys=[],
        stream_keys=[],
        trigger_to_nodes={},
        durability="async",
    ) as loop:
        loop.checkpoint_pending_writes = [("t1", "a", 1)]
        loop._pending_write_task_ids = {"t1"}
        pending_ref = loop.checkpoint_pending_writes

        # New task appends in-place without rebuilding the pending writes list.
        loop.put_writes("t2", [("a", 2)])
        assert loop.checkpoint_pending_writes is pending_ref
        assert loop.checkpoint_pending_writes == [("t1", "a", 1), ("t2", "a", 2)]

        # Rewriting either a loaded task or a newly written task replaces its writes.
        loop.put_writes("t1", [("a", 10)])
        loop.put_writes("t2", [("a", 20)])
        assert loop.checkpoint_pending_writes == [("t1", "a", 10), ("t2", "a", 20)]

        # After tick clears pending writes, a subsequent write for t1 appends in-place.
        loop.tasks = {}
        loop.after_tick()
        cleared_ref = loop.checkpoint_pending_writes
        loop.put_writes("t1", [("a", 100)])
        assert loop.checkpoint_pending_writes is cleared_ref
        assert loop.checkpoint_pending_writes == [("t1", "a", 100)]
