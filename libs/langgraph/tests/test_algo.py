from langgraph._internal._constants import PULL, PUSH
from langgraph.channels.ephemeral_value import EphemeralValue
from langgraph.pregel._algo import (
    PregelTaskWrites,
    apply_writes,
    prepare_next_tasks,
    task_path_str,
)
from langgraph.pregel._checkpoint import channels_from_checkpoint, empty_checkpoint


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


def test_apply_writes_without_next_version_tracks_updated_channels() -> None:
    # get_next_version=None is how state snapshots replay finished task writes;
    # the written channel must count as updated so the "no writes this step"
    # pass doesn't clear it, while checkpoint versions stay untouched.
    checkpoint = empty_checkpoint()
    channels = {"x": EphemeralValue(int).from_checkpoint(None)}
    channels["x"].key = "x"

    updated = apply_writes(
        checkpoint,
        channels,
        [PregelTaskWrites(("node",), "node", [("x", 7)], ["trigger"])],
        None,
        {},
    )

    assert updated == {"x"}
    assert channels["x"].get() == 7
    assert checkpoint["channel_versions"] == {}


def test_apply_writes_without_next_version_still_clears_unwritten_channels() -> None:
    checkpoint = empty_checkpoint()
    channels = {
        "x": EphemeralValue(int).from_checkpoint(None),
        "y": EphemeralValue(int).from_checkpoint(3),
    }
    for key, chan in channels.items():
        chan.key = key

    updated = apply_writes(
        checkpoint,
        channels,
        [PregelTaskWrites(("node",), "node", [("x", 7)], ["trigger"])],
        None,
        {},
    )

    # y was cleared, and an unavailable channel can't trigger anything
    assert updated == {"x"}
    assert channels["x"].get() == 7
    assert not channels["y"].is_available()
    assert checkpoint["channel_versions"] == {}
