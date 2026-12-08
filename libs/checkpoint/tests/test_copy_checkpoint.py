from langgraph.checkpoint.base import Checkpoint, copy_checkpoint


def _checkpoint(updated_channels: list[str] | None) -> Checkpoint:
    return Checkpoint(
        v=1,
        ts="2026-01-01T00:00:00Z",
        id="example",
        channel_values={},
        channel_versions={},
        versions_seen={},
        updated_channels=updated_channels,
    )


def test_copy_checkpoint_owns_updated_channels() -> None:
    original = _checkpoint(["a"])

    clone = copy_checkpoint(original)
    assert clone["updated_channels"] is not None
    clone["updated_channels"].append("b")

    assert original["updated_channels"] == ["a"]
    assert clone["updated_channels"] == ["a", "b"]


def test_copy_checkpoint_preserves_missing_updated_channels() -> None:
    clone = copy_checkpoint(_checkpoint(None))

    assert clone["updated_channels"] is None
