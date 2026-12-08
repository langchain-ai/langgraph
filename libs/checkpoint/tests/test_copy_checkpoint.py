import pytest

from langgraph.checkpoint.base import copy_checkpoint, empty_checkpoint


@pytest.mark.parametrize("channels", [[], ["a", "b"]])
def test_copy_checkpoint_updated_channels_are_independent(channels: list[str]) -> None:
    original = empty_checkpoint()
    original["updated_channels"] = channels.copy()

    cloned = copy_checkpoint(original)
    assert cloned["updated_channels"] == channels
    assert cloned["updated_channels"] is not original["updated_channels"]
    assert cloned["updated_channels"] is not None
    assert original["updated_channels"] is not None

    cloned["updated_channels"].append("clone-only")
    assert original["updated_channels"] == channels
    original["updated_channels"].append("original-only")
    assert cloned["updated_channels"] == [*channels, "clone-only"]


def test_copy_checkpoint_preserves_none_updated_channels() -> None:
    original = empty_checkpoint()
    original["updated_channels"] = None
    assert copy_checkpoint(original)["updated_channels"] is None


def test_copy_checkpoint_preserves_missing_updated_channels() -> None:
    original = empty_checkpoint()
    del original["updated_channels"]  # type: ignore[misc]
    assert copy_checkpoint(original)["updated_channels"] is None
