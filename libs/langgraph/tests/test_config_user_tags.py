from langgraph._internal._config import filter_to_user_tags


def test_filter_to_user_tags_keeps_non_step_tags_with_seq_step_prefix() -> None:
    tags = ["seq:step:1", "seq:stepper", "seq:step", "user:tag", "seq:step:42"]

    assert filter_to_user_tags(tags) == ["seq:stepper", "seq:step", "user:tag"]


def test_filter_to_user_tags_returns_none_when_only_internal_steps_remain() -> None:
    assert filter_to_user_tags(["seq:step:1", "seq:step:2"]) is None
