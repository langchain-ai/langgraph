import pytest

from langgraph.errors import (
    GraphBubbleUp,
    GraphDrained,
    GraphInterrupt,
    NodeInterrupt,
    ParentCommand,
)


@pytest.mark.parametrize("cls", [GraphInterrupt, NodeInterrupt, ParentCommand])
def test_interrupt_errors_have_ls_run_status(cls: type) -> None:
    assert cls.ls_run_status == "interrupted"


@pytest.mark.parametrize("cls", [GraphBubbleUp, GraphDrained])
def test_other_errors_have_no_ls_run_status(cls: type) -> None:
    assert not hasattr(cls, "ls_run_status")
