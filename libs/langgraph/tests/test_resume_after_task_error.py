import pytest
from langgraph.checkpoint.memory import InMemorySaver
from typing_extensions import TypedDict

from langgraph.graph import START, StateGraph
from langgraph.types import Command, interrupt


def test_failed_task_does_not_pin_stale_resume_answer() -> None:
    """A resume value read before a task raises must not answer the next resume."""
    bank_is_down = True

    class State(TypedDict, total=False):
        paid: bool

    def pay(_state: State) -> dict[str, bool]:
        approved = interrupt("Pay the deposit of 40.00?")
        if approved and bank_is_down:
            raise TimeoutError("the bank does not answer")
        return {"paid": approved}

    builder = StateGraph(State)
    builder.add_node("pay", pay)
    builder.add_edge(START, "pay")
    graph = builder.compile(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "1"}}

    graph.invoke({}, config)
    with pytest.raises(TimeoutError, match="the bank does not answer"):
        graph.invoke(Command(resume=True), config)
    assert [i.value for i in graph.get_state(config).interrupts] == [
        "Pay the deposit of 40.00?"
    ]

    bank_is_down = False
    assert graph.invoke(Command(resume=False), config) == {"paid": False}
