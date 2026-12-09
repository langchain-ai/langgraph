from __future__ import annotations

from typing import Annotated
from uuid import UUID

import pytest
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    AnyMessage,
    HumanMessage,
    RemoveMessage,
)
from langgraph.checkpoint.memory import InMemorySaver
from typing_extensions import TypedDict

from langgraph._internal._typing import MISSING
from langgraph.channels.binop import BinaryOperatorAggregate
from langgraph.channels.delta import DeltaChannel
from langgraph.constants import END, START
from langgraph.errors import InvalidUpdateError
from langgraph.graph import MessagesState, StateGraph, add_messages
from langgraph.graph.message import REMOVE_ALL_MESSAGES, _messages_delta_reducer
from langgraph.types import Overwrite


def _make_msgs(n: int, prefix: str = "id") -> list[HumanMessage]:
    return [HumanMessage(content=f"msg {i}", id=f"{prefix}-{i}") for i in range(n)]


def test_standalone_add_messages_small_right_on_large_left() -> None:
    left = _make_msgs(40)
    left[5] = HumanMessage(content="no-id-5", id=None)

    res_empty = add_messages(left, [])
    assert res_empty is not left
    assert len(res_empty) == 40
    assert isinstance(left[5].id, str) and UUID(left[5].id, version=4)

    res_one = add_messages(left, [AIMessage(content="reply", id="r1")])
    assert len(res_one) == 41
    assert res_one[-1] == AIMessage(content="reply", id="r1")

    res_upd = add_messages(left, [HumanMessage(content="updated", id="id-10")])
    assert len(res_upd) == 40
    assert res_upd[10].content == "updated"

    res_two = add_messages(
        left,
        [
            RemoveMessage(id="id-3"),
            HumanMessage(content="edited-20", id="id-20"),
            AIMessage(content="new-a", id="na"),
            AIMessage(content="new-a-v2", id="na"),
        ],
    )
    assert len(res_two) == 40
    assert all(m.id != "id-3" for m in res_two)
    assert any(m.id == "id-20" and m.content == "edited-20" for m in res_two)
    assert res_two[-1] == AIMessage(content="new-a-v2", id="na")


def test_standalone_add_messages_duplicate_ids_in_large_left() -> None:
    left = _make_msgs(20)
    left.append(HumanMessage(content="dup-0", id="id-0"))

    updated = add_messages(left, [HumanMessage(content="upd", id="id-0")])
    assert len(updated) == 21
    assert updated[0].content == "msg 0"
    assert updated[-1].content == "upd"

    removed = add_messages(left, [RemoveMessage(id="id-0")])
    assert len(removed) == 19
    assert all(m.id != "id-0" for m in removed)


def test_standalone_delta_reducer_small_writes_on_large_state() -> None:
    state = _make_msgs(40)
    assert _messages_delta_reducer(state, []) == state
    assert _messages_delta_reducer(state, [[]]) == state

    res_one = _messages_delta_reducer(state, [[AIMessage(content="r", id="r1")]])
    assert len(res_one) == 41
    assert res_one[-1].id == "r1"

    res_upd = _messages_delta_reducer(
        state, [[HumanMessage(content="upd", id="id-12")]]
    )
    assert len(res_upd) == 40
    assert res_upd[12].content == "upd"

    res_multi = _messages_delta_reducer(
        state,
        [
            [RemoveMessage(id="id-2")],
            [HumanMessage(content="no-id", id=None)],
            [HumanMessage(content="upd-15", id="id-15")],
        ],
    )
    assert len(res_multi) == 40
    assert all(m.id != "id-2" for m in res_multi)
    assert res_multi[-1].id is None
    assert any(m.id == "id-15" and m.content == "upd-15" for m in res_multi)


def test_binop_indexed_in_place_list_mutations() -> None:
    ch = BinaryOperatorAggregate(list, add_messages)
    ch.update([_make_msgs(5)])
    assert ch._idx is not None and ch._idx.index is not None

    msgs = ch.get()
    msgs.append(HumanMessage(content="injected", id="inj"))
    ch.update([[HumanMessage(content="inj-v2", id="inj")]])
    assert len(ch.get()) == 6
    assert ch.get()[-1] == HumanMessage(content="inj-v2", id="inj")

    msgs = ch.get()
    msgs[0] = HumanMessage(content="replaced", id="rep-0")
    ch.update([[RemoveMessage(id="rep-0")]])
    assert len(ch.get()) == 5
    assert all(m.id != "rep-0" for m in ch.get())

    msgs = ch.get()
    msgs[0] = {"role": "user", "content": "raw"}
    msgs[1] = HumanMessage(content="missing-id", id=None)
    ch.update([[AIMessage(content="tail", id="tail")]])
    assert isinstance(ch.get()[0], HumanMessage)
    assert ch.get()[0].content == "raw"
    assert ch.get()[0].id is not None
    assert ch.get()[1].id is not None

    msgs = ch.get()
    id0, id1 = msgs[0].id, msgs[1].id
    msgs[0], msgs[1] = msgs[1], msgs[0]
    ch.update([[HumanMessage(content="updated-id0", id=id0)]])
    assert ch.get()[1].content == "updated-id0"
    assert ch.get()[0].id == id1

    ch.get().pop()
    ch.update([[AIMessage(content="after-pop", id="ap")]])
    assert ch.get()[-1].id == "ap"
    ch.get().clear()
    ch.update([[AIMessage(content="fresh", id="f1")]])
    assert ch.get() == [AIMessage(content="fresh", id="f1")]

    ch.value = [HumanMessage(content="ext", id="ext-1")]
    ch.update([[HumanMessage(content="ext-v2", id="ext-1")]])
    assert ch.get() == [HumanMessage(content="ext-v2", id="ext-1")]


def test_binop_indexed_in_place_message_id_mutation() -> None:
    ch = BinaryOperatorAggregate(list, add_messages)
    ch.update([[HumanMessage(content="a", id="1"), HumanMessage(content="b", id="2")]])

    ch.get()[0].id = "mutated"
    ch.update([[HumanMessage(content="new-1", id="1")]])
    assert [m.id for m in ch.get()] == ["mutated", "2", "1"]

    ch.get()[1].id = "mutated-2"
    with pytest.raises(ValueError, match="Attempting to delete a message"):
        ch.update([[RemoveMessage(id="2")]])

    ch.get()[0].id = "mutated-again"
    ch.update([[RemoveMessage(id="mutated-again")]])
    assert [m.id for m in ch.get()] == ["mutated-2", "1"]

    last = ch.get()[-1]
    last.id = "9"
    ch.update([[last]])
    assert [m.id for m in ch.get()] == ["mutated-2", "9"]

    last = ch.get()[-1]
    last.id = None
    ch.update([[last]])
    assert len(ch.get()) == 2
    assert isinstance(ch.get()[-1].id, str) and UUID(ch.get()[-1].id, version=4)


def test_delta_indexed_in_place_mutations() -> None:
    ch = DeltaChannel(_messages_delta_reducer, list).from_checkpoint(MISSING)
    ch.update([_make_msgs(5)])
    assert ch._idx is not None and ch._idx.index is not None

    ch.get().append(HumanMessage(content="inj", id="inj"))
    ch.update([[HumanMessage(content="inj-v2", id="inj")]])
    assert len(ch.get()) == 6
    assert ch.get()[-1].content == "inj-v2"

    ch.get()[0] = HumanMessage(content="rep", id="rep-0")
    ch.update([[RemoveMessage(id="rep-0")]])
    assert len(ch.get()) == 5
    assert all(m.id != "rep-0" for m in ch.get())

    id0, id1 = ch.get()[0].id, ch.get()[1].id
    ch.get()[0], ch.get()[1] = ch.get()[1], ch.get()[0]
    ch.update([[HumanMessage(content="upd-id0", id=id0)]])
    assert ch.get()[1].content == "upd-id0"
    assert ch.get()[0].id == id1

    ch.get()[0].id = "mut-delta"
    ch.update([[HumanMessage(content="re-add", id=id1)]])
    assert ch.get()[0].id == "mut-delta"
    assert ch.get()[-1].id == id1

    ch.get()[0].id = "mut-delta-rm"
    ch.update([[RemoveMessage(id="mut-delta-rm")]])
    assert all(m.id != "mut-delta-rm" for m in ch.get())

    last = ch.get()[-1]
    last.id = "re-id-delta"
    before_len = len(ch.get())
    ch.update([[last]])
    assert len(ch.get()) == before_len
    assert ch.get()[-1].id == "re-id-delta"


def test_binop_indexed_duplicate_ids_and_removals() -> None:
    dups = [
        HumanMessage(content="first", id="1"),
        HumanMessage(content="second", id="1"),
        HumanMessage(content="other", id="2"),
    ]
    ch = BinaryOperatorAggregate(list, add_messages).from_checkpoint(dups)
    ch.update([[HumanMessage(content="second-upd", id="1")]])
    assert [m.content for m in ch.get()] == ["first", "second-upd", "other"]
    ch.update([[RemoveMessage(id="1")]])
    assert ch.get() == [HumanMessage(content="other", id="2")]

    ch.update(
        [
            [
                RemoveMessage(id="2"),
                HumanMessage(content="replaced-in-place", id="2"),
                HumanMessage(content="new", id="3"),
                RemoveMessage(id="3"),
                HumanMessage(content="after", id="4"),
            ]
        ]
    )
    assert [(m.id, m.content) for m in ch.get()] == [
        ("2", "replaced-in-place"),
        ("4", "after"),
    ]

    ch.update([[HumanMessage(content="five", id="5")]])
    ch.update([[RemoveMessage(id="5")]])
    assert [m.id for m in ch.get()] == ["2", "4"]
    ch.update([[RemoveMessage(id="2")]])
    assert [m.id for m in ch.get()] == ["4"]
    ch.update([[HumanMessage(content="four-upd", id="4")]])
    assert ch.get() == [HumanMessage(content="four-upd", id="4")]
    ch.update([[RemoveMessage(id="4")]])
    assert ch.get() == []
    ch.update([[HumanMessage(content="reborn", id="6")]])
    assert ch.get() == [HumanMessage(content="reborn", id="6")]


def test_binop_indexed_multi_write_superstep_semantics() -> None:
    ch = BinaryOperatorAggregate(list, add_messages)
    ch.update([[HumanMessage(content="a", id="1"), HumanMessage(content="b", id="2")]])

    ch.update([[RemoveMessage(id="1")], [HumanMessage(content="a-end", id="1")]])
    assert [(m.id, m.content) for m in ch.get()] == [("2", "b"), ("1", "a-end")]

    with pytest.raises(ValueError, match="Attempting to delete a message"):
        ch.update([[RemoveMessage(id="2")], [RemoveMessage(id="2")]])
    assert [m.id for m in ch.get()] == ["1"]
    ch.update([[HumanMessage(content="c", id="3")]])
    assert [m.id for m in ch.get()] == ["1", "3"]

    before = ch.get()
    with pytest.raises(ValueError, match="Attempting to delete a message"):
        ch.update([[RemoveMessage(id="does-not-exist")]])
    assert ch.get() == before
    ch.update([[HumanMessage(content="d", id="4")]])
    assert [m.id for m in ch.get()] == ["1", "3", "4"]


def test_binop_indexed_remove_all_and_overwrite() -> None:
    ch = BinaryOperatorAggregate(list, add_messages)
    ch.update([_make_msgs(5)])

    ch.update(
        [
            [HumanMessage(content="dropped", id="d1")],
            [
                RemoveMessage(id=REMOVE_ALL_MESSAGES),
                HumanMessage(content="kept", id="k1"),
            ],
            [AIMessage(content="after", id="k2")],
        ]
    )
    assert [(m.id, m.content) for m in ch.get()] == [("k1", "kept"), ("k2", "after")]

    ch.update([[RemoveMessage(id=REMOVE_ALL_MESSAGES)]])
    assert ch.get() == []
    ch.update([[HumanMessage(content="fresh", id="f1")]])
    assert [m.id for m in ch.get()] == ["f1"]

    ch.update([Overwrite(HumanMessage(content="solo", id="s1"))])
    ch.update([[AIMessage(content="reply", id="s2")]])
    assert [m.id for m in ch.get()] == ["s1", "s2"]

    with pytest.raises(ValueError, match="Attempting to delete a message"):
        ch.update([[RemoveMessage(id="nope")], Overwrite([HumanMessage("x", id="x")])])
    ch.update(
        [
            [AIMessage(content="ok", id="s3")],
            Overwrite([HumanMessage(content="ow", id="ow1")]),
        ]
    )
    assert [m.id for m in ch.get()] == ["ow1"]

    ch.update(
        [
            Overwrite([HumanMessage(content="ow2", id="ow2")]),
            [AIMessage(content="ignored", id="ign")],
        ]
    )
    assert [m.id for m in ch.get()] == ["ow2"]

    with pytest.raises(InvalidUpdateError):
        ch.update([Overwrite([]), Overwrite([])])


def test_binop_and_delta_copy_isolation_and_checkpoint_purity() -> None:
    for make_ch in (
        lambda: BinaryOperatorAggregate(list, add_messages),
        lambda: DeltaChannel(_messages_delta_reducer, list).from_checkpoint(MISSING),
    ):
        ch = make_ch()
        ch.update([_make_msgs(10)])

        cc = ch.copy()
        cc.update([[AIMessage(content="from-copy", id="c1")]])
        assert len(cc.get()) == 11
        assert len(ch.get()) == 10

        ch.update([[AIMessage(content="from-orig", id="o1")]])
        assert [m.id for m in ch.get()][-1] == "o1"
        assert [m.id for m in cc.get()][-1] == "c1"

        cc2 = ch.copy()
        ch.update([[AIMessage(content="orig-2", id="o2")]])
        cc2.update([[RemoveMessage(id="id-3"), AIMessage(content="copy-2", id="c2")]])
        assert any(m.id == "id-3" for m in ch.get())
        assert all(m.id != "id-3" for m in cc2.get())
        assert cc2.get()[-1].id == "c2"

        cc2.update([[AIMessage(content="copy-3", id="c3")]])
        cc2.update([[HumanMessage(content="copy-2-upd", id="c2")]])
        assert any(m.id == "c2" and m.content == "copy-2-upd" for m in cc2.get())
        assert cc2.get()[-1].id == "c3"

        if isinstance(ch, BinaryOperatorAggregate):
            cp = ch.checkpoint()
            assert type(cp) is list
            cp_len = len(cp)
            restored = BinaryOperatorAggregate(list, add_messages).from_checkpoint(cp)
            restored.update([[AIMessage(content="after-restore", id="ar")]])
            assert len(cp) == cp_len
            assert len(restored.get()) == cp_len + 1


def test_delta_indexed_replay_writes_and_none_ids_and_dups() -> None:
    spec = DeltaChannel(_messages_delta_reducer, list)
    ch = spec.from_checkpoint(MISSING)
    ch.replay_writes(
        [
            ("t0", "messages", [HumanMessage(content="a", id="1")]),
            ("t1", "messages", [HumanMessage(content="no-id", id=None)]),
            ("t2", "messages", [AIMessage(content="b", id="2")]),
        ]
    )
    assert ch._idx is not None and ch._idx.index == {"1": 0, "2": 2}

    ch.update([[RemoveMessage(id="1"), AIMessage(content="b-upd", id="2")]])
    assert [(m.id, m.content) for m in ch.get()] == [(None, "no-id"), ("2", "b-upd")]
    assert ch._idx.index == {"2": 1}

    seed = [
        HumanMessage(content="d1", id="dup"),
        HumanMessage(content="d2", id="dup"),
    ]
    ch_dup = spec.from_checkpoint(seed)
    ch_dup.update([[RemoveMessage(id="dup")]])
    assert [(m.id, m.content) for m in ch_dup.get()] == [("dup", "d1")]
    ch_dup.update([[RemoveMessage(id="dup")]])
    assert ch_dup.get() == []


def test_binop_indexed_empty_writes_empty_id_chunks_and_partials() -> None:
    for op in (add_messages, add_messages(), add_messages(format=None)):
        ch = BinaryOperatorAggregate(list, op)
        assert ch._idx is not None
        assert ch.update([]) is False
        ch.update([[HumanMessage(content="empty-id", id="")]])
        prev = ch.get()
        assert ch.update([[]]) is True
        assert ch.get() == prev
        assert ch.get() is not prev
        ch.update([[HumanMessage(content="empty-id-v2", id="")]])
        assert ch.get() == [HumanMessage(content="empty-id-v2", id="")]
        ch.update([[AIMessageChunk(content="chunk", id="c1")]])
        assert type(ch.get()[-1]) is AIMessage

    ch_oai = BinaryOperatorAggregate(list, add_messages(format="langchain-openai"))
    assert ch_oai._idx is None
    ch_oai.update([[HumanMessage(content="hi", id="1")]])
    ch_oai.update([[AIMessage(content="hello", id="2")]])
    assert [m.content for m in ch_oai.get()] == ["hi", "hello"]

    ch_bad = BinaryOperatorAggregate(list, add_messages(format="invalid"))
    assert ch_bad._idx is None
    with pytest.raises(ValueError, match="Unrecognized format="):
        ch_bad.update([[HumanMessage(content="hi", id="1")]])


def test_stategraph_end_to_end_parallel_writes_and_conditional_edges() -> None:
    class DeltaMessagesState(TypedDict):
        messages: Annotated[list[AnyMessage], DeltaChannel(_messages_delta_reducer)]

    for schema in (MessagesState, DeltaMessagesState):
        step = {"n": 0}

        def fanout_a(state: dict) -> dict:
            n = step["n"]
            return {"messages": [AIMessage(content=f"a-{n}", id=f"a-{n}")]}

        def fanout_b(state: dict) -> dict:
            n = step["n"]
            return {"messages": [AIMessage(content=f"b-{n}", id=f"b-{n}")]}

        def join(state: dict) -> dict:
            n = step["n"]
            step["n"] += 1
            return {"messages": [HumanMessage(content=f"a-{n}-upd", id=f"a-{n}")]}

        def route(state: dict) -> list[str] | str:
            return ["fanout_a", "fanout_b"] if step["n"] < 5 else END

        builder = StateGraph(schema)
        builder.add_node("fanout_a", fanout_a)
        builder.add_node("fanout_b", fanout_b)
        builder.add_node("join", join)
        builder.add_edge(START, "fanout_a")
        builder.add_edge(START, "fanout_b")
        builder.add_edge(["fanout_a", "fanout_b"], "join")
        builder.add_conditional_edges("join", route)

        saver = InMemorySaver()
        graph = builder.compile(checkpointer=saver)
        res = graph.invoke(
            {"messages": _make_msgs(25)},
            {"configurable": {"thread_id": "t1"}, "recursion_limit": 50},
        )
        assert len(res["messages"]) == 35
        for n in range(5):
            assert any(
                m.id == f"a-{n}" and m.content == f"a-{n}-upd" for m in res["messages"]
            )
            assert any(m.id == f"b-{n}" for m in res["messages"])


def test_stategraph_in_place_mutation_in_node() -> None:
    def mutator(state: MessagesState) -> dict:
        state["messages"][0] = HumanMessage(content="mutated-0", id="mut-0")
        return {"messages": [AIMessage(content="reply", id="r1")]}

    def cleaner(state: MessagesState) -> dict:
        return {"messages": [RemoveMessage(id="mut-0")]}

    builder = StateGraph(MessagesState)
    builder.add_node("mutator", mutator)
    builder.add_node("cleaner", cleaner)
    builder.add_edge(START, "mutator")
    builder.add_edge("mutator", "cleaner")
    builder.add_edge("cleaner", END)

    graph = builder.compile()
    res = graph.invoke({"messages": _make_msgs(3)})
    assert [m.id for m in res["messages"]] == ["id-1", "id-2", "r1"]
