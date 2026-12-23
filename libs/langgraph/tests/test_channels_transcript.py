import functools
from collections.abc import Callable, Sequence
from typing import Annotated, Any

import pytest
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    RemoveMessage,
    ToolMessage,
)
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import empty_checkpoint
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.types import (
    _DeltaSnapshot,
    _TranscriptRef,
    _TranscriptWrite,
)
from typing_extensions import TypedDict

from langgraph._internal._typing import MISSING
from langgraph.channels.binop import BinaryOperatorAggregate
from langgraph.channels.transcript import TranscriptChannel
from langgraph.errors import InvalidUpdateError
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import REMOVE_ALL_MESSAGES, add_messages
from langgraph.types import Overwrite

Step = Sequence[Any]

CALLS = [
    {"name": "search", "args": {}, "id": "c1"},
    {"name": "delete", "args": {}, "id": "c2"},
]


class Thread:
    """One thread in an `InMemorySaver`."""

    def __init__(self) -> None:
        self.saver = InMemorySaver()
        self.latest: RunnableConfig = {
            "configurable": {"thread_id": "t", "checkpoint_ns": ""}
        }
        self.version = 0

    def load(self, at: RunnableConfig | None = None) -> TranscriptChannel:
        saved = self.saver.get_tuple(at or self.latest)
        if saved is None:
            return TranscriptChannel(list).from_checkpoint(MISSING)
        value = saved.checkpoint["channel_values"].get("messages", MISSING)
        if isinstance(value, _TranscriptRef):
            value = self.saver.get_transcript(config=saved.config, ref=value)
        return TranscriptChannel(list).from_checkpoint(value)

    def put(
        self, ch: TranscriptChannel, changed: bool, at: RunnableConfig | None = None
    ) -> Any:
        """Put `ch` after `at`, call its `after_put`, and return what was put."""
        value, save = self.put_later(ch, changed, at)
        save()
        assert self.load().get() == ch.get()
        return value

    def put_later(
        self, ch: TranscriptChannel, changed: bool, at: RunnableConfig | None = None
    ) -> tuple[Any, Callable[[], None]]:
        """Take `ch`'s checkpoint and call its `after_put` now, as before a
        background put, and return what is put and the function that puts it.
        """
        parent = at or self.latest
        saved = self.saver.get_tuple(parent)
        versions = dict(saved.checkpoint["channel_versions"]) if saved else {}
        new_versions = {}
        if changed:
            self.version += 1
            versions["messages"] = new_versions["messages"] = self.version
        checkpoint = empty_checkpoint()
        value = ch.checkpoint()
        if value is not MISSING:
            checkpoint["channel_values"] = {"messages": value}
        checkpoint["channel_versions"] = versions
        if isinstance(value, _TranscriptWrite):
            ch.after_put(_TranscriptRef(value.transcript_id, value.head))

        def save() -> None:
            self.latest = self.saver.put(parent, checkpoint, {}, new_versions)

        return value, save

    def step(self, *updates: Step, at: RunnableConfig | None = None) -> Any:
        """Load, apply one update per superstep, and put once."""
        ch = self.load(at)
        changed = [ch.update(u) for u in updates]
        return self.put(ch, any(changed), at)

    def read(self, transcript_id: str, head: int) -> list[tuple[str, Any]]:
        transcript = self.saver.get_transcript(
            config=self.latest, ref=_TranscriptRef(transcript_id, head)
        )
        return [(e.message_id, e.value.content) for e in transcript.entries]


def h(id: str, text: str | None = None) -> HumanMessage:
    return HumanMessage(text or id, id=id)


def a(id: str, text: str | None = None, **kwargs: Any) -> AIMessage:
    return AIMessage(text or id, id=id, **kwargs)


def entries(write: _TranscriptWrite) -> list[tuple[int, str, Any]]:
    return [(e.seq, e.message_id, e.value.content) for e in write.entries]


# Each case is a list of supersteps, each superstep the writes it sends. A case
# runs as one run per superstep ("reload"), as one run that puts after every
# superstep ("sync"), or as one run that puts once at the end ("exit").
CASES: dict[str, list[list[Any]]] = {
    "append": [[[h("h0"), a("a0")]], [[h("h1")]], [a("a1")]],
    "resend unchanged": [[[h("h0"), a("a0")]], [[h("h0"), a("a0")]]],
    "edit": [[[h("h0"), a("a0"), h("h1")]], [[a("a0", "edited")]]],
    "edit then append": [[[h("h0"), a("a0")]], [[a("a0", "edited"), h("h1")]]],
    "remove middle": [[[h("h0"), a("a0"), h("h1")]], [RemoveMessage(id="a0")]],
    "remove last": [[[h("h0"), a("a0")]], [RemoveMessage(id="a0")]],
    "remove all": [
        [[h("h0"), a("a0")]],
        [[RemoveMessage(id=REMOVE_ALL_MESSAGES), h("s", "summary")]],
    ],
    "remove all to empty": [[[h("h0")]], [RemoveMessage(id=REMOVE_ALL_MESSAGES)]],
    "overwrite": [[[h("h0"), a("a0")]], [Overwrite([h("h0"), h("x")])]],
    "overwrite superset": [[[h("h0")]], [Overwrite([h("h0"), a("a0")])]],
    "overwrite then write in one step": [
        [[h("h0")]],
        [Overwrite([h("x")]), [a("ignored")]],
    ],
    "several writes in one step": [[[h("h0")], [a("a0")], [a("a0", "edited")]]],
    "edit, then edit again": [
        [[h("h0"), a("a0"), h("h1")]],
        [[h("h1", "edited")]],
        [[h("h0", "edited")]],
    ],
}


@pytest.mark.parametrize("puts", ["reload", "sync", "exit"])
@pytest.mark.parametrize("plain", [False, True], ids=["new thread", "plain list"])
@pytest.mark.parametrize("steps", CASES.values(), ids=CASES.keys())
def test_matches_add_messages(steps: list[list[Any]], plain: bool, puts: str) -> None:
    thread = Thread()
    if plain:
        thread.put(TranscriptChannel(list).from_checkpoint([]), changed=True)
    reference = BinaryOperatorAggregate(list, add_messages)
    ch = thread.load()
    changed = False
    for updates in steps:
        reference.update(updates)
        if puts == "reload":
            thread.step(updates)
            continue
        changed = ch.update(updates) or changed
        if puts == "sync":
            thread.put(ch, changed)
            changed = False
    if puts == "exit":
        thread.put(ch, changed)
    assert thread.load().get() == reference.get()
    stored = thread.saver.get_tuple(thread.latest).checkpoint["channel_values"]
    assert isinstance(stored["messages"], list if plain else _TranscriptRef)


def test_append_writes_only_the_tail() -> None:
    thread = Thread()
    first = thread.step([[h("h0"), a("a0")]])
    assert (first.base, first.head, first.parent_transcript_id) == (0, 2, None)
    assert entries(first) == [(1, "h0", "h0"), (2, "a0", "a0")]

    second = thread.step([[h("h1")]])
    assert second.transcript_id == first.transcript_id
    assert (second.base, second.head, second.parent_transcript_id) == (2, 3, None)
    assert entries(second) == [(3, "h1", "h1")]


def test_entries_carry_search_text() -> None:
    messages = [
        HumanMessage("find the invoice", id="h"),
        AIMessage(
            [{"type": "text", "text": "found it"}],
            tool_calls=[{"name": "search", "args": {"q": "x"}, "id": "c1"}],
            id="a",
        ),
        ToolMessage("raw rows", tool_call_id="c1", id="t"),
    ]

    def search_text(ch: TranscriptChannel) -> list[str | None]:
        ch.update([messages])
        return [e.search_text for e in ch.checkpoint().entries]

    assert search_text(TranscriptChannel(list)) == [
        "find the invoice",
        "found it",
        None,
    ]
    assert search_text(TranscriptChannel(list, search_text=None)) == [None] * 3
    upper = TranscriptChannel(list, search_text=lambda m: m.id.upper())
    assert search_text(upper.copy()) == ["H", "A", "T"]
    assert search_text(upper.from_checkpoint(MISSING)) == ["H", "A", "T"]


def test_equal_compares_search_text() -> None:
    pick = functools.partial(getattr, name="text")
    assert TranscriptChannel(list, search_text=pick) == TranscriptChannel(
        list, search_text=pick
    )
    assert TranscriptChannel(list, search_text=pick) != TranscriptChannel(list)
    # Re-evaluated annotations rebuild inline lambdas, so lambdas match each
    # other, but never a named function.
    assert TranscriptChannel(list, search_text=lambda m: "a") == TranscriptChannel(
        list, search_text=lambda m: "b"
    )
    assert TranscriptChannel(list, search_text=lambda m: "a") != TranscriptChannel(list)


def test_resend_unchanged_makes_a_version_but_stores_nothing() -> None:
    thread = Thread()
    first = thread.step([[h("h0"), a("a0")]])
    ch = thread.load()

    assert ch.update([[h("h0"), a("a0")]]) is True
    write = thread.put(ch, changed=True)
    assert (write.transcript_id, write.base, write.head) == (first.transcript_id, 2, 2)
    assert list(write.entries) == []


def test_edit_forks_at_the_edited_message() -> None:
    thread = Thread()
    original = thread.step([[h("h0"), a("a0"), h("h1"), a("a1")]])

    edit = thread.step([[a("a0", "edited")]])
    assert edit.transcript_id != original.transcript_id
    assert (edit.parent_transcript_id, edit.fork_seq, edit.base, edit.head) == (
        original.transcript_id,
        1,
        1,
        4,
    )
    assert entries(edit) == [(2, "a0", "edited"), (3, "h1", "h1"), (4, "a1", "a1")]
    assert thread.read(original.transcript_id, 4) == [
        ("h0", "h0"),
        ("a0", "a0"),
        ("h1", "h1"),
        ("a1", "a1"),
    ]


def test_remove_forks_and_copies_the_rest() -> None:
    thread = Thread()
    original = thread.step([[h("h0"), a("a0"), h("h1"), a("a1")]])

    remove = thread.step([RemoveMessage(id="h1")])
    assert (remove.parent_transcript_id, remove.fork_seq) == (original.transcript_id, 2)
    assert entries(remove) == [(3, "a1", "a1")]


def test_edit_before_the_first_put_rewrites_in_place() -> None:
    thread = Thread()
    ch = thread.load()
    ch.update([[h("x"), a("y")]])
    first_id = ch.checkpoint().transcript_id

    ch.update([[a("y", "edited")]])
    write = thread.put(ch, changed=True)
    assert (write.transcript_id, write.parent_transcript_id, write.base) == (
        first_id,
        None,
        0,
    )
    assert entries(write) == [(1, "x", "x"), (2, "y", "edited")]


def test_edit_of_a_message_added_in_the_same_run_does_not_fork() -> None:
    thread = Thread()
    original = thread.step([[h("h0")]])

    write = thread.step([[a("a0", "draft")]], [[a("a0", "final")]])
    assert (write.transcript_id, write.base, write.parent_transcript_id) == (
        original.transcript_id,
        1,
        None,
    )
    assert entries(write) == [(2, "a0", "final")]


def test_two_edits_in_one_run_fork_once() -> None:
    thread = Thread()
    original = thread.step([[h("h0"), a("a0"), h("h1"), a("a1")]])

    write = thread.step([[a("a0", "edited")]], [RemoveMessage(id="h1")])
    assert (write.parent_transcript_id, write.fork_seq) == (original.transcript_id, 1)
    assert entries(write) == [(2, "a0", "edited"), (3, "a1", "a1")]


def test_put_after_every_step_forks_off_the_last_put() -> None:
    thread = Thread()
    ch = thread.load()
    ch.update([[h("h0"), a("a0")]])
    first = thread.put(ch, changed=True)

    ch.update([[a("a0", "v2")]])
    second = thread.put(ch, changed=True)
    assert (second.parent_transcript_id, second.fork_seq, second.base) == (
        first.transcript_id,
        1,
        1,
    )
    assert entries(second) == [(2, "a0", "v2")]

    ch.update([[a("a0", "v3")]])
    third = thread.put(ch, changed=True)
    assert (third.parent_transcript_id, third.fork_seq) == (second.transcript_id, 1)

    ch.update([[h("h1")]])
    fourth = thread.put(ch, changed=True)
    assert (fourth.transcript_id, fourth.base, fourth.parent_transcript_id) == (
        third.transcript_id,
        2,
        None,
    )
    assert entries(fourth) == [(3, "h1", "h1")]


def test_put_once_per_run_then_fork_off_that_put() -> None:
    thread = Thread()
    first = thread.step([[h("h0"), a("a0")]])

    ch = thread.load()
    ch.update([[h("h1", "draft")]])
    ch.update([[h("h1", "final")]])
    ch.update([[a("a0", "edited")]])
    second = thread.put(ch, changed=True)
    assert (second.parent_transcript_id, second.fork_seq) == (first.transcript_id, 1)
    assert entries(second) == [(2, "a0", "edited"), (3, "h1", "final")]

    ch.update([[h("h1", "edited")]])
    third = thread.put(ch, changed=True)
    assert (third.parent_transcript_id, third.fork_seq) == (second.transcript_id, 2)
    assert entries(third) == [(3, "h1", "edited")]


@pytest.mark.parametrize(
    "wrong", [{"head": 1}, {"transcript_id": "other"}], ids=["head", "transcript id"]
)
def test_after_put_needs_the_current_pointer(wrong: dict[str, Any]) -> None:
    thread = Thread()
    thread.step([[h("h0")]])
    ch = thread.load()
    ch.update([[a("a0")]])
    current = ch.checkpoint()
    ref = _TranscriptRef(current.transcript_id, current.head)._replace(**wrong)

    with pytest.raises(ValueError, match="through 2, not at"):
        ch.after_put(ref)


def test_overwrite_forks_at_first_difference() -> None:
    thread = Thread()
    original = thread.step([[h("h0"), a("a0"), h("h1")]])

    write = thread.step([Overwrite([h("h0"), a("a0"), h("x")])])
    assert (write.parent_transcript_id, write.fork_seq) == (original.transcript_id, 2)
    assert entries(write) == [(3, "x", "x")]


def test_overwrite_with_a_superset_appends() -> None:
    thread = Thread()
    original = thread.step([[h("h0")]])

    write = thread.step([Overwrite([h("h0"), a("a0")])])
    assert (write.transcript_id, write.base) == (original.transcript_id, 1)
    assert entries(write) == [(2, "a0", "a0")]


def test_remove_all_forks_at_zero() -> None:
    thread = Thread()
    original = thread.step([[h("h0"), a("a0")]])

    write = thread.step([[RemoveMessage(id=REMOVE_ALL_MESSAGES), h("s", "summary")]])
    assert (write.parent_transcript_id, write.fork_seq, write.base) == (
        original.transcript_id,
        0,
        0,
    )
    assert entries(write) == [(1, "s", "summary")]


def test_remove_all_that_resends_a_prefix_forks_after_it() -> None:
    thread = Thread()
    original = thread.step([[h("h0"), a("a0"), h("h1"), a("a1")]])

    write = thread.step(
        [[RemoveMessage(id=REMOVE_ALL_MESSAGES), h("h0"), a("a0"), h("s", "summary")]]
    )
    assert (write.parent_transcript_id, write.fork_seq) == (original.transcript_id, 2)
    assert entries(write) == [(3, "s", "summary")]


def test_has_later_entries_forks_once_on_first_change() -> None:
    thread = Thread()
    first = thread.step([[h("h0")]])
    at_first = thread.latest
    thread.step([[a("a0")]])

    ch = thread.load(at_first)
    ch.update([[h("h0")]])
    assert ch.checkpoint().transcript_id == first.transcript_id

    ch.update([[h("x")]])
    fork_id = ch.checkpoint().transcript_id
    ch.update([[h("y")]])
    write = thread.put(ch, changed=True, at=at_first)
    assert write.transcript_id == fork_id
    assert (write.parent_transcript_id, write.fork_seq, write.base) == (
        first.transcript_id,
        1,
        1,
    )
    assert entries(write) == [(2, "x", "x"), (3, "y", "y")]
    assert thread.read(first.transcript_id, 2) == [("h0", "h0"), ("a0", "a0")]

    ch.update([[h("z")]])
    after = thread.put(ch, changed=True)
    assert (after.transcript_id, after.base, after.parent_transcript_id) == (
        fork_id,
        3,
        None,
    )


def test_has_later_entries_survive_a_put_without_changes() -> None:
    thread = Thread()
    first = thread.step([[h("h0")]])
    at_first = thread.latest
    thread.step([[a("a0")]])

    ch = thread.load(at_first)
    thread.put(ch, changed=False, at=at_first)
    ch.update([[h("x")]])
    write = thread.put(ch, changed=True)
    assert (write.parent_transcript_id, write.fork_seq) == (first.transcript_id, 1)


def test_list_changed_in_place_and_written_back_is_saved() -> None:
    thread = Thread()
    ch = thread.load()
    messages = ch.get()
    messages.append(h("h0"))
    assert ch.update([messages]) is True
    thread.put(ch, changed=True)

    ch = thread.load()
    messages = ch.get()
    messages.append(a("a0"))
    assert ch.update([messages]) is True
    assert entries(thread.put(ch, changed=True)) == [(2, "a0", "a0")]


def test_list_changed_in_place_without_a_write_is_not_saved() -> None:
    thread = Thread()
    thread.step([[h("h0")]])
    ch = thread.load()
    ch.get().append(a("a0"))

    write = ch.checkpoint()
    assert (write.base, write.head, list(write.entries)) == (1, 1, [])


def test_list_appended_in_place_is_not_persisted_by_independent_write() -> None:
    thread = Thread()
    thread.step([[h("h0")]])
    ch = thread.load()
    ch.get().append(a("draft"))

    ch.update([[a("reply")]])
    write = thread.put(ch, changed=True)
    assert [m.id for m in ch.get()] == ["h0", "reply"]
    assert entries(write) == [(2, "reply", "reply")]


def test_list_cleared_in_place_does_not_drop_messages_on_independent_write() -> None:
    thread = Thread()
    thread.step([[h("h0")]])
    ch = thread.load()
    ch.get().clear()

    ch.update([[a("reply")]])
    write = thread.put(ch, changed=True)
    assert [m.id for m in ch.get()] == ["h0", "reply"]
    assert entries(write) == [(2, "reply", "reply")]


def test_change_in_place_without_a_write_is_not_copied_into_a_fork() -> None:
    thread = Thread()
    original = thread.step([[h("h0"), a("a0"), h("h1")]])
    ch = thread.load()
    ch.get()[-1].content = "unwritten"

    ch.update([[a("a0", "edited")]])
    write = ch.checkpoint()
    assert (write.parent_transcript_id, write.fork_seq) == (original.transcript_id, 1)
    assert entries(write) == [(2, "a0", "edited"), (3, "h1", "h1")]


def test_equal_copy_written_back_then_changed_in_place_is_not_stored() -> None:
    thread = Thread()
    original = thread.step([[h("h0"), a("a0")]])
    ch = thread.load()
    resent = ch.get()[-1].model_copy(deep=True)
    ch.update([[resent]])
    resent.content = "unwritten"

    ch.update([[h("h1")]])
    write = ch.checkpoint()
    assert (write.transcript_id, write.base) == (original.transcript_id, 2)
    assert entries(write) == [(3, "h1", "h1")]


def test_write_that_undoes_an_in_place_change_restores_the_list() -> None:
    thread = Thread()
    thread.step([[h("h0"), a("a0")]])
    ch = thread.load()
    last = ch.get().pop()

    ch.update([[last]])
    assert ch.get() == [h("h0"), a("a0")]
    assert ch.checkpoint().entries == []


def test_message_edited_in_place_and_written_back_forks() -> None:
    thread = Thread()
    original = thread.step([[h("h0"), a("a0", tool_calls=CALLS)]])

    ch = thread.load()
    last = ch.get()[-1]
    last.tool_calls = last.tool_calls[:1]
    ch.update([[last, ToolMessage("rejected", tool_call_id="c2", id="t0")]])
    write = thread.put(ch, changed=True)
    assert (write.parent_transcript_id, write.fork_seq) == (original.transcript_id, 1)
    assert [e.message_id for e in write.entries] == ["a0", "t0"]
    assert [c["id"] for c in write.entries[0].value.tool_calls] == ["c1"]


@pytest.mark.parametrize(
    "write_back",
    [lambda m: m, lambda m: m.model_copy(deep=True)],
    ids=["itself", "copy"],
)
def test_message_changed_inside_a_field_and_written_back_forks(
    write_back: Callable[[AIMessage], AIMessage],
) -> None:
    thread = Thread()
    original = thread.step([[h("h0"), a("a0", tool_calls=CALLS)]])

    ch = thread.load()
    last = ch.get()[-1]
    last.tool_calls.pop()
    assert ch.update([[write_back(last)]]) is True
    write = thread.put(ch, changed=True)
    assert (write.parent_transcript_id, write.fork_seq) == (original.transcript_id, 1)
    assert [c["id"] for c in write.entries[0].value.tool_calls] == ["c1"]


class ArrayLike:
    def __eq__(self, other: object) -> bool:
        raise ValueError("The truth value of an array is ambiguous")


@pytest.mark.parametrize(
    "write_back",
    [
        lambda ch: [ch.get()],
        lambda ch: [[ch.get()[-1]]],
        lambda ch: [[ch.get()[-1].model_copy(deep=True)]],
    ],
    ids=["the list", "itself", "copy"],
)
def test_message_that_cannot_be_compared_counts_as_changed_when_written_back(
    write_back: Callable[[TranscriptChannel], Step],
) -> None:
    ch = TranscriptChannel(list).from_checkpoint(MISSING)
    tool = ToolMessage("r", tool_call_id="c1", id="t0", artifact=ArrayLike())
    ch.update([[h("h0"), tool]])
    stored = ch.checkpoint()
    ch.after_put(_TranscriptRef(stored.transcript_id, stored.head))

    assert ch.update(write_back(ch)) is True
    write = ch.checkpoint()
    assert (write.parent_transcript_id, write.fork_seq) == (stored.transcript_id, 1)
    assert [e.message_id for e in write.entries] == ["t0"]


def test_change_in_place_before_the_put_runs_is_not_stored() -> None:
    thread = Thread()
    ch = thread.load()
    ch.update([[h("h0"), a("a0")]])
    write, save = thread.put_later(ch, changed=True)

    ch.get()[-1].content = "edited"
    save()
    assert thread.read(write.transcript_id, 2) == [("h0", "h0"), ("a0", "a0")]


def test_change_in_place_before_the_put_runs_then_written_back_forks() -> None:
    thread = Thread()
    ch = thread.load()
    ch.update([[h("h0"), a("a0")]])
    first, save = thread.put_later(ch, changed=True)

    last = ch.get()[-1]
    last.content = "edited"
    assert ch.update([[last]]) is True
    save()
    second = thread.put(ch, changed=True)
    assert (second.parent_transcript_id, second.fork_seq) == (first.transcript_id, 1)
    assert entries(second) == [(2, "a0", "edited")]
    assert thread.read(first.transcript_id, 2) == [("h0", "h0"), ("a0", "a0")]


def test_copy_does_not_change_the_original() -> None:
    thread = Thread()
    thread.step([[h("h0"), a("a0", tool_calls=CALLS)]])
    ch = thread.load()
    before = ch.checkpoint()

    copy = ch.copy()
    copy.update([RemoveMessage(id="a0")])
    copy.update([[h("h1")]])
    assert ch.checkpoint() == before

    last = ch.get()[-1]
    last.tool_calls = []
    assert ch.update([[last]]) is True
    assert ch.checkpoint().fork_seq == 1


def test_copy_continues_like_the_original() -> None:
    thread = Thread()
    thread.step([[h("h0")]])
    at_first = thread.latest
    thread.step([[a("a0")]])

    def written(value: Any) -> Any:
        if isinstance(value, list):
            return value
        return (
            value.base,
            value.head,
            entries(value),
            value.parent_transcript_id,
            value.fork_seq,
        )

    for ch in (
        TranscriptChannel(list).from_checkpoint([h("h0")]),
        thread.load(at_first),
        thread.load(),
    ):
        copy = ch.copy()
        ch.update([[h("x")]])
        copy.update([[h("x")]])
        assert written(copy.checkpoint()) == written(ch.checkpoint())


def test_plain_list_thread_stays_plain() -> None:
    thread = Thread()
    thread.put(TranscriptChannel(list).from_checkpoint([h("h0")]), changed=True)

    assert thread.step([[a("a0")]]) == [h("h0"), a("a0")]
    assert thread.step([[a("a0", "edited")]]) == [h("h0"), a("a0", "edited")]
    assert thread.step([Overwrite([h("x")])]) == [h("x")]


def test_plain_list_thread_updates_like_add_messages() -> None:
    ch = TranscriptChannel(list).from_checkpoint([h("h0")])

    assert ch.update([[h("h0")]]) is True
    assert ch.update([Overwrite([HumanMessage("no id", id=None)])]) is True
    assert ch.checkpoint() == [HumanMessage("no id", id=None)]


def test_delta_channel_snapshot_loads_as_a_plain_list() -> None:
    ch = TranscriptChannel(list).from_checkpoint(_DeltaSnapshot([h("h0")]))

    ch.update([[a("a0")]])
    assert ch.checkpoint() == [h("h0"), a("a0")]


def test_message_without_id_gets_one_from_add_messages() -> None:
    ch = TranscriptChannel(list).from_checkpoint(MISSING)
    ch.update([[HumanMessage("no id", id=None), ("user", "a tuple")]])

    ids = [e.message_id for e in ch.checkpoint().entries]
    assert ids == [m.id for m in ch.get()]
    assert all(ids)


@pytest.mark.parametrize(
    "update",
    [
        [Overwrite([HumanMessage("no id", id=None)])],
        [Overwrite([h("ok"), HumanMessage("no id", id=None)])],
        [[HumanMessage("empty id", id="")]],
        [Overwrite([{"role": "user", "content": "not a message", "id": "d"}])],
    ],
    ids=["no id", "no id after the first", "empty id", "not a message"],
)
def test_message_without_id_raises(update: Step) -> None:
    ch = TranscriptChannel(list).from_checkpoint(MISSING)
    with pytest.raises(InvalidUpdateError, match="non-empty string id"):
        ch.update(update)
    assert ch.get() == []
    assert ch.checkpoint() is MISSING


def test_overwrite_with_a_non_list_raises() -> None:
    thread = Thread()
    thread.step([[h("h0")]])
    ch = thread.load()

    with pytest.raises(InvalidUpdateError, match="needs a list"):
        ch.update([Overwrite(h("x"))])
    assert ch.get() == [h("h0")]


def test_two_overwrites_in_one_step_raise() -> None:
    ch = TranscriptChannel(list).from_checkpoint(MISSING)
    with pytest.raises(InvalidUpdateError, match="one Overwrite"):
        ch.update([Overwrite([h("x")]), Overwrite([h("y")])])


def test_bare_pointer_is_refused() -> None:
    with pytest.raises(TypeError, match="get_transcript"):
        TranscriptChannel(list).from_checkpoint(_TranscriptRef("t", 0))


def test_unknown_checkpoint_value_is_refused() -> None:
    with pytest.raises(TypeError, match="cannot restore from dict"):
        TranscriptChannel(list).from_checkpoint({"messages": []})


def test_value_and_update_types_are_the_declared_type() -> None:
    ch = TranscriptChannel(list[AnyMessage])
    assert ch.ValueType == ch.UpdateType == list[AnyMessage]


def test_state_graph_exit_run_stores_its_messages_as_a_transcript() -> None:
    class State(TypedDict):
        messages: Annotated[list[AnyMessage], TranscriptChannel]

    def model(state: State) -> dict[str, Any]:
        return {"messages": [a("a0", tool_calls=CALLS)]}

    def review(state: State) -> dict[str, Any]:
        last = state["messages"][-1]
        last.tool_calls = last.tool_calls[:1]
        return {"messages": [last, ToolMessage("rejected", tool_call_id="c2")]}

    saver = InMemorySaver()
    graph = (
        StateGraph(State)
        .add_node(model)
        .add_node(review)
        .add_edge(START, "model")
        .add_conditional_edges(
            "model", lambda s: "review" if s["messages"][-1].tool_calls else END
        )
        .compile(checkpointer=saver)
    )
    config: RunnableConfig = {"configurable": {"thread_id": "1"}}
    result = graph.invoke({"messages": [("user", "hi")]}, config, durability="exit")

    saved = saver.get_tuple(config)
    ref = saved.checkpoint["channel_values"]["messages"]
    transcript = saver.get_transcript(config=saved.config, ref=ref)
    assert [e.value for e in transcript.entries] == result["messages"]
    assert [m.type for m in result["messages"]] == ["human", "ai", "tool"]
