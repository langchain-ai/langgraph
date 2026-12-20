import asyncio
import concurrent.futures
import threading
import weakref
from functools import partial

import pytest
from langchain_core.runnables import RunnableLambda

from langgraph.errors import GraphInterrupt
from langgraph.pregel._executor import AsyncBackgroundExecutor
from langgraph.pregel._runner import FuturesDict, PregelRunner, _should_stop_others
from langgraph.types import Interrupt, PregelExecutableTask


def _on_done(task: object, exc: BaseException | None) -> None:
    pass


def _futures(handled_exception_ids: set[int]) -> FuturesDict:
    return FuturesDict(
        event=threading.Event(),
        callback=weakref.ref(_on_done),
        should_stop=partial(
            _should_stop_others, handled_exception_ids=handled_exception_ids
        ),
        future_type=concurrent.futures.Future,
    )


def test_failed_task_wakes_waiter_before_others_finish() -> None:
    futures = _futures(set())
    ok, bad, pending = (concurrent.futures.Future() for _ in range(3))
    for fut in (ok, bad, pending):
        futures[fut] = object()

    ok.set_result(None)
    assert not futures.event.is_set()

    bad.set_exception(ValueError("boom"))
    assert futures.event.is_set()


def test_handled_failure_waits_for_all_tasks() -> None:
    handled: set[int] = set()
    futures = _futures(handled)
    bad, pending = (concurrent.futures.Future() for _ in range(2))
    for fut in (bad, pending):
        futures[fut] = object()

    exc = ValueError("handled by an error handler")
    handled.add(id(exc))
    bad.set_exception(exc)
    assert not futures.event.is_set()

    pending.set_result(None)
    assert futures.event.is_set()


def _make_task(name: str, fn: object, task_id: str) -> PregelExecutableTask:
    return PregelExecutableTask(
        name=name,
        input=None,
        proc=RunnableLambda(fn),  # type: ignore[arg-type]
        writes=[],
        config={},
        triggers=(),
        retry_policy=(),
        cache_key=None,
        id=task_id,
        path=(),
        writers=(),
        subgraphs=(),
    )


@pytest.mark.anyio
async def test_atick_timeout_yields_cancels_and_raises_timed_out() -> None:
    task_cancelled = False

    async def slow(_: object) -> int:
        nonlocal task_cancelled
        try:
            await asyncio.sleep(1.0)
            return 1
        except asyncio.CancelledError:
            task_cancelled = True
            raise

    waiters: list[asyncio.Future[None]] = []

    def get_waiter() -> asyncio.Future[None]:
        fut: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        waiters.append(fut)
        return fut

    def put_writes(*_args: object, **_kwargs: object) -> None:
        pass

    async def schedule_task(*_args: object, **_kwargs: object) -> None:
        return None

    yields = 0
    async with AsyncBackgroundExecutor({}) as submit:
        runner = PregelRunner(
            submit=weakref.ref(submit), put_writes=weakref.ref(put_writes)
        )
        task = _make_task("slow", slow, "tid1")
        with pytest.raises(TimeoutError, match="Timed out"):
            async for _ in runner.atick(
                [task],
                reraise=True,
                timeout=0.03,
                retry_policy=(),
                get_waiter=get_waiter,
                schedule_task=schedule_task,
            ):
                yields += 1

        # Waiter and slow task must be cancelled before leaving the executor
        assert waiters and all(w.cancelled() for w in waiters)
        await asyncio.sleep(0)
        assert task_cancelled

    # Initial yield + post-wait yield before _panic_or_proceed (matches sync tick)
    assert yields == 2


@pytest.mark.anyio
async def test_atick_timeout_cancels_plain_future_and_raises_timed_out() -> None:
    created: list[asyncio.Future[object]] = []

    def fake_submit(*_args: object, **_kwargs: object) -> asyncio.Future[object]:
        fut: asyncio.Future[object] = asyncio.get_running_loop().create_future()
        created.append(fut)
        return fut

    def put_writes(*_args: object, **_kwargs: object) -> None:
        pass

    async def schedule_task(*_args: object, **_kwargs: object) -> None:
        return None

    async def slow(_: object) -> int:
        return 1

    runner = PregelRunner(
        submit=weakref.ref(fake_submit), put_writes=weakref.ref(put_writes)
    )
    task = _make_task("slow", slow, "tid-plain")
    with pytest.raises(TimeoutError, match="Timed out"):
        async for _ in runner.atick(
            [task],
            reraise=True,
            timeout=0.03,
            retry_policy=(),
            schedule_task=schedule_task,
        ):
            pass

    assert len(created) == 1
    assert created[0].cancelled()
    await asyncio.sleep(0)


@pytest.mark.anyio
async def test_atick_timeout_surfaces_interrupt_via_panic_or_proceed() -> None:
    async def interrupting(_: object) -> None:
        raise GraphInterrupt((Interrupt(value="pause"),))

    async def slow(_: object) -> int:
        await asyncio.sleep(1.0)
        return 1

    def put_writes(*_args: object, **_kwargs: object) -> None:
        pass

    async def schedule_task(*_args: object, **_kwargs: object) -> None:
        return None

    async with AsyncBackgroundExecutor({}) as submit:
        runner = PregelRunner(
            submit=weakref.ref(submit), put_writes=weakref.ref(put_writes)
        )
        t_int = _make_task("interrupting", interrupting, "tid-int")
        t_slow = _make_task("slow", slow, "tid-slow")
        with pytest.raises(GraphInterrupt):
            async for _ in runner.atick(
                [t_int, t_slow],
                reraise=True,
                timeout=0.05,
                retry_policy=(),
                schedule_task=schedule_task,
            ):
                pass
