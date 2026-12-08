import asyncio
import sys
from unittest.mock import MagicMock

import pytest

import langgraph_cli.exec as exec_mod
from langgraph_cli.exec import subp_exec


async def test_verbose_prints_command_but_not_stdin(capsys):
    await subp_exec(
        sys.executable,
        "-c",
        "import sys; sys.stdin.read()",
        input="registry-push-token\n",
        verbose=True,
    )

    out = capsys.readouterr().out
    assert out.startswith(f"+ {sys.executable} -c"), out
    assert "registry-push-token" not in out, out


def _make_fake_proc(*, kill_on_terminate: bool) -> MagicMock:
    done = asyncio.Event()
    proc = MagicMock()
    proc.returncode = None

    stdout_reader = asyncio.StreamReader()
    stderr_reader = asyncio.StreamReader()
    proc.stdout = stdout_reader
    proc.stderr = stderr_reader

    def terminate() -> None:
        if kill_on_terminate:
            proc.returncode = -15
            stdout_reader.feed_eof()
            stderr_reader.feed_eof()
            done.set()

    def kill() -> None:
        proc.returncode = -9
        stdout_reader.feed_eof()
        stderr_reader.feed_eof()
        done.set()

    async def wait() -> int:
        await done.wait()
        return proc.returncode

    proc.terminate = MagicMock(side_effect=terminate)
    proc.kill = MagicMock(side_effect=kill)
    proc.wait = wait
    return proc


async def test_subp_exec_cancel_terminates_real_subprocess():
    started = asyncio.Event()

    def on_stdout(line: str) -> None:
        if line.strip() == "ready":
            started.set()

    task = asyncio.create_task(
        subp_exec(
            sys.executable,
            "-u",
            "-c",
            "import time; print('ready', flush=True); time.sleep(60)",
            on_stdout=on_stdout,
        )
    )
    await asyncio.wait_for(started.wait(), timeout=5.0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=5.0)


async def test_subp_exec_cancel_escalates_to_kill_on_timeout(monkeypatch):
    monkeypatch.setattr(exec_mod, "_TERMINATE_TIMEOUT", 0.05)
    proc = _make_fake_proc(kill_on_terminate=False)

    async def fake_create_subprocess_exec(*args, **kwargs):
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_create_subprocess_exec)

    task = asyncio.create_task(subp_exec("dummy"))
    await asyncio.sleep(0.02)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    proc.terminate.assert_called_once()
    proc.kill.assert_called_once()
    assert proc.returncode == -9


async def test_subp_exec_cancel_does_not_kill_if_terminate_succeeds(monkeypatch):
    monkeypatch.setattr(exec_mod, "_TERMINATE_TIMEOUT", 1.0)
    proc = _make_fake_proc(kill_on_terminate=True)

    async def fake_create_subprocess_exec(*args, **kwargs):
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_create_subprocess_exec)

    task = asyncio.create_task(subp_exec("dummy"))
    await asyncio.sleep(0.02)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    proc.terminate.assert_called_once()
    proc.kill.assert_not_called()
    assert proc.returncode == -15
