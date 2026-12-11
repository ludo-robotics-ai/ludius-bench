"""An operation owns and reaps its real worker before returning."""

import asyncio
import os
import time

import pytest

from ludius_agent.harness.adapters.owned import run_owned


async def test_success_closes_worker_resources_before_return(tmp_path):
    assert await run_owned(
        "tests.inbox.worker_probe:operation",
        {"directory": str(tmp_path), "delay": 0},
        deadline=time.monotonic() + 5,
    ) == {"done": True}
    assert (tmp_path / "closed").read_text() == "closed"
    with pytest.raises(ProcessLookupError):
        os.kill(int((tmp_path / "pid").read_text()), 0)


@pytest.mark.parametrize("cancel", [False, True])
async def test_startup_is_owned_even_when_deadline_or_cancellation_wins(
    tmp_path, monkeypatch, cancel
):
    original = asyncio.create_subprocess_exec
    started = asyncio.Event()
    release = asyncio.Event()
    processes = []

    async def slow_start(*args, **kwargs):
        process = await original(*args, **kwargs)
        processes.append(process)
        started.set()
        await release.wait()
        return process

    monkeypatch.setattr(asyncio, "create_subprocess_exec", slow_start)
    task = asyncio.create_task(
        run_owned(
            "tests.inbox.worker_probe:operation",
            {"directory": str(tmp_path), "delay": 10},
            deadline=time.monotonic() + 0.1,
        )
    )
    await started.wait()
    if cancel:
        task.cancel()
    await asyncio.sleep(0.15)
    assert not task.done()
    release.set()
    with pytest.raises(asyncio.CancelledError if cancel else TimeoutError):
        await task
    assert processes[0].returncode is not None
    with pytest.raises(ProcessLookupError):
        os.kill(processes[0].pid, 0)
    assert not (tmp_path / "late_result").exists()


async def test_failure_reports_location_without_exception_text(tmp_path):
    with pytest.raises(RuntimeError) as raised:
        await run_owned(
            "tests.inbox.worker_probe:operation",
            {
                "directory": str(tmp_path),
                "error": "secret-key-do-not-print",
            },
            deadline=time.monotonic() + 5,
        )
    assert "ValueError" in str(raised.value)
    assert "tests.inbox.worker_probe:operation:" in str(raised.value)
    assert "secret-key-do-not-print" not in str(raised.value)
    assert (tmp_path / "closed").read_text() == "closed"


async def test_exit_racing_termination_still_joins_and_preserves_timeout(tmp_path, monkeypatch):
    original = asyncio.create_subprocess_exec
    processes = []

    async def start(*args, **kwargs):
        process = await original(*args, **kwargs)
        processes.append(process)

        def terminate_after_exit():
            process.kill()
            raise ProcessLookupError

        monkeypatch.setattr(process, "terminate", terminate_after_exit)
        return process

    monkeypatch.setattr(asyncio, "create_subprocess_exec", start)
    with pytest.raises(TimeoutError):
        await run_owned(
            "tests.inbox.worker_probe:operation",
            {"directory": str(tmp_path), "delay": 10},
            deadline=time.monotonic() + 0.2,
        )
    assert processes[0].returncode is not None
    with pytest.raises(ProcessLookupError):
        os.kill(processes[0].pid, 0)


async def test_encoding_expiry_never_dispatches_input_and_reaps_worker(monkeypatch):
    import json
    from types import SimpleNamespace

    from ludius_agent.harness.adapters import owned

    clock = [1000.0]
    processes = []
    dispatched = []
    original_start = asyncio.create_subprocess_exec

    def encode(payload, **kwargs):
        result = json.dumps(payload, **kwargs)
        clock[0] += 6
        return result

    async def start(*args, **kwargs):
        process = await original_start(*args, **kwargs)
        processes.append(process)
        original_communicate = process.communicate

        async def communicate(input=None):
            if input is not None:
                dispatched.append(input)
            return await original_communicate(input)

        monkeypatch.setattr(process, "communicate", communicate)
        return process

    monkeypatch.setattr(owned, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(owned, "json", SimpleNamespace(dumps=encode, loads=json.loads))
    monkeypatch.setattr(asyncio, "create_subprocess_exec", start)
    with pytest.raises(TimeoutError):
        await run_owned("builtins:len", {"data": "text"}, deadline=1005.0)
    assert not dispatched
    assert processes[0].returncode is not None
    with pytest.raises(ProcessLookupError):
        os.kill(processes[0].pid, 0)
