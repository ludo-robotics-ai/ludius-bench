"""Session resource ownership and finite-run regressions."""

import asyncio
import inspect
import json

import pytest
from inbox.fakes import (
    FakeCompactor,
    FakeEnvironment,
    FakePolicy,
    event,
    one_line_each,
    one_message_each,
)

from ludius_agent.harness.inbox import Inbox
from ludius_agent.harness.journal import Journal
from ludius_agent.harness.record import Call, Decision
from ludius_agent.harness.runner import run
from ludius_agent.harness.session import Session


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def session(tmp_path, *, env=None, policy=None, compactor=None):
    env = env or FakeEnvironment()
    inbox = Inbox()
    env.attach(inbox)
    return Session(
        env,
        policy or FakePolicy(),
        one_line_each,
        one_message_each,
        compactor or FakeCompactor(fold=1),
        Journal.create(tmp_path / "session-0000.jsonl"),
        inbox,
    )


async def cancel(task):
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


def run_args(tmp_path, env):
    return dict(
        env=env,
        policy=FakePolicy(),
        attend=one_line_each,
        render=one_message_each,
        compactor=FakeCompactor(fold=1),
        run_dir=tmp_path / "run",
    )


async def test_completion_sees_closed_journal_and_balanced_work(tmp_path, monkeypatch):
    env = FakeEnvironment()
    env.quiet_when_idle = 1
    closed = []
    original_close = Journal.close

    def close(journal):
        original_close(journal)
        closed.append(journal.path)

    monkeypatch.setattr(Journal, "close", close)
    completed = []

    async def complete(path):
        assert path in closed
        assert rows(path)[-1]["kind"] == "session_close"
        assert env.background == 0
        completed.append(path)

    await run(**run_args(tmp_path, env), session_completed=complete)
    assert completed == [tmp_path / "run/session-0000.jsonl"]
    assert json.loads((tmp_path / "run/run.json").read_text())["environment"] == "fake"
    assert env.attached == 1


async def test_an_existing_run_directory_is_refused_and_kept(tmp_path):
    (tmp_path / "run").mkdir()
    (tmp_path / "run/kept").write_text("x")

    async def complete(path):
        raise AssertionError("no session runs")

    with pytest.raises(FileExistsError):
        await run(**run_args(tmp_path, FakeEnvironment()), session_completed=complete)
    assert [p.name for p in (tmp_path / "run").iterdir()] == ["kept"]


@pytest.mark.parametrize("target", ["policy", "environment"])
async def test_foreground_exception_stops_background_and_closes_journal(tmp_path, target):
    policy = FakePolicy(Decision("call", calls=(Call("a", "say", {}),), context_ratio=0.8))
    env = FakeEnvironment()
    if target == "policy":
        policy.raises = RuntimeError("foreground failed")
    else:
        env.raises = RuntimeError("foreground failed")
    s = session(tmp_path, env=env, policy=policy)
    s.inbox.put(event())
    with pytest.raises(RuntimeError, match="foreground failed"):
        await s.run()
    assert env.background == 0
    assert s.journal._file.closed
    assert not any(r["kind"] == "session_close" for r in rows(s.journal.path))


async def test_cancel_idle_has_no_pending_getter_to_steal_next_record(tmp_path):
    s = session(tmp_path)
    running = asyncio.create_task(s.run())
    await s.env.went_idle.wait()
    await cancel(running)
    sentinel = event("next session")
    s.inbox.put(sentinel)
    await asyncio.sleep(0)
    assert s.inbox.get_nowait() is sentinel
    assert not s.inbox._queue._getters
    assert s.env.idle == ["began", "ended"]
    assert s.journal._file.closed


async def test_cancelling_background_before_start_balances_notices(tmp_path):
    s = session(tmp_path)
    ran = []

    async def work():
        ran.append(True)

    coroutine = work()
    task = s.spawn(coroutine)
    assert s.env.background == 1
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    assert s.env.background == 0
    assert ran == []
    assert inspect.getcoroutinestate(coroutine) == inspect.CORO_CLOSED
    s.journal.close()


async def test_completion_wait_pairs_idle(tmp_path):
    env = FakeEnvironment()
    env.quiet_when_idle = 1
    started = asyncio.Event()
    release = asyncio.Event()

    async def complete(path):
        assert rows(path)[-1]["kind"] == "session_close"
        assert env.idle[-1] == "began"
        started.set()
        await release.wait()

    task = asyncio.create_task(run(**run_args(tmp_path, env), session_completed=complete))
    try:
        await asyncio.wait_for(started.wait(), 1)
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert env.idle[-1] == "ended"
