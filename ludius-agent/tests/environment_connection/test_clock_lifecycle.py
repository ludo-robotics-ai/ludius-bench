"""Adversarial schedules and failure ownership with actual generic sessions."""

import asyncio

import pytest
from inbox.fakes import FakeCompactor, FakePolicy

from ludius_agent import binding as b

from .clock_world import ClockWorld, at, build_clock, execution, journals


async def test_delivery_removed_from_inbox_still_blocks_next_advance(tmp_path, monkeypatch):
    world = ClockWorld(events=(1, 4500))
    removed = asyncio.Event()
    release = asyncio.Event()
    original = b.Inbox

    class PausedInbox(original):
        async def get(self):
            record = await super().get()
            if record.kind == "event":
                assert self.empty()
                removed.set()
                await release.wait()
            return record

    monkeypatch.setitem(b.run.__globals__, "Inbox", PausedInbox)
    async with await build_clock(world, cutoff=5000) as env:
        task = asyncio.create_task(env.supervise(execution(env, tmp_path)))
        try:
            await asyncio.wait_for(removed.wait(), 1)
            before = list(world.bounds)
            env._changed.set()  # Force evaluation in get's empty-before-idle_ended window.
            for _ in range(5):
                await asyncio.sleep(0)
            assert world.bounds == before
            release.set()
            await asyncio.wait_for(task, 2)
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


async def test_compaction_completion_removed_before_idle_end_blocks_advance(tmp_path, monkeypatch):
    world = ClockWorld()
    started = asyncio.Event()
    removed = asyncio.Event()
    release = asyncio.Event()

    class Compactor(FakeCompactor):
        async def summarize(self, prefix, whole_transcript):
            started.set()
            await asyncio.sleep(0)
            assert not world.bounds
            return await super().summarize(prefix, whole_transcript)

    class PausedInbox(b.Inbox):
        async def get(self):
            record = await super().get()
            if record.kind == "summary":
                assert self.empty()
                removed.set()
                await release.wait()
            return record

    monkeypatch.setitem(b.run.__globals__, "Inbox", PausedInbox)
    policy = FakePolicy(b.Decision("rest", context_ratio=0.8))
    async with await build_clock(world) as env:
        task = asyncio.create_task(
            env.supervise(execution(env, tmp_path, policy=policy, compactor=Compactor(fold=1)))
        )
        try:
            await asyncio.wait_for(removed.wait(), 1)
            assert started.is_set()
            for _ in range(5):
                await asyncio.sleep(0)
            assert env._background == 0
            assert not world.bounds
            release.set()
            await asyncio.wait_for(task, 2)
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


@pytest.mark.parametrize("failure", ["pump", "policy"])
async def test_failure_reaches_supervisor_and_joins_peer(tmp_path, failure):
    world = ClockWorld()
    policy = FakePolicy()
    if failure == "pump":

        def fail():
            raise RuntimeError("HTTP advance failed")

        world.check = fail
    else:
        policy.raises = RuntimeError("policy failed")
    async with await build_clock(world) as env:
        with pytest.raises(RuntimeError, match="failed"):
            await asyncio.wait_for(env.supervise(execution(env, tmp_path, policy=policy)), 2)
        assert not env._idle
        assert env._background == 0
        assert not [
            t for t in asyncio.all_tasks() if t.get_name() in ("ludius-advance", "ludius-harness")
        ]
    assert journals(tmp_path)[0][-1]["kind"] != "session_close"


async def test_cancellation_joins_pending_http_and_harness(tmp_path):
    world = ClockWorld()
    started = asyncio.Event()
    stopped = asyncio.Event()
    handler = world.handle

    async def held(request):
        if request.url.path == "/advance":
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                stopped.set()
        return handler(request)

    world.handle = held
    async with await build_clock(world) as env:
        task = asyncio.create_task(env.supervise(execution(env, tmp_path)))
        await asyncio.wait_for(started.wait(), 1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert stopped.is_set()
        assert not env._idle
        assert env._background == 0


async def test_normal_finite_harness_return_stops_pump(tmp_path):
    world = ClockWorld()
    stopped = asyncio.Event()
    async with await build_clock(world) as env:

        async def finite():
            stopped.set()

        await env.supervise(finite())
        assert stopped.is_set()
        assert not world.bounds
        with pytest.raises(RuntimeError, match="fresh"):
            await env.supervise(finite())


async def test_invalid_notices_fail(tmp_path):
    world = ClockWorld()
    async with await build_clock(world) as env:
        for notice in (env.idle_began, env.idle_ended, env.background_ended, env.background_began):
            with pytest.raises(RuntimeError):
                notice()
        await asyncio.wait_for(env.supervise(execution(env, tmp_path)), 2)
    assert world.bounds == [at(5000)]


async def test_supervisor_reports_peer_cleanup_failure_together_with_pump_failure(
    tmp_path, monkeypatch
):
    world = ClockWorld()
    started = asyncio.Event()

    class Policy(FakePolicy):
        async def decide(self, messages, tools):
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                raise ValueError("policy cleanup failed")

    async with await build_clock(world) as env:

        async def failed_pump():
            await started.wait()
            raise RuntimeError("pump failed")

        monkeypatch.setattr(env, "_pump", failed_pump)
        with pytest.raises(BaseExceptionGroup) as caught:
            await env.supervise(execution(env, tmp_path, policy=Policy()))
        assert {str(error) for error in caught.value.exceptions} == {
            "pump failed",
            "policy cleanup failed",
        }


async def test_ordinary_inbox_consumed_summary_does_not_leave_delivery_pending(tmp_path):
    world = ClockWorld()
    policy = FakePolicy(b.Decision("rest", context_ratio=0.8))
    async with await build_clock(world) as env:
        await asyncio.wait_for(
            env.supervise(execution(env, tmp_path, policy=policy, compactor=FakeCompactor(fold=1))),
            1,
        )
        assert env.exhausted
    assert world.bounds == [at(5000)]
    assert [row["kind"] for row in journals(tmp_path)[0]] == [
        "event",
        "decision",
        "summary",
        "finish_session",
        "session_close",
    ]
