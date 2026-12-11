"""A failed background task interrupts every foreground phase."""

import asyncio

import pytest
from inbox.fakes import FakeCompactor, FakePolicy, event, finish_session

from ludius_agent.harness.record import Call, Decision

from .test_lifecycle import cancel, rows, run_args, session


class FailingCompactor(FakeCompactor):
    def __init__(self):
        super().__init__(fold=1)
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.before_failure = lambda: None

    async def summarize(self, prefix, whole_transcript):
        self.started.set()
        await self.release.wait()
        self.before_failure()
        raise RuntimeError("background failed")


@pytest.mark.parametrize("phase", ["idle", "policy", "environment"])
async def test_background_failure_interrupts_foreground(tmp_path, phase):
    compactor = FailingCompactor()
    policy = FakePolicy(
        Decision("rest", context_ratio=0.8), Decision("call", calls=(Call("a", "say", {}),))
    )
    s = session(tmp_path, policy=policy, compactor=compactor)
    s.inbox.put(event())
    task = asyncio.create_task(s.run())
    try:
        await compactor.started.wait()
        if phase == "policy":
            policy.asked.clear()
            policy.holding = asyncio.Event()
            s.inbox.put(event("again"))
            await policy.asked.wait()
        elif phase == "environment":
            s.env.holding = asyncio.Event()
            s.inbox.put(event("again"))
            await s.env.called.wait()
        else:
            await s.env.went_idle.wait()
        compactor.release.set()
        with pytest.raises(RuntimeError, match="background failed"):
            await asyncio.wait_for(task, 1)
        assert s.journal._file.closed
        assert s.env.background == 0
        assert not s.inbox._queue._getters
        assert "session_close" not in [r["kind"] for r in rows(s.journal.path)]
    finally:
        if not task.done():
            await cancel(task)


async def test_background_failure_and_queued_finish_never_complete_run(tmp_path):
    from inbox.fakes import FakeEnvironment

    from ludius_agent.harness.runner import run

    class Environment(FakeEnvironment):
        def attach(self, inbox):
            super().attach(inbox)
            inbox.put(event())

    compactor = FailingCompactor()
    env = Environment()
    compactor.before_failure = lambda: env.put(finish_session())
    args = run_args(tmp_path, env)
    args.update(compactor=compactor, policy=FakePolicy(Decision("rest", context_ratio=0.8)))
    completed = []

    async def complete(path):
        completed.append(path)

    task = asyncio.create_task(run(**args, session_completed=complete))
    try:
        await asyncio.wait_for(compactor.started.wait(), 1)
        compactor.release.set()
        with pytest.raises(RuntimeError, match="background failed"):
            await task
        assert completed == []
        assert env.background == 0
    finally:
        if not task.done():
            await cancel(task)


async def test_policy_cleanup_failure_is_not_swallowed_by_outer_cancellation(tmp_path):
    started = asyncio.Event()

    class Policy(FakePolicy):
        async def decide(self, messages, tools):
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                raise RuntimeError("policy cleanup failed")

    s = session(tmp_path, policy=Policy())
    s.inbox.put(event())
    task = asyncio.create_task(s.run())
    await started.wait()
    task.cancel()
    with pytest.raises(RuntimeError, match="policy cleanup failed"):
        await task
    assert s.journal._file.closed
    assert not s.inbox._queue._getters


async def test_secondary_failure_is_reported_without_replacing_primary(tmp_path):
    from inbox.fakes import FakeEnvironment

    class Environment(FakeEnvironment):
        ended = 0

        def background_ended(self):
            self.ended += 1
            super().background_ended()
            raise ValueError("ended notice failed")

    compactor = FailingCompactor()
    s = session(
        tmp_path,
        env=Environment(),
        compactor=compactor,
        policy=FakePolicy(Decision("rest", context_ratio=0.8)),
    )
    s.inbox.put(event())
    task = asyncio.create_task(s.run())
    await compactor.started.wait()
    compactor.release.set()
    with pytest.raises(RuntimeError, match="background failed") as failed:
        await task
    assert any(
        "ValueError: ended notice failed" in note for note in getattr(failed.value, "__notes__", ())
    )
    assert s.journal._file.closed
    assert s.env.background == 0
    assert s.env.ended == 1


async def test_failure_checks_and_done_callbacks_report_each_failure_once(tmp_path):
    s = session(tmp_path)
    errors = (RuntimeError("first task failed"), RuntimeError("second task failed"))

    async def fail(error):
        raise error

    tasks = [s.spawn(fail(error)) for error in errors]
    # Run both tasks, then inspect them before their queued done callbacks run.
    await asyncio.sleep(0)
    assert all(task.done() for task in tasks)
    assert s.env.background == 0
    assert s._background.tasks == set(tasks)

    with pytest.raises(RuntimeError) as failed:
        await s.run()

    assert any(failed.value is error for error in errors)
    secondary = next(error for error in errors if error is not failed.value)
    assert len(failed.value.__notes__) == 1
    assert str(secondary) in failed.value.__notes__[0]
    assert s.env.background == 0
    assert s.journal._file.closed


async def test_distinct_failures_with_identical_tracebacks_are_all_reported(tmp_path):
    s = session(tmp_path)
    errors = tuple(RuntimeError("same task failure") for _ in range(3))

    async def fail(error):
        raise error

    tasks = [s.spawn(fail(error)) for error in errors]
    await asyncio.sleep(0)
    assert all(task.done() for task in tasks)
    assert s.env.background == 0
    assert s._background.tasks == set(tasks)

    with pytest.raises(RuntimeError, match="same task failure") as failed:
        await s.run()

    assert any(failed.value is error for error in errors)
    assert len(failed.value.__notes__) == 2
    assert all("RuntimeError: same task failure" in note for note in failed.value.__notes__)
    assert s.env.background == 0
    assert s.journal._file.closed


async def test_each_overlapping_work_ends_before_its_waiting_consumer_resumes(tmp_path):
    s = session(tmp_path)
    release = [asyncio.Event(), asyncio.Event()]

    async def publish(n):
        await release[n].wait()
        s.inbox.put(event(f"completion {n}", wake=False))

    async def consume(expected):
        record = await s.wait()
        assert s.env.background == expected
        return record

    tasks = [s.spawn(publish(n)) for n in range(2)]
    try:
        assert s.env.background == 2
        for n in range(2):
            consumer = asyncio.create_task(consume(1 - n))
            await s.env.went_idle.wait()
            release[n].set()
            record = await consumer
            assert record.summary == f"heard: completion {n}"
            assert s.env.background == 1 - n
        await asyncio.gather(*tasks)
        await s._background.stop()
        assert s.env.background == 0
        assert s.env.idle == ["began", "ended"] * 2
    finally:
        await s._background.stop()
        s.journal.close()


@pytest.mark.parametrize("before_start", [False, True])
async def test_cancellation_pairs_one_end_even_when_end_notice_raises(tmp_path, before_start):
    import inspect

    from inbox.fakes import FakeEnvironment

    class Environment(FakeEnvironment):
        ended = 0

        def background_ended(self):
            self.ended += 1
            super().background_ended()
            raise ValueError("ended notice failed")

    s = session(tmp_path, env=Environment())
    started = asyncio.Event()

    async def work():
        started.set()
        await asyncio.Event().wait()

    coroutine = work()
    task = s.spawn(coroutine)
    if not before_start:
        await started.wait()
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    with pytest.raises(ValueError, match="ended notice failed"):
        await s._background.stop()
    assert s.env.background == 0
    assert s.env.ended == 1
    assert inspect.getcoroutinestate(coroutine) == inspect.CORO_CLOSED
    assert not s._background.tasks
    s.journal.close()
