"""Compaction preserves legal call groups, source history and session ownership."""

import asyncio

import pytest
from inbox.fakes import FakeCompactor, FakePolicy, event, finish_session

from ludius_agent.harness.record import Call, Decision
from ludius_agent.harness.session import OrphanedCut

from .test_lifecycle import rows, session


@pytest.mark.parametrize("cut", [0, 2, 3])
async def test_compaction_rejects_empty_whole_or_orphaned_tool_cut(tmp_path, cut):
    policy = FakePolicy(Decision("call", calls=(Call("a", "say", {}),), context_ratio=0.95))
    s = session(tmp_path, policy=policy, compactor=FakeCompactor(fold=cut))
    s.inbox.put(event())
    with pytest.raises(OrphanedCut):
        await s.run()
    assert s.env.background == 0
    assert s.journal._file.closed


async def test_hard_limit_applies_summary_before_next_request_and_keeps_the_whole_transcript(
    tmp_path,
):
    compactor = FakeCompactor(fold=1)
    policy = FakePolicy(
        Decision("call", calls=(Call("a", "say", {}),), context_ratio=0.95), Decision("rest")
    )
    s = session(tmp_path, policy=policy, compactor=compactor)
    s.env.quiet_when_idle = 1
    s.inbox.put(event("original"))
    await s.run()
    assert policy.seen[1][0].parts[0].text == "… 1 lines so far"
    assert s.whole_transcript[0].parts[0].text == "heard: original"
    assert [r["kind"] for r in rows(s.journal.path)] == [
        "event",
        "decision",
        "results",
        "summary",
        "decision",
        "finish_session",
        "session_close",
    ]


async def test_summary_queued_behind_close_stays_in_its_own_journal(tmp_path):
    class Compactor(FakeCompactor):
        async def summarize(self, prefix, whole_transcript):
            s.inbox.put(finish_session())
            s.inbox.put(event("next session"))
            return await super().summarize(prefix, whole_transcript)

    s = session(
        tmp_path,
        policy=FakePolicy(Decision("rest", context_ratio=0.8)),
        compactor=Compactor(fold=1),
    )
    s.inbox.put(event())
    await s.run()
    assert [r["kind"] for r in rows(s.journal.path)][-2:] == ["summary", "session_close"]
    assert [r.summary for r in s.inbox.drain()] == ["heard: next session"]


async def test_close_joins_cancellation_cleanup_and_does_not_leak_late_summary(tmp_path):
    entered = asyncio.Event()
    cancelled = asyncio.Event()
    released = asyncio.Event()

    class Compactor(FakeCompactor):
        async def summarize(self, prefix, whole_transcript):
            entered.set()
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()
                await released.wait()

    s = session(
        tmp_path,
        policy=FakePolicy(Decision("rest", context_ratio=0.8)),
        compactor=Compactor(fold=1),
    )
    s.inbox.put(event())
    task = asyncio.create_task(s.run())
    await entered.wait()
    s.inbox.put(finish_session())
    await cancelled.wait()
    assert not task.done()
    assert s.env.background == 1
    released.set()
    await task
    assert s.env.background == 0
    assert s.inbox.empty()
