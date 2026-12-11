"""What one pass of the loop does."""

from __future__ import annotations

import asyncio
import contextlib
import json
from pathlib import Path

import pytest
from inbox.fakes import (
    SAY,
    FakeCompactor,
    FakeEnvironment,
    FakePolicy,
    event,
    finish_session,
    one_line_each,
    one_message_each,
)

from ludius_agent.harness.inbox import Inbox
from ludius_agent.harness.journal import Journal
from ludius_agent.harness.record import Call, Decision, Record, Result
from ludius_agent.harness.session import ResultsMismatch, Session

SAYS_ONE_THING = Decision(text="…", calls=(Call("c1", "say", {}),))
# What follows a decision with calls: the model reads the results and rests.
RESTS = Decision(text="Said it. Nothing to do until the world reports.")


def session(
    tmp_path: Path, env: FakeEnvironment, policy: FakePolicy | None = None, **kw
) -> Session:
    """A session on a fresh journal, wired to a world the test drives."""
    inbox = Inbox()
    env.attach(inbox)
    return Session(
        env=env,
        policy=policy or FakePolicy(),
        attend=kw.get("attend", one_line_each),
        render=kw.get("render", one_message_each),
        compactor=kw.get("compactor", FakeCompactor()),
        journal=Journal.create(tmp_path / "session-0000.jsonl"),
        inbox=inbox,
    )


def lines(s: Session) -> list[dict]:
    return [json.loads(one) for one in s.journal.path.read_text().splitlines()]


def kinds(s: Session) -> list[str]:
    return [one["kind"] for one in lines(s)]


async def until_closed(s: Session) -> None:
    await asyncio.wait_for(s.run(), 2)


async def stop(task: asyncio.Task) -> None:
    """Kill a loop, as a signal would.

    Only the cancel is swallowed: a task that raised anything else on its way out
    is a bug, and a test that waited without looking would hide it.
    """
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task


async def test_a_session_runs_a_step_then_closes_when_the_world_goes_quiet(
    tmp_path: Path,
) -> None:
    env = FakeEnvironment()
    env.quiet_when_idle = 1  # the alarm fires once the loop is waiting
    s = session(tmp_path, env)
    env.put(event("Could you bring a soda?"))
    await until_closed(s)
    assert kinds(s) == ["event", "decision", "finish_session", "session_close"]


async def test_a_finish_that_arrives_while_the_loop_runs_is_inert(tmp_path: Path) -> None:
    env = FakeEnvironment()
    s = session(tmp_path, env)
    env.put(event())
    env.put(finish_session())  # drained by the step, before the loop is ever idle
    env.quiet_when_idle = 1
    await until_closed(s)
    assert kinds(s) == [
        "event",
        "finish_session",  # journaled where it arrived, and nothing more
        "decision",
        "finish_session",  # the one the world put when the loop actually went quiet
        "session_close",
    ]


async def test_the_decision_is_journaled_before_any_call_is_made(tmp_path: Path) -> None:
    env = FakeEnvironment()
    env.holding = asyncio.Event()
    s = session(tmp_path, env, FakePolicy(SAYS_ONE_THING, RESTS))
    env.put(event())
    running = asyncio.create_task(s.run())

    await asyncio.wait_for(env.called.wait(), 2)
    assert kinds(s) == ["event", "decision"], "the world holds the call; the line is down"

    env.holding.set()
    env.quiet_when_idle = 1
    await asyncio.wait_for(running, 2)
    assert kinds(s)[:3] == ["event", "decision", "results"]


async def test_a_step_begins_by_draining_so_one_quiet_moment_costs_one_call(
    tmp_path: Path,
) -> None:
    env = FakeEnvironment()
    policy = FakePolicy()
    policy.holding = asyncio.Event()
    s = session(tmp_path, env, policy)
    env.put(event("one"))
    running = asyncio.create_task(s.run())

    await asyncio.wait_for(policy.asked.wait(), 2)
    for word in ("two", "three", "four"):
        env.put(event(word))  # all three arrive while the model is deciding
    policy.holding.set()
    env.quiet_when_idle = 1
    await asyncio.wait_for(running, 2)

    assert len(policy.seen) == 2, "one call for the first event, one for the three together"
    assert [m.parts[0].text for m in policy.seen[1]][-3:] == [
        "heard: two",
        "heard: three",
        "heard: four",
    ]


async def test_nothing_is_taken_in_between_a_call_and_its_results(tmp_path: Path) -> None:
    env = FakeEnvironment()
    env.holding = asyncio.Event()
    s = session(tmp_path, env, FakePolicy(SAYS_ONE_THING, RESTS))
    env.put(event())
    running = asyncio.create_task(s.run())

    await asyncio.wait_for(env.called.wait(), 2)
    env.put(event("while the world is working"))
    env.holding.set()
    env.quiet_when_idle = 1
    await asyncio.wait_for(running, 2)

    assert kinds(s)[:4] == ["event", "decision", "results", "event"]


async def test_a_decisions_results_arrive_as_one_record_in_the_decisions_order(
    tmp_path: Path,
) -> None:
    env = FakeEnvironment()
    two = (Call("c1", "say", {}), Call("c2", "search", {}))
    env.answers = {"c2": Result("c2", False, "Error: no such room")}
    env.quiet_when_idle = 1
    s = session(tmp_path, env, FakePolicy(Decision(text="…", calls=two), RESTS))
    env.put(event())
    await until_closed(s)

    assert env.batches == [two], "one call, with both, in the decision's order"
    answered = next(one for one in lines(s) if one["kind"] == "results")
    assert [r["call_id"] for r in answered["payload"]["results"]] == ["c1", "c2"]
    assert answered["payload"]["results"][1]["ok"] is False


async def test_a_world_that_answers_the_wrong_calls_ends_the_session(tmp_path: Path) -> None:
    env = FakeEnvironment()
    env.answer_with = [Result("c9", True, "who asked?")]
    s = session(tmp_path, env, FakePolicy(SAYS_ONE_THING, RESTS))
    env.put(event())
    with pytest.raises(ResultsMismatch):
        await until_closed(s)
    assert kinds(s) == ["event", "decision"], "the journal ends at the decision"


async def test_a_call_that_raises_ends_the_session(tmp_path: Path) -> None:
    env = FakeEnvironment()
    env.raises = RuntimeError("the arm is on fire")
    s = session(tmp_path, env, FakePolicy(SAYS_ONE_THING, RESTS))
    env.put(event())
    with pytest.raises(RuntimeError, match="on fire"):
        await until_closed(s)


async def test_a_decide_that_raises_ends_the_session(tmp_path: Path) -> None:
    env = FakeEnvironment()
    policy = FakePolicy()
    policy.raises = RuntimeError("the provider is down")
    s = session(tmp_path, env, policy)
    env.put(event())
    with pytest.raises(RuntimeError, match="provider is down"):
        await until_closed(s)


async def test_wake_false_is_kept_but_does_not_run_the_model(tmp_path: Path) -> None:
    env = FakeEnvironment()
    env.quiet_when_idle = 1
    policy = FakePolicy()
    s = session(tmp_path, env, policy)
    env.put(event("the robot's own voice, echoed back", wake=False))
    env.put(event("a door, closing", wake=False))
    await until_closed(s)
    assert policy.seen == [], "nothing woke it"
    assert kinds(s) == ["event", "event", "finish_session", "session_close"]


async def test_results_wake_is_attends_answer(tmp_path: Path) -> None:
    def never_again(transcript, r):
        lines_out, wake = one_line_each(transcript, r)
        return lines_out, False if r.kind == "results" else wake

    env = FakeEnvironment()
    env.quiet_when_idle = 1
    policy = FakePolicy(SAYS_ONE_THING, RESTS)
    s = session(tmp_path, env, policy, attend=never_again)
    env.put(event())
    await until_closed(s)
    assert len(policy.seen) == 1, "the loop went back to waiting after the results"
    assert kinds(s)[:3] == ["event", "decision", "results"]


async def test_every_world_record_carries_the_scene_the_loop_saw(tmp_path: Path) -> None:
    env = FakeEnvironment()
    env.quiet_when_idle = 1
    s = session(tmp_path, env, FakePolicy(SAYS_ONE_THING, RESTS))
    env.put(event())
    await until_closed(s)

    scene = {one["kind"]: one.get("observation") for one in lines(s)}
    assert scene["event"]["parts"] == [{"text": "room=hall"}]
    assert scene["results"]["t"] != scene["event"]["t"], "each is the scene as it was taken in"
    assert scene["finish_session"] is None
    assert env.observed == 2, "once per world record, and never otherwise"


async def test_attend_only_appends_and_may_leave_nothing(tmp_path: Path) -> None:
    def two_for_an_event(transcript, r):
        lines_out, wake = one_line_each(transcript, r)
        return (lines_out * 2 if r.kind == "event" else ()), wake

    env = FakeEnvironment()
    env.quiet_when_idle = 1
    s = session(tmp_path, env, attend=two_for_an_event)
    env.put(event("one"))
    await until_closed(s)
    assert len(s.transcript) == 2, "two lines for the event, none for the decision"
    assert kinds(s)[:2] == ["event", "decision"], "the journal has both all the same"


async def test_the_model_is_offered_the_worlds_tools_and_no_others(tmp_path: Path) -> None:
    env = FakeEnvironment(tools=(SAY,))
    env.quiet_when_idle = 1
    policy = FakePolicy()
    s = session(tmp_path, env, policy)
    env.put(event())
    await until_closed(s)
    assert policy.seen, "the model was asked"
    assert env.tools == (SAY,), "the harness has no tool of its own to add"


async def test_an_unknown_kind_ends_the_session(tmp_path: Path) -> None:
    env = FakeEnvironment()
    s = session(tmp_path, env)
    strange = Record(kind="event", summary="a kind from the future", payload={})
    object.__setattr__(strange, "kind", "heartbeat")
    env.put(strange)
    with pytest.raises(Exception, match="heartbeat"):
        await until_closed(s)


async def test_idle_is_announced_only_when_idle_and_in_pairs(tmp_path: Path) -> None:
    env = FakeEnvironment()
    env.quiet_when_idle = 1
    s = session(tmp_path, env)
    env.put(event())  # already there: the loop is not idle for it
    await until_closed(s)
    assert env.idle.count("began") == env.idle.count("ended")
    assert env.idle[:2] == ["began", "ended"], "a wait at an empty inbox, and its end"
