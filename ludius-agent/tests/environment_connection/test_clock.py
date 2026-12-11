"""One session per surface, bounded events and one advancement owner in the real loop."""

import asyncio

import pytest
from inbox.fakes import FakePolicy

from ludius_agent import binding as b

from .clock_world import ClockWorld, at, build_clock, execution, journals


async def test_long_quiet_stretch_stays_in_the_one_session(tmp_path):
    world = ClockWorld(events=(4000,), park=at(8000))
    completed = []
    async with await build_clock(world, cutoff=9000) as env:
        with pytest.raises(RuntimeError, match="invalid session completion"):
            await env.session_completed(tmp_path / "unopened.jsonl")
        session_completed = env.session_completed

        async def record(journal_path):
            await session_completed(journal_path)
            completed.append(journal_path.name)

        env.session_completed = record
        await asyncio.wait_for(env.supervise(execution(env, tmp_path)), 2)
        assert env.exhausted
        assert env.state.at == at(8000)
    assert completed == ["session-0000.jsonl"]
    # The event at 4000 is followed by a look for more at its own instant.
    assert world.bounds == [at(9000), at(4000), at(9000)]
    (log,) = journals(tmp_path)
    assert [row["kind"] for row in log] == [
        "event",
        "decision",
        "event",
        "decision",
        "finish_session",
        "session_close",
    ]
    assert log[2]["t_world"] == at(4000).isoformat()
    assert log[4]["payload"] == {
        "cutoff": at(9000).isoformat(),
        "observed_at": at(8000).isoformat(),
    }


async def test_exhaustion_alone_stops_the_pump(tmp_path, monkeypatch):
    world = ClockWorld()
    removed = asyncio.Event()
    release = asyncio.Event()

    class PausedInbox(b.Inbox):
        async def get(self):
            record = await super().get()
            if record.kind == "finish_session":
                removed.set()
                await release.wait()
            return record

    monkeypatch.setitem(b.run.__globals__, "Inbox", PausedInbox)
    async with await build_clock(world, cutoff=2000) as env:
        task = asyncio.create_task(env.supervise(execution(env, tmp_path)))
        try:
            await asyncio.wait_for(removed.wait(), 1)
            assert world.bounds == [at(2000)]
            env._delivery_pending = False  # Leave exhaustion as the only closed gate.
            env._changed.set()
            for _ in range(5):
                await asyncio.sleep(0)
            assert world.bounds == [at(2000)]
            release.set()
            await asyncio.wait_for(task, 2)
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
    assert world.bounds == [at(2000)]


async def test_multiple_cutoff_ties_are_all_processed(tmp_path):
    world = ClockWorld(events=(1800, 3600, 3600))
    policy = FakePolicy()
    async with await build_clock(world, cutoff=3600) as env:
        await asyncio.wait_for(env.supervise(execution(env, tmp_path, policy=policy)), 2)
    assert len(policy.seen) == 4
    # Ties at the cutoff are taken one advance at a time, as before.
    assert world.bounds == [at(3600), at(1800), at(3600), at(3600), at(3600)]
    assert len(journals(tmp_path)) == 1


async def test_events_of_one_instant_reach_the_robot_in_one_turn(tmp_path):
    # Two lines the engine releases at the same instant: the robot decides once,
    # with both, instead of answering the first before it has the second.
    world = ClockWorld(events=(1800, 1800))
    policy = FakePolicy()
    async with await build_clock(world, cutoff=3600) as env:
        await asyncio.wait_for(env.supervise(execution(env, tmp_path, policy=policy)), 2)
    assert len(policy.seen) == 2
    (log,) = journals(tmp_path)
    assert [row["kind"] for row in log][:5] == ["event", "decision", "event", "event", "decision"]


async def test_running_command_remains_unfinished_at_cutoff(tmp_path):
    world = ClockWorld()
    policy = FakePolicy(b.Decision("start", calls=(b.Call("say", "say", {"text": "hi"}),)))
    async with await build_clock(world, cutoff=4000) as env:
        await asyncio.wait_for(env.supervise(execution(env, tmp_path, policy=policy)), 2)
        assert env.state.running == ("c1",)
    assert world.bounds == [at(4000)]
    assert len(policy.seen) == 1
    assert not any(r["payload"].get("kind") == "command_result" for r in journals(tmp_path)[0])


async def test_mixed_results_wake_at_same_instant_then_rest_permits_advance(tmp_path):
    world = ClockWorld()
    calls = (b.Call("say", "say", {"text": "hi"}), b.Call("other", "missing", {}))

    class Policy(FakePolicy):
        async def decide(self, messages, tools):
            assert not world.bounds
            return await super().decide(messages, tools)

    policy = Policy(b.Decision("start", calls=calls), b.Decision("rest"))
    async with await build_clock(world, cutoff=2000) as env:
        await asyncio.wait_for(env.supervise(execution(env, tmp_path, policy=policy)), 2)
    assert len(policy.seen) == 2
    assert {call[0] for call in world.calls} == {at(0).isoformat()}


async def test_model_holds_world_still(tmp_path):
    world = ClockWorld()
    active = set()

    class Policy(FakePolicy):
        async def decide(self, messages, tools):
            active.add("policy")
            await asyncio.sleep(0)
            active.remove("policy")
            return await super().decide(messages, tools)

    def check():
        assert not active

    world.check = check
    async with await build_clock(world) as env:
        await asyncio.wait_for(env.supervise(execution(env, tmp_path, policy=Policy())), 2)


async def test_cutoff_command_stops_and_new_reaction_are_drained(tmp_path):
    world = ClockWorld()
    handler = world.handle
    reaction_added = False

    async def react(request):
        nonlocal reaction_added
        response = handler(request)
        if request.url.path == "/advance" and not reaction_added:
            reaction_added = True
            world.events.append({**world.opening, "event_id": "reaction"})
        return response

    world.handle = react
    policy = FakePolicy(
        b.Decision(
            "start", calls=(b.Call("say", "say", {"text": "hi"}), b.Call("bad", "unknown", {}))
        ),
        b.Decision("stop", calls=(b.Call("stop", "stop", {"id": "c1"}),)),
        b.Decision("rest"),
    )
    async with await build_clock(world, cutoff=0) as env:
        await asyncio.wait_for(env.supervise(execution(env, tmp_path, policy=policy)), 2)
        assert not env.state.running
    assert world.bounds == [at(0)] * 4
    events = [r for r in journals(tmp_path)[0] if r["kind"] == "event"]
    assert len(events) == 4
    assert [r["payload"]["output"] for r in events[1:3]] == ["success", "failed"]
    # The stop answers at once and that answer is the wake; its completion,
    # journaled after it, wakes nobody.
    assert len(policy.seen) == 5
