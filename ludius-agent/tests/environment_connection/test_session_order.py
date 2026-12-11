"""Exercise the actual session's atomic call/result group with the new environment."""

import json

from serve_double import World

from ludius_agent import binding as b
from ludius_agent.context import attend_for, render_for
from ludius_agent.environment.toolset import DefaultToolset

from .test_commands import build

ATTEND = attend_for(DefaultToolset())


async def test_session_keeps_every_result_before_event_queued_during_call(tmp_path):
    inbox = b.Inbox()
    world = World()
    serve = world.handle

    async def handle(request):
        if request.url.path == "/issue":
            inbox.put(
                b.Record(
                    "event",
                    "arrived during the call",
                    payload={"display": "arrived during the call"},
                    t_world="2026-08-24T08:00:00",
                    wake=True,
                )
            )
        return serve(request)

    world.handle = handle

    class Policy:
        name = "scripted"

        async def decide(self, messages, tools):
            return b.Decision(
                "thinking",
                calls=(
                    b.Call("voice", "say", {"text": "Hello"}),
                    b.Call("absent", "stop", {"call_id": "absent"}),
                ),
            )

    class Compactor:
        threshold = 1.0
        hard_limit = 1.0

    async with await build(world) as env:
        env.attach(inbox)
        journal = b.Journal.create(tmp_path / "session.jsonl")
        session = b.Session(
            env=env,
            policy=Policy(),
            attend=ATTEND,
            render=render_for(env),
            compactor=Compactor(),
            journal=journal,
            inbox=inbox,
        )
        try:
            await session.step()
            assert [line.role for line in session.transcript] == [
                "user",
                "assistant",
                "tool",
                "tool",
            ]
            assert [line.call_id for line in session.transcript[2:]] == ["voice", "absent"]
            session.take(inbox.get_nowait())
            records = [json.loads(line) for line in journal.path.read_text().splitlines()]
            assert [record["kind"] for record in records] == [
                "event",
                "decision",
                "results",
                "event",
            ]
            assert len(records[2]["payload"]["results"]) == 2
        finally:
            journal.close()
