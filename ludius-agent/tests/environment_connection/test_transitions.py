import json

import httpx
import pytest
from serve_double import World

from ludius_agent import binding as b
from ludius_agent.context import attend_for, render_for
from ludius_agent.environment.async_client import AsyncServeClient
from ludius_agent.environment.toolset import DefaultToolset

from .test_commands import build

ATTEND = attend_for(DefaultToolset())


def transition(ids):
    return {
        "kind": "scene_transition",
        "event_id": "transition-1",
        "time": "2026-08-24T08:00:00",
        "cancelled_command_ids": ids,
    }


async def parse(body):
    client = AsyncServeClient(
        "http://world",
        timeout=1,
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json={"event": body})),
    )
    try:
        return await client.event()
    finally:
        await client.aclose()


async def test_transition_wire_has_typed_public_cancellations():
    event = await parse(transition(["c1", "c2"]))
    assert event.cancelled_command_ids == ("c1", "c2")
    assert event.event_id == "transition-1"
    assert event.time.isoformat() == "2026-08-24T08:00:00"


@pytest.mark.parametrize(
    "change",
    [
        {"cancelled_command_ids": "c1"},
        {"cancelled_command_ids": [1]},
        {"cancelled_command_ids": ["bad"]},
        {"cancelled_command_ids": ["c1", "c1"]},
        {"event_id": ""},
        {"time": 1},
        {"episode": "private"},
    ],
)
async def test_transition_wire_rejects_bad_or_private_fields(change):
    with pytest.raises(ValueError):
        await parse(transition([]) | change)


async def test_transition_cancels_pending_calls_and_delivers_new_observation(tmp_path):
    world = World()
    async with await build(world) as env:
        context = env.environment_context
        inbox = b.Inbox()
        env.attach(inbox)
        list(inbox.drain())
        await env.call((b.Call("old-call", "say", {"text": "hello"}),))
        world.running.clear()
        world.state.update(room="kitchen", position=[3.0, 4.0], running=[], view="/view/new")
        event = await parse(transition(["c1"]))
        await env.ingest(event)
        records = list(inbox.drain())
        assert len(records) == 1
        record = records[0]
        assert record.payload["kind"] == "scene_transition"
        assert record.payload["cancelled_call_ids"] == ["old-call"]
        assert record.payload["cancelled_command_ids"] == ["c1"]
        assert record.summary == "Scene changed; cancelled: c1 (say)"
        assert "command_result" not in json.dumps(dict(record.payload))
        lines, wake = ATTEND((), record)
        assert wake
        prompt = render_for(env)(lines, env.tools)
        assert context in prompt[0].parts[0].text
        assert "c1 (say)" in str(prompt)
        observation = json.loads(env.observe().parts[0].text)
        assert observation["room"] == "kitchen"
        assert observation["running"] == []
        assert env.environment_context == context
        assert not env._commands
        await env.call((b.Call("new-call", "say", {"text": "new scene"}),))
        completion = world.complete("c2")
        world.running.clear()
        world.state["running"] = []
        await env.ingest(await parse(completion))
        completed = list(inbox.drain())
        assert len(completed) == 1
        assert completed[0].payload["call_id"] == "new-call"
        assert env.environment_context == context
        assert not env._commands
        stale = await env.call((b.Call("stop-old", "stop", {"id": "c1"}),))
        assert not stale[0].ok
        with pytest.raises(ValueError, match="more than once"):
            await env.ingest(event)


async def test_transition_rejects_unknown_pending_cancellation():
    async with await build(World()) as env:
        with pytest.raises(ValueError, match="cancelled command"):
            await env.ingest(await parse(transition(["c99"])))


async def test_transition_ingestion_rejects_duplicate_cancellations_without_mutation():
    from datetime import datetime

    from ludius_agent.environment.wire import SceneTransition

    async with await build(World()) as env:
        await env.call((b.Call("old-call", "say", {"text": "hello"}),))
        event = SceneTransition(
            "transition-1", datetime.fromisoformat("2026-08-24T08:00:00"), ("c1", "c1")
        )
        with pytest.raises(ValueError, match="cancelled command"):
            await env.ingest(event)
        assert env._commands["c1"].id == "old-call"
