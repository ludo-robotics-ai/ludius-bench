"""The words the model reads about itself and its tools, held to what they promise."""

import json

import pytest
from environment_connection.test_commands import build
from serve_double import World

from ludius_agent import binding as b
from ludius_agent.context import SYSTEM
from ludius_agent.environment.robot_tools import TOOL_SCHEMAS, TOOLS

DESCRIPTIONS = {tool.name: tool.description for tool in TOOLS}


def test_the_system_prompt_speaks_of_tools_and_leaves_room_for_the_house():
    assert SYSTEM.endswith("$ENVIRONMENT_CONTEXT")
    assert "command" not in SYSTEM.lower()
    assert "memory" not in SYSTEM.lower()


@pytest.mark.parametrize(
    "name,ending",
    [
        ("say", "Runs in the background; uses voice."),
        ("pickup", "Runs in the background; uses legs and hands."),
        ("room_device", "Runs in the background; uses no body part."),
        ("memory_fetch", "Answers at once."),
    ],
)
def test_every_tool_says_how_it_runs_and_what_it_uses(name, ending):
    assert DESCRIPTIONS[name].endswith(ending)
    assert all(
        d.endswith(("part.", "voice.", "legs.", "hands.", "once.")) for d in DESCRIPTIONS.values()
    )


def test_memory_says_when_to_look_things_up_and_how_to_ask():
    assert DESCRIPTIONS["memory_fetch"].startswith(
        "Look things up when a new person appears or a new task begins"
    )
    # The Emily week's lookups were names and objects ("Mina Emily gray towel
    # Thursday white towel") and missed the fact asked about; a question for
    # the fact ranked it third.
    assert "Ask for the fact you need as a question" in DESCRIPTIONS["memory_fetch"]
    assert "ask once more with a different question" in DESCRIPTIONS["memory_fetch"]
    # Its examples name no scenario's people or props: one rule for every
    # episode, and no hint toward any.
    for name in ("Emily", "Mina", "Theo", "Aria", "white bowl", "blue cup"):
        assert name not in DESCRIPTIONS["memory_fetch"]


def test_stop_takes_the_id_a_start_gave():
    assert TOOL_SCHEMAS["stop"]["properties"] == {"id": {"type": "string", "pattern": r"^c\d+$"}}


async def test_an_observation_names_the_weekday_and_a_stale_stop_names_its_id():
    async with await build(World()) as env:
        assert json.loads(env.observe().parts[0].text)["time"] == "Mon 2026-08-24 08:00:00"
        refused = (await env.call((b.Call("x", "stop", {"id": "c99"}),)))[0]
        assert not refused.ok
        assert json.loads(refused.content) == {"kind": "refused", "reason": "c99 is not running"}


async def test_knock_takes_nothing_and_is_issued_as_the_served_command():
    world = World()
    async with await build(world) as env:
        result = (await env.call((b.Call("k", "knock", {}),)))[0]
        assert result.ok and "ID: c1" in result.content
        assert world.calls == [("2026-08-24T08:00:00", "knock", {})]
        assert not (await env.call((b.Call("k2", "knock", {"door": "bedroom-1"}),)))[0].ok


def test_knock_says_where_to_stand_and_what_it_uses():
    assert TOOL_SCHEMAS["knock"] == {
        "type": "object",
        "properties": {},
        "additionalProperties": False,
    }
    assert "doorstep" in DESCRIPTIONS["knock"]
    assert DESCRIPTIONS["knock"].endswith("Runs in the background; uses legs and hands.")


async def test_a_stop_answers_at_once_and_its_echoes_do_not_wake_the_model(tmp_path):
    world = World()
    async with await build(world) as env:
        inbox = b.Inbox()
        env.attach(inbox)
        list(inbox.drain())
        await env.call((b.Call("v", "say", {"text": "a long line"}),))
        stopped = (await env.call((b.Call("s", "stop", {"id": "c1"}),)))[0]
        assert stopped.ok
        assert stopped.content == "Stopped c1 (say). What it held is free now."
        for _ in range(2):
            await env.ingest(await env.client.advance())
        echoes = list(inbox.drain())
        assert [r.summary for r in echoes] == ["c2 (stop): success", "c1 (say): failed"]
        assert [r.wake for r in echoes] == [False, True]


async def test_a_reason_is_what_the_model_reads_and_the_payload_keeps_both(tmp_path):
    world = World()
    async with await build(world) as env:
        inbox = b.Inbox()
        env.attach(inbox)
        list(inbox.drain())
        await env.call((b.Call("p", "pickup", {"target": "the sofa"}),))
        world.events.append({**world.complete("c1", "failed"), "reason": "not pickable"})
        await env.ingest(await env.client.advance())
        (record,) = inbox.drain()
        assert record.summary == "c1 (pickup): failed: not pickable"
        assert (record.payload["output"], record.payload["reason"]) == ("failed", "not pickable")
        await env.call((b.Call("q", "pickup", {"target": "the cup"}),))
        world.events.append({**world.complete("c2", "out_of_reach"), "reason": "not close enough"})
        await env.ingest(await env.client.advance())
        (record,) = inbox.drain()
        assert record.summary == "c2 (pickup): failed: not close enough"
        assert record.payload["output"] == "out_of_reach"


async def test_the_robots_own_stop_is_a_reason_that_does_not_wake_it(tmp_path):
    world = World()
    async with await build(world) as env:
        inbox = b.Inbox()
        env.attach(inbox)
        list(inbox.drain())
        await env.call((b.Call("v", "say", {"text": "a long line"}),))
        world.events.append({**world.complete("c1", "failed"), "reason": "stopped"})
        await env.ingest(await env.client.advance())
        (record,) = inbox.drain()
        assert (record.summary, record.wake) == ("c1 (say): failed: stopped", False)


def test_stop_is_described_as_answering_at_once():
    assert DESCRIPTIONS["stop"].endswith("Answers at once.")
