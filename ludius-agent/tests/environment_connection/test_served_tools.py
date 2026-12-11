"""The served-tools switch: the benchmark's commands and answers, as it serves them."""

import json

from serve_double import World

from ludius_agent import binding as b
from ludius_agent.context import attend_for
from ludius_agent.environment.toolset import ServedToolset

from .test_commands import build

ATTEND = attend_for(ServedToolset())


async def test_the_tools_are_the_served_commands_and_memory_fetch_only_with_memory():
    world = World()
    world.schema["say"] |= {"title": "Say", "description": "The robot says it."}
    async with await build(world, toolset=ServedToolset()) as env:
        assert [tool.name for tool in env.tools] == [*world.schema, "memory_fetch"]
        say = env.tools[0]
        assert (say.description, "description" in say.schema, "title" in say.schema) == (
            "The robot says it.",
            False,
            False,
        )
        assert dict(say.schema["properties"]) == world.schema["say"]["properties"]
    async with await build(world, toolset=ServedToolset(), recall=None) as env:
        assert [tool.name for tool in env.tools] == list(world.schema)


async def test_a_served_command_goes_out_unchanged_and_answers_in_json(tmp_path):
    world = World()
    inbox = b.Inbox()
    async with await build(world, toolset=ServedToolset()) as env:
        env.attach(inbox)
        list(inbox.drain())
        calls = (
            b.Call("curtains", "open_curtains", {"room": "living-room"}),
            b.Call("device", "room_device", {"room": "living-room", "action": "tv_on"}),
        )
        started = await env.call(calls)
        assert world.calls[-1][1:] == ("open_curtains", {"room": "living-room"})
        assert (started[0].ok, json.loads(started[0].content)) == (True, {"command_id": "c1"})
        assert json.loads(started[1].content)["reason"] == "unknown tool 'room_device'"
        # Starting a served command leaves nothing to read until it ends.
        decision = b.Line("assistant", (), 1, calls=calls[:1])
        answered = b.Record("results", "started", payload={"results": started[:1]}, seq=2)
        assert not ATTEND((decision,), answered)[1]

        world.events.append(world.complete("c1", "failed") | {"reason": "blocked"})
        await env.ingest(await env.client.advance())
        (event,) = inbox.drain()
        assert json.loads(event.payload["display"]) == {
            "kind": "command_result",
            "command_id": "c1",
            "command": "open_curtains",
            "output": "failed",
            "reason": "blocked",
        }


async def test_a_served_stop_takes_the_worlds_argument_and_refusal():
    world = World()
    async with await build(world, toolset=ServedToolset()) as env:
        await env.call((b.Call("s", "say", {"text": "Hello"}),))
        stopped, absent = await env.call(
            (
                b.Call("stop", "stop", {"command_id": "c1"}),
                b.Call("again", "stop", {"command_id": "c9"}),
            )
        )
        assert json.loads(stopped.content) == {"command_id": "c2"}
        assert (absent.ok, json.loads(absent.content)["reason"]) == (
            False,
            "target is not stoppable",
        )
