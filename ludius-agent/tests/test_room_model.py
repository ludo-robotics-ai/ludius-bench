"""A native Responses room call retains nullable siblings through issue."""

import pytest
from environment_connection.test_commands import build
from inbox.responses import endpoint as endpoint
from inbox.responses import model, received
from serve_double import World

from ludius_agent import binding as b


@pytest.mark.parametrize("room", ["kitchen", "bedroom-1-doorstep"])
async def test_room_tool_materialization_model_call_and_wire_issue(endpoint, tmp_path, room):
    native = [
        {
            "type": "function_call",
            "id": "fc_room",
            "call_id": "room-native",
            "name": "moveto",
            "arguments": '{"object":null,"person":null,"room":"' + room + '"}',
        }
    ]
    endpoint[2].put((200, native))
    world = World()
    env = await build(world)
    policy = b.ModelPolicy(tmp_path, model(endpoint))
    async with env:
        decision = await policy.decide((b.Message("user", (b.Text("Go to kitchen"),)),), env.tools)
        request = await received(endpoint[1])
        tool = next(t for t in request["tools"] if t["name"] == "moveto")
        assert tool["parameters"].get("required", []) == []
        assert set(tool["parameters"]["properties"]) == {"object", "person", "room"}
        assert tool["parameters"]["properties"]["object"]["anyOf"][1] == {"type": "null"}
        assert dict(decision.calls[0].args) == {"object": None, "person": None, "room": room}
        assert (await env.call(decision.calls))[0].ok
        assert world.calls[-1][1:] == ("moveto", dict(decision.calls[0].args))


async def test_search_model_materialization_and_wire_issue(endpoint, tmp_path):
    endpoint[2].put(
        (
            200,
            [
                {
                    "type": "function_call",
                    "id": "fc_search",
                    "call_id": "search-native",
                    "name": "search",
                    "arguments": '{"object":"cup","room":"kitchen"}',
                }
            ],
        )
    )
    world = World()
    env = await build(world)
    policy = b.ModelPolicy(tmp_path, model(endpoint))
    async with env:
        decision = await policy.decide(
            (b.Message("user", (b.Text("Find the cup in kitchen"),)),), env.tools
        )
        request = await received(endpoint[1])
        tool = next(t for t in request["tools"] if t["name"] == "search")
        assert tool["parameters"]["required"] == ["object", "room"]
        assert set(tool["parameters"]["properties"]) == {"object", "room"}
        assert (await env.call(decision.calls))[0].ok
        assert world.calls[-1][1:] == ("search", {"object": "cup", "room": "kitchen"})
