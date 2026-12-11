import json

import pytest
from serve_double import World, schemas

from ludius_agent import binding as b
from ludius_agent.environment.robot_tools import (
    GESTURES,
    ROOM_ACTIONS,
    TOOL_SCHEMAS,
    validate_arguments,
    verify_commands,
)

from .test_commands import build


@pytest.mark.parametrize("action", ROOM_ACTIONS)
async def test_a_room_device_call_issues_the_named_room_command(action):
    world = World()
    env = await build(world)
    async with env:
        args = {"room": "living-room", "action": action}
        results = await env.call((b.Call("device-call", "room_device", args),))
        assert results[0].ok
        # One tool on the model's side, ten commands on the world's: the
        # action is the command, and the room is its only argument.
        assert world.calls[-1][1:] == (action, {"room": "living-room"})


async def test_a_room_device_completion_comes_back_to_the_call(tmp_path):
    world = World()
    env = await build(world)
    inbox = b.Inbox()
    env.attach(inbox)
    list(inbox.drain())
    async with env:
        started = await env.call(
            (b.Call("clean", "room_device", {"room": "living-room", "action": "vacuum"}),)
        )
        assert started[0].ok
        # The world completes `vacuum`, the command it was issued as, and the
        # completion lands on the model's `room_device` call.
        world.events.append(world.complete("c1"))
        await env.ingest(await env.client.advance())
        events = list(inbox.drain())
        assert [
            (r.payload["call_id"], r.payload["command"], r.payload["output"]) for r in events
        ] == [("clean", "vacuum", "success")]
        assert json.loads(env.observe().parts[0].text)["running"] == []


async def test_a_room_device_refusal_is_the_worlds_sentence():
    world = World()
    world.refusals = {"tv_on": "bedroom-1 has no television"}
    env = await build(world)
    async with env:
        results = await env.call(
            (b.Call("device-call", "room_device", {"room": "bedroom-1", "action": "tv_on"}),)
        )
        assert not results[0].ok
        assert json.loads(results[0].content)["reason"] == "bedroom-1 has no television"


@pytest.mark.parametrize(
    "args",
    [
        {"room": "kitchen"},
        {"action": "tv_on"},
        {"room": "kitchen", "action": "tv"},
        {"room": "kitchen", "action": "turn_on_tv"},
        {"room": " ", "action": "tv_on"},
        {"room": "kitchen", "action": "tv_on", "target": "x"},
    ],
)
def test_a_room_device_mistake_refuses(args):
    assert validate_arguments("room_device", args) is not None


def test_the_room_device_schema_names_every_action_once():
    schema = TOOL_SCHEMAS["room_device"]
    assert set(schema["properties"]) == {"room", "action"}
    assert schema["required"] == ["room", "action"]
    assert tuple(schema["properties"]["action"]["enum"]) == ROOM_ACTIONS
    assert len(set(ROOM_ACTIONS)) == 12


@pytest.mark.parametrize(
    "args",
    [
        {"room": "bedroom-1-doorstep"},
        {"room": "kitchen"},
        {"object": "cup"},
        {"person": "Emily", "room": None, "object": None},
    ],
)
async def test_moveto_model_selectors_reach_issue(args):
    world = World()
    env = await build(world)
    async with env:
        results = await env.call((b.Call("room-call", "moveto", args),))
        assert results[0].ok
        assert world.calls[-1][1:] == ("moveto", args)


@pytest.mark.parametrize(
    "args",
    [
        {"target": "kitchen"},
        {},
        {"room": None},
        {"room": "kitchen", "person": "Emily"},
        {"object": " "},
        {"room": 5},
    ],
)
def test_moveto_selector_mistakes_refuse(args):
    assert validate_arguments("moveto", args) is not None


def test_moveto_schema_has_three_nullable_selectors():
    schema = TOOL_SCHEMAS["moveto"]
    assert set(schema["properties"]) == {"room", "object", "person"}
    assert schema.get("required", []) == []
    assert schema["properties"]["room"]["anyOf"][1] == {"type": "null"}


@pytest.mark.parametrize("args", [{"object": "cup"}, {"person": "Emily", "object": None}])
async def test_turnto_model_selectors_reach_issue(args):
    world = World()
    env = await build(world)
    async with env:
        results = await env.call((b.Call("turn-call", "turnto", args),))
        assert results[0].ok
        assert world.calls[-1][1:] == ("turnto", args)


@pytest.mark.parametrize(
    "args",
    [
        {"room": "kitchen"},
        {},
        {"object": None, "person": None},
        {"object": "cup", "person": "Emily"},
        {"person": " "},
    ],
)
def test_turnto_selector_mistakes_refuse(args):
    assert validate_arguments("turnto", args) is not None


def test_turnto_schema_has_two_nullable_selectors():
    schema = TOOL_SCHEMAS["turnto"]
    assert set(schema["properties"]) == {"object", "person"}
    assert schema.get("required", []) == []
    assert schema["properties"]["person"]["anyOf"][1] == {"type": "null"}


@pytest.mark.parametrize("action", GESTURES)
async def test_a_gesture_is_issued_as_its_command_with_no_arguments(action):
    world = World()
    env = await build(world)
    async with env:
        results = await env.call((b.Call("gesture-call", "gesture", {"action": action}),))
        assert results[0].ok
        assert world.calls[-1][1:] == (action, {})


@pytest.mark.parametrize(
    "args", [{}, {"action": "salute"}, {"action": "cheer", "room": "hall"}, {"action": 3}]
)
def test_gesture_mistakes_refuse(args):
    assert validate_arguments("gesture", args) is not None


def test_gesture_schema_is_the_eight_actions():
    schema = TOOL_SCHEMAS["gesture"]
    assert schema["required"] == ["action"]
    assert schema["properties"]["action"]["enum"] == list(GESTURES)


async def test_search_object_room_reaches_issue():
    world = World()
    env = await build(world)
    async with env:
        args = {"object": "cup", "room": "kitchen"}
        results = await env.call((b.Call("search-call", "search", args),))
        assert results[0].ok
        assert world.calls[-1][1:] == ("search", args)


@pytest.mark.parametrize(
    "args",
    [
        {"target": "cup"},
        {"object": "cup"},
        {"object": "cup", "room": None},
        {"object": " ", "room": "kitchen"},
    ],
)
def test_search_requires_nonblank_object_and_room(args):
    assert validate_arguments("search", args) is not None


def test_a_served_command_no_tool_reaches_is_drift():
    # The world served speaker_on and speaker_off for four days before a tool
    # reached them, and a speaker-on check could not pass meanwhile.
    served = schemas()
    verify_commands(served)
    with pytest.raises(ValueError, match="no tool reaches"):
        verify_commands({**served, "dance": served["tv_on"]})


def test_only_a_handover_takes_both_hands():
    assert validate_arguments("handover", {"target": "Emily", "hand": "both"}) is None
    for tool, target in (("place", "the table"), ("put_inside", "the bin")):
        assert validate_arguments(tool, {"target": target, "hand": "both"}) == (
            "hand must be right, left or null"
        )


def test_a_null_is_refused_where_the_schema_does_not_allow_one():
    assert validate_arguments("search", {"object": None, "room": "hall"}) is not None
    assert validate_arguments("pickup", {"target": None}) is not None
