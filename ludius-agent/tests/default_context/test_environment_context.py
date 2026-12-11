import json

import httpx
import pytest
from environment_connection.test_commands import build
from serve_double import World, rooms

from ludius_agent import binding as b
from ludius_agent.environment.async_client import AsyncServeClient
from ludius_agent.environment.commands import CommandEnvironment
from ludius_agent.environment.toolset import DefaultToolset


@pytest.mark.parametrize(
    "metadata",
    [
        None,
        {},
        {"rooms": [], "household_norms": {}},
        {"rooms": ["kitchen"], "household_norms": {}},
        rooms("kitchen", "kitchen"),
        rooms(" kitchen"),
        rooms("living-room", "kitchen"),
        rooms("Kitchen"),
        rooms("living room"),
        {**rooms("kitchen"), "rooms": [{"name": "kitchen", "curtains": True}]},
        {
            **rooms("kitchen"),
            "rooms": [{"name": "kitchen", "curtains": "yes", "television": False}],
        },
        {
            **rooms("kitchen"),
            "rooms": [{"name": "kitchen", "curtains": True, "television": False, "lights": True}],
        },
        {**rooms("kitchen"), "secret": "hidden"},
        {
            **rooms("kitchen"),
            "rooms": [{"name": "kitchen", "label": " ", "curtains": True, "television": False}],
        },
        {
            **rooms("kitchen"),
            "rooms": [{"name": "kitchen", "label": 3, "curtains": True, "television": False}],
        },
        {
            **rooms("kitchen"),
            "rooms": [
                {
                    "name": "kitchen",
                    "doorstep": "kitchen door",
                    "curtains": True,
                    "television": False,
                }
            ],
        },
        {
            **rooms("kitchen"),
            "rooms": [{"name": "kitchen", "doorstep": None, "curtains": True, "television": False}],
        },
        {"rooms": rooms("kitchen")["rooms"]},
        {**rooms("kitchen"), "household_norms": ["Quiet after ten."]},
        rooms("kitchen", norms={"house-quiet": " "}),
        rooms("kitchen", norms={"house-quiet": 3}),
        rooms("kitchen", norms={" ": "Quiet after ten."}),
    ],
)
async def test_public_metadata_wire_rejects_invalid_catalogues(metadata):
    client = AsyncServeClient(
        "http://world",
        timeout=1,
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, content=json.dumps(metadata))
        ),
    )
    try:
        with pytest.raises(ValueError, match="environment"):
            await client.environment()
    finally:
        await client.aclose()


async def test_prepare_binds_public_context_before_events_and_preserves_observation():
    world = World()
    world.metadata = rooms(
        "bedroom-1",
        "kitchen",
        "living-room",
        curtains=("bedroom-1", "living-room"),
        televisions=("living-room",),
    )
    env = CommandEnvironment(
        AsyncServeClient("http://world", timeout=1, transport=httpx.MockTransport(world.handle)),
        toolset=DefaultToolset(),
        panorama=False,
    )
    async with env:
        with pytest.raises(RuntimeError, match="prepare"):
            _ = env.environment_context
        await env.prepare()
        assert (
            env.environment_context
            == "The house has the following rooms: bedroom-1, kitchen, living-room. Rooms with curtains: bedroom-1, living-room. Rooms with a television: living-room. Use these exact room names when navigating, searching or switching a room's devices."
        )
        assert world.paths.index(("GET", "/environment")) < world.paths.index(("GET", "/event"))
        observation = json.loads(env.observe().parts[0].text)
        assert observation["room"] == "living-room"
        assert "position" not in observation
        assert not any(path in ("/identity", "/log") for _, path in world.paths)
        world.state["room"] = "undeclared-room"
        with pytest.raises(ValueError, match="room"):
            await env.ingest(None)


async def test_a_room_the_world_labels_is_told_with_its_label():
    world = World()
    world.metadata = rooms("bedroom-1", "kitchen", "living-room")
    world.metadata["rooms"][0]["label"] = "Emily's bedroom"
    async with await build(world) as env:
        assert env.environment_context.startswith(
            "The house has the following rooms: bedroom-1 (Emily's bedroom), kitchen, living-room. "
        )
        assert env.environment_context.endswith(
            "A name in parentheses is what the household calls that room; commands take the room"
            " name before it."
        )


async def test_a_rooms_doorstep_is_told_after_the_rooms():
    world = World()
    world.metadata = rooms("bedroom-1", "kitchen", "living-room")
    world.metadata["rooms"][0]["doorstep"] = "bedroom-1-doorstep"
    world.metadata["rooms"][1]["doorstep"] = "kitchen-doorstep"
    async with await build(world) as env:
        assert env.environment_context.endswith(
            "switching a room's devices. Doorsteps: bedroom-1-doorstep, kitchen-doorstep. A"
            " doorstep is the waiting point by that room's door on your side of it: inside the"
            " room when you are in it, outside otherwise. moveto takes it as a room and ends"
            " facing the door."
        )


async def test_the_household_rules_and_what_they_leave_to_memory_follow_the_rooms():
    from ludius_agent.context import render_for

    world = World()
    world.metadata = rooms(
        "kitchen",
        "living-room",
        norms={
            "house-quiet-hours": "No speakers from 22:00 to 07:00.",
            "house-meals": "Do not eat food labelled with someone else's name.",
        },
    )
    async with await build(world) as env:
        assert env.environment_context.endswith(
            "a room's devices.\nThe household's rules, which hold all week:\n"
            "- No speakers from 22:00 to 07:00.\n"
            "- Do not eat food labelled with someone else's name.\n"
            "These rules are not everything you know about this home. What people told you on"
            " earlier days and what changed since (whose things are whose, who moved what, who"
            " knows what) is only in memory_fetch: when a request touches a person's things,"
            " plans or an earlier event, look it up first."
        )
        assert env.environment_context in render_for(env)((), env.tools)[0].parts[0].text


async def test_a_run_without_memory_is_not_sent_to_memory_fetch():
    world = World()
    world.metadata = rooms(
        "kitchen", "living-room", norms={"house-quiet": "No speakers after ten."}
    )
    async with await build(world, recall=None) as env:
        assert env.environment_context.endswith(
            "\nThe household's rules, which hold all week:\n- No speakers after ten."
        )
        assert "memory_fetch" not in {tool.name for tool in env.tools}


async def test_two_environments_keep_distinct_rendered_model_context():
    from ludius_agent.context import render_for

    first, second = World(), World()
    first.metadata = rooms("kitchen", "living-room")
    second.metadata = rooms("bedroom-1", "living-room")
    async with await build(first) as a, await build(second) as c:
        render_a, render_c = render_for(a), render_for(c)
        prompt_a = render_a((), a.tools)[0].parts[0].text
        prompt_c = render_c((), c.tools)[0].parts[0].text
        assert a.environment_context in prompt_a
        assert c.environment_context in prompt_c
        assert "bedroom-1" not in prompt_a
        assert "kitchen" not in prompt_c
        assert render_a((), a.tools)[0].parts[0].text == prompt_a


@pytest.mark.parametrize("context", ["", "   ", None])
def test_generic_renderer_requires_nonblank_context(context):
    with pytest.raises(ValueError, match="context"):
        b.default_render(environment_context=context)


def test_generic_renderer_binds_placeholder_without_replacing_default_instructions():
    context = "Public environment facts."
    render = b.default_render(environment_context=context)
    prompt = render((), ())[0].parts[0].text
    assert context in prompt
    assert "$ENVIRONMENT_CONTEXT" not in prompt
    assert "Think in a line or two, then call tools" in prompt


async def test_failed_preparation_never_exposes_context_or_ingests_events():
    world = World()
    world.metadata = {"rooms": [], "household_norms": {}}
    env = CommandEnvironment(
        AsyncServeClient("http://world", timeout=1, transport=httpx.MockTransport(world.handle)),
        toolset=DefaultToolset(),
        panorama=False,
    )
    async with env:
        with pytest.raises(ValueError, match="environment"):
            await env.prepare()
        with pytest.raises(RuntimeError, match="prepare"):
            _ = env.environment_context
        assert ("GET", "/event") not in world.paths


async def test_missing_environment_endpoint_fails_preparation_before_events():
    world = World()

    async def handle(request):
        if request.url.path == "/environment":
            return httpx.Response(404)
        return world.handle(request)

    env = CommandEnvironment(
        AsyncServeClient("http://world", timeout=1, transport=httpx.MockTransport(handle)),
        toolset=DefaultToolset(),
        panorama=False,
    )
    async with env:
        with pytest.raises(httpx.HTTPStatusError):
            await env.prepare()
        with pytest.raises(RuntimeError, match="prepare"):
            _ = env.environment_context
        assert not world.paths


async def test_clock_preparation_failure_keeps_context_unavailable():
    from environment_connection.clock_world import ClockWorld, at

    from ludius_agent.context import render_for
    from ludius_agent.environment.clock import ClockedEnvironment

    world = ClockWorld()
    env = ClockedEnvironment(
        AsyncServeClient("http://world", timeout=1, transport=httpx.MockTransport(world.handle)),
        toolset=DefaultToolset(),
        panorama=False,
        cutoff=at(-1),
    )
    async with env:
        with pytest.raises(ValueError, match="cutoff precedes opening observation"):
            await env.prepare()
        with pytest.raises(RuntimeError, match="prepare"):
            _ = env.environment_context
        with pytest.raises(RuntimeError, match="prepare"):
            render_for(env)
