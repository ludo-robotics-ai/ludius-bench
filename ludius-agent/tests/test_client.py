"""The serve clients against the contract double.

Every shape here mirrors what ludius's serve actually sends; the opening is
the one `emily-alone` opens with. What these pin is the contract:
routes, shapes, status codes, and that an unrecognised payload crashes rather
than being smoothed over.
"""

from __future__ import annotations

from datetime import datetime

import httpx
import pytest
from serve_double import World

from ludius_agent.environment import (
    CommandInvalid,
    CommandRefused,
    CommandResult,
    NoRenderer,
    ServeClient,
    Trigger,
    ViewNotFound,
)
from ludius_agent.environment.async_client import AsyncServeClient

OPENING = {
    "event_id": "e1",
    "time": "2026-08-24T08:00:00",
    "kind": "trigger",
    "trigger": "speech",
    "output": {"text": "Hi, I'm Emily.", "speaker": "emily"},
}

OBSERVATION = {
    "clock": {"date": "2026-08-24", "day": "mon", "time": "08:00:00"},
    "room": "living room",
    "position": [1.5, -2.0],
    "held": {"left": False, "right": True},
    "busy": ["voice"],
    "view": "/view/abc123",
}


@pytest.fixture
def world() -> World:
    world = World()
    world.opening = OPENING
    world.state.update(OBSERVATION)
    return world


async def _with_client(world: World, call):
    client = AsyncServeClient(
        "http://serve", timeout=None, transport=httpx.MockTransport(world.handle)
    )
    try:
        return await call(client)
    finally:
        await client.aclose()


async def test_the_walkthrough_types_the_wire(world: World) -> None:
    async def walk(client: AsyncServeClient) -> None:
        opening = await client.event()
        assert isinstance(opening, Trigger)
        assert opening.trigger == "speech"
        assert opening.time == datetime(2026, 8, 24, 8, 0, 0)
        assert dict(opening.output) == {"text": "Hi, I'm Emily.", "speaker": "emily"}

        assert await client.issue("say", {"text": "Nice to meet you."}) == "c1"

        observation = await client.observation()
        assert observation.at == datetime(2026, 8, 24, 8, 0, 0)
        assert observation.running == ("c1",)
        # Proprioception rides the observation: the robot's own body.
        assert observation.room == "living room"
        assert observation.position == (1.5, -2.0)
        assert dict(observation.held) == {"left": False, "right": True}
        assert observation.busy == ("voice",)
        assert observation.view_key == "abc123"

        world.events.append(world.complete("c1"))
        result = await client.advance()
        assert isinstance(result, CommandResult)
        assert (result.command_id, result.command, result.output) == ("c1", "say", "success")

        # After the calendar's last entry the week is over, and it reads as
        # None, not as an error.
        assert await client.advance() is None

    await _with_client(world, walk)


async def test_a_refusal_is_the_worlds_own_sentence(world: World) -> None:
    world.refusals["say"] = "the voice is already speaking c1"
    with pytest.raises(CommandRefused, match="voice"):
        await _with_client(world, lambda client: client.issue("say", {"text": "two at once"}))


async def test_a_malformed_command_is_not_a_refusal(world: World) -> None:
    with pytest.raises(CommandInvalid, match="teleport"):
        await _with_client(world, lambda client: client.issue("teleport", {}))


async def test_the_view_is_bytes_and_its_absences_are_distinct(world: World) -> None:
    async def look(client: AsyncServeClient):
        return await client.view((await client.observation()).view_key)

    assert await _with_client(world, look) == (world.image, "png")
    # Its own type: contract drift raises a plain KeyError from parsing,
    # and the deliberate signal must not be catchable as the bug.
    with pytest.raises(ViewNotFound, match="nobody"):
        await _with_client(world, lambda client: client.view("nobody-handed-this-out"))
    world.renderer = False
    with pytest.raises(NoRenderer, match="renderer"):
        await _with_client(world, look)


async def test_the_command_schemas_come_back_as_sent(world: World) -> None:
    assert await _with_client(world, lambda client: client.commands()) == world.schema


def test_the_log_is_opaque_bytes(world: World) -> None:
    world.log_lines = [{"record": "run", "identity": {"scenario": "scripted"}}]
    with ServeClient("http://serve", transport=httpx.MockTransport(world.handle)) as client:
        assert client.log() == b'{"record": "run", "identity": {"scenario": "scripted"}}\n'
        assert client.identity() == {"scenario": "scripted"}


async def test_an_unknown_event_kind_crashes(world: World) -> None:
    world.events.append({"event_id": "e9", "time": "2026-08-24T09:00:00", "kind": "eclipse"})
    with pytest.raises(ValueError, match="eclipse"):
        await _with_client(world, lambda client: client.advance())


def _answering(answer: httpx.Response) -> AsyncServeClient:
    return AsyncServeClient(
        "http://serve", timeout=None, transport=httpx.MockTransport(lambda request: answer)
    )


async def test_a_server_error_is_not_smoothed_over() -> None:
    broken = _answering(httpx.Response(500, json={"detail": "boom"}))
    try:
        with pytest.raises(httpx.HTTPStatusError):
            await broken.observation()
    finally:
        await broken.aclose()


@pytest.mark.parametrize(
    ("call", "answer", "match"),
    [
        ("issue", httpx.Response(200, json={"command_id": "7"}), "command ID"),
        ("issue", httpx.Response(409, json={"detail": ["busy"]}), "string detail"),
        ("view", httpx.Response(404, json={}), "string detail"),
        ("view", httpx.Response(200, content=b"GIF", headers={"content-type": "image/gif"}), "gif"),
    ],
)
async def test_a_drifted_answer_crashes(call, answer, match) -> None:
    client = _answering(answer)
    try:
        with pytest.raises(ValueError, match=match):
            await (client.issue("say", {}) if call == "issue" else client.view("k"))
    finally:
        await client.aclose()


def _history(scenes) -> list:
    answer = httpx.Response(200, json={"scenes": scenes})
    client = ServeClient("http://serve", transport=httpx.MockTransport(lambda request: answer))
    with client:
        return client.history()


def test_the_past_is_scenes_of_turns_and_stories() -> None:
    said = {"speaker": "Claire", "kind": "say", "text": "Mina is allergic to nuts."}
    story = {"kind": "story", "text": "Walter rested in the living room."}
    scenes = [{"on": "2026-10-09", "at": "12:20", "place": "living room", "turns": [said, story]}]
    assert _history(scenes) == scenes
    told = {**story, "speaker": "Walter"}
    with pytest.raises(ValueError, match="invalid history"):
        _history([{**scenes[0], "turns": [told]}])
    with pytest.raises(ValueError, match="invalid history"):
        _history([{**scenes[0], "turns": [{**said, "kind": "story"}]}])


def test_a_run_served_without_history_says_so() -> None:
    from ludius_agent.environment.wire import NoHistory

    answer = httpx.Response(409, json={"detail": "served without --history"})
    with (
        ServeClient(
            "http://serve", transport=httpx.MockTransport(lambda request: answer)
        ) as client,
        pytest.raises(NoHistory, match="--history"),
    ):
        client.history()
