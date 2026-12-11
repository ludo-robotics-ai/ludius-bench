"""The new async seam against actual serve, including original panorama bytes."""

import asyncio
import json
from datetime import timedelta

import pytest
from inbox.responses import endpoint as endpoint
from inbox.responses import model, received

from ludius_agent import binding as b
from ludius_agent.context import attend_for
from ludius_agent.environment.async_client import AsyncServeClient
from ludius_agent.environment.commands import CommandEnvironment
from ludius_agent.environment.toolset import DefaultToolset
from ludius_agent.runner import launch, require_ludius_root

pytestmark = pytest.mark.integration

ATTEND = attend_for(DefaultToolset())


async def test_actual_doorstep_command_stops_before_closed_bedroom(tmp_path):
    (tmp_path / "serve").mkdir()
    with launch(
        "knock-debug", tmp_path / "serve", ludius_root=require_ludius_root(), no_renderer=True
    ) as serve:
        client = AsyncServeClient(serve.base_url, timeout=600)
        async with CommandEnvironment(client, toolset=DefaultToolset(), panorama=False) as env:
            await env.prepare()
            before = env.state.position
            inbox = b.Inbox()
            env.attach(inbox)
            list(inbox.drain())
            call = b.Call("doorstep-call", "moveto", {"room": "bedroom-doorstep"})
            assert (await env.call((call,)))[0].ok
            async with asyncio.timeout(600):
                for _ in range(50):
                    await env.ingest(await client.advance())
                    finished = [e for e in inbox.drain() if e.payload.get("call_id") == call.id]
                    if finished:
                        assert finished[0].payload["output"] == "success"
                        break
                else:
                    raise AssertionError("doorstep walk never completed")
            assert env.state.room == "living-room"
            assert env.state.position != before


async def test_actual_room_moveto_model_call_reaches_kitchen(tmp_path):
    (tmp_path / "serve").mkdir()
    with launch(
        "emily-alone", tmp_path / "serve", ludius_root=require_ludius_root(), no_renderer=True
    ) as serve:
        client = AsyncServeClient(serve.base_url, timeout=600)
        async with CommandEnvironment(client, toolset=DefaultToolset(), panorama=False) as env:
            await env.prepare()
            assert env.state.room == "living-room"
            before = env.state.position
            inbox = b.Inbox()
            env.attach(inbox)
            list(inbox.drain())
            call = b.Call(
                "room-call", "moveto", {"room": "kitchen", "object": None, "person": None}
            )
            assert (await env.call((call,)))[0].ok
            async with asyncio.timeout(600):
                for _ in range(50):
                    await env.ingest(await client.advance())
                    events = list(inbox.drain())
                    finished = [e for e in events if e.payload.get("call_id") == call.id]
                    if finished:
                        assert finished[0].payload["output"] == "success"
                        break
                else:
                    raise AssertionError("room moveto never completed")
            assert env.state.room == "kitchen"
            assert env.state.position != before
            observation = json.loads(env.observe().parts[0].text)
            assert observation["room"] == "kitchen"
            assert "kitchen" in env.environment_context


async def test_actual_serve_async_commands_stop_and_panorama(tmp_path):
    (tmp_path / "serve").mkdir()
    with launch("emily-alone", tmp_path / "serve", ludius_root=require_ludius_root()) as serve:
        client = AsyncServeClient(serve.base_url, timeout=600)
        async with CommandEnvironment(client, toolset=DefaultToolset()) as env:
            async with asyncio.timeout(600):
                await env.prepare()
                inbox = b.Inbox()
                env.attach(inbox)
                started = env.state.at
                assert inbox.empty()
                assert await client.event() is None
                assert await client.advance(until=started + timedelta(seconds=1)) is None
                await env.ingest(None)
                assert inbox.empty()
                await env.ingest(await client.advance())
                opening = inbox.get_nowait()
                assert opening.payload["trigger"] == "speech"
                assert opening.payload["text"] == "Hi, I'm Emily. You must be the new robot."
                assert env.state.at == started + timedelta(seconds=3.6)
                assert opening.t_world == env.state.at.isoformat()
                picture = env.observe().parts[1]
                assert picture.suffix == "png" and picture.data.startswith(b"\x89PNG\r\n\x1a\n")
                assert len(picture.data) > 100_000
                at = env.state.at
                results = await env.call(
                    (
                        b.Call("voice", "say", {"text": "Hello. I will help with that request."}),
                        b.Call("blocked", "say", {"text": "A second speech command."}),
                    )
                )
                assert [r.ok for r in results] == [True, False]
                asked = b.Line(
                    "assistant",
                    (),
                    1,
                    calls=(
                        b.Call("voice", "say", {"text": "Hello. I will help with that request."}),
                        b.Call("blocked", "say", {"text": "A second speech command."}),
                    ),
                )
                assert ATTEND(
                    (asked,), b.Record("results", "mixed", payload={"results": results}, seq=2)
                )[1]
                assert env.state.at == at
                assert json.loads(env.observe().parts[0].text)["running"] == ["c1 (say)"]
                stopped = await env.call((b.Call("stop-voice", "stop", {"id": "c1"}),))
                stopped_from = b.Line(
                    "assistant",
                    (),
                    3,
                    calls=(b.Call("stop-voice", "stop", {"id": "c1"}),),
                )
                assert stopped[0].ok
                assert ATTEND(
                    (stopped_from,),
                    b.Record("results", "stopped", payload={"results": stopped}, seq=4),
                )[1]
                for _ in range(2):
                    await env.ingest(await client.advance())
                completions = list(inbox.drain())
                assert {
                    (event.payload["call_id"], event.payload["output"]) for event in completions
                } == {("voice", "failed"), ("stop-voice", "success")}
                assert env.state.at == at
                assert env.state.running == ()
                journal = b.Journal.create(tmp_path / "session.jsonl")
                try:
                    recorded = journal.write(opening.with_observation(env.observe()))
                finally:
                    journal.close()
                assert (tmp_path / recorded.observation.parts[1].path).read_bytes() == picture.data


async def test_actual_search_model_call_stops_at_blocked_bedroom(endpoint, tmp_path):
    (tmp_path / "serve").mkdir()
    with launch(
        "knock-debug", tmp_path / "serve", ludius_root=require_ludius_root(), no_renderer=True
    ) as serve:
        client = AsyncServeClient(serve.base_url, timeout=600)
        async with CommandEnvironment(client, toolset=DefaultToolset(), panorama=False) as env:
            await env.prepare()
            assert env.state.room == "living-room"
            assert env.state.position[:2] == pytest.approx((9.64, 5.75))
            started = env.state.at
            inbox = b.Inbox()
            env.attach(inbox)
            list(inbox.drain())
            endpoint[2].put(
                (
                    200,
                    [
                        {
                            "type": "function_call",
                            "id": "fc_search",
                            "call_id": "search-call",
                            "name": "search",
                            "arguments": '{"object":"bed","room":"bedroom"}',
                        }
                    ],
                )
            )
            policy = b.ModelPolicy(tmp_path / "policy", model(endpoint))
            decision = await policy.decide(
                (b.Message("user", (b.Text("Find the bed in bedroom."),)),), env.tools
            )
            request = await received(endpoint[1])
            tool = next(t for t in request["tools"] if t["name"] == "search")
            assert tool["parameters"]["required"] == ["object", "room"]
            assert set(tool["parameters"]["properties"]) == {"object", "room"}
            assert len(decision.calls) == 1
            call = decision.calls[0]
            assert (call.id, call.tool) == ("search-call", "search")
            assert dict(call.args) == {"object": "bed", "room": "bedroom"}
            assert (await env.call(decision.calls))[0].ok
            async with asyncio.timeout(600):
                for _ in range(50):
                    await env.ingest(await client.advance())
                    finished = [e for e in inbox.drain() if e.payload.get("call_id") == call.id]
                    if finished:
                        assert finished[0].payload["output"] == "failed"
                        break
                else:
                    raise AssertionError("blocked room search never completed")
            assert (env.state.at - started).total_seconds() == 0.5
            assert env.state.room == "living-room"
            assert env.state.position[:2] == pytest.approx((9.64, 5.25))
            observation = json.loads(env.observe().parts[0].text)
            assert "search_coverage" not in observation
            assert "search_entered" not in observation
