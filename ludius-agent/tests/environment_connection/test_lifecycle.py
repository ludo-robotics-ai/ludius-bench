import asyncio
import json

import httpx
import pytest
from serve_double import World

from ludius_agent import binding as b
from ludius_agent.environment.async_client import AsyncServeClient
from ludius_agent.environment.commands import CommandEnvironment
from ludius_agent.environment.toolset import DefaultToolset

from .test_commands import build


async def test_close_cancels_inflight_issue_and_joins_request_cleanup():
    world = World()
    entered, released = asyncio.Event(), asyncio.Event()

    async def handle(request):
        if request.url.path == "/issue":
            entered.set()
            try:
                await asyncio.Event().wait()
            finally:
                released.set()
        return world.handle(request)

    client = AsyncServeClient("http://world", timeout=None, transport=httpx.MockTransport(handle))
    env = CommandEnvironment(client, toolset=DefaultToolset(), panorama=False)
    await env.prepare()
    task = asyncio.create_task(env.call((b.Call("one", "say", {"text": "hello"}),)))
    await entered.wait()
    await env.aclose()
    assert task.cancelled() and released.is_set()
    with pytest.raises(RuntimeError, match="closed"):
        await client.observation()


async def test_uncertain_issue_is_not_retried_and_environment_cannot_resume():
    world = World()
    requests = []

    async def handle(request):
        if request.url.path == "/issue":
            requests.append(request)
            raise httpx.ReadTimeout("uncertain POST outcome")
        return world.handle(request)

    client = AsyncServeClient("http://world", timeout=600, transport=httpx.MockTransport(handle))
    async with CommandEnvironment(client, toolset=DefaultToolset(), panorama=False) as env:
        await env.prepare()
        with pytest.raises(httpx.ReadTimeout):
            await env.call((b.Call("one", "say", {"text": "hello"}),))
        with pytest.raises(RuntimeError, match="failed"):
            await env.call((b.Call("two", "say", {"text": "again"}),))
        assert len(requests) == 1


async def test_ingestion_waits_for_whole_batch_and_results_precede_queued_event(tmp_path):
    world = World()
    entered, release = asyncio.Event(), asyncio.Event()
    serve = world.handle

    async def handle(request):
        if request.url.path == "/issue" and world.calls:
            entered.set()
            await release.wait()
        return serve(request)

    world.handle = handle
    async with await build(world) as env:
        inbox = b.Inbox()
        env.attach(inbox)
        inbox.get_nowait()
        calls = (
            b.Call("say", "say", {"text": "hello"}),
            b.Call("wave", "gesture", {"action": "wave_hands"}),
        )
        task = asyncio.create_task(env.call(calls))
        await entered.wait()
        from ludius_agent.environment.wire import parse_event

        event_task = asyncio.create_task(
            env.ingest(parse_event({**world.opening, "event_id": "e2"}))
        )
        await asyncio.sleep(0)
        assert not event_task.done() and inbox.empty()
        release.set()
        results = await task
        assert [r.call_id for r in results] == ["say", "wave"]
        await event_task
        assert inbox.get_nowait().kind == "event"


async def test_unknown_event_kind_and_unsupported_media_fail(tmp_path):
    world = World()

    async def handle(request):
        if request.url.path.startswith("/view/"):
            return httpx.Response(200, content=b"x", headers={"content-type": "text/html"})
        return world.handle(request)

    client = AsyncServeClient("http://world", timeout=600, transport=httpx.MockTransport(handle))
    async with CommandEnvironment(client, toolset=DefaultToolset()) as env:
        with pytest.raises(ValueError, match="media type"):
            await env.prepare()
    world.opening["kind"] = "oracle"
    with pytest.raises(ValueError, match="unknown kind"):
        await build(world)


@pytest.mark.parametrize(
    "field,value", [("event_id", 3), ("output", {"text": ["not", "text"]}), ("trigger", 4)]
)
async def test_malformed_trigger_payload_aborts(field, value):
    world = World()
    world.opening[field] = value
    with pytest.raises(ValueError, match=r"event|speech"):
        await build(world)


@pytest.mark.parametrize("status", [400, 409])
@pytest.mark.parametrize(
    "body", [{"detail": {}}, {"detail": []}, {"detail": None}, {"detail": 7}, {}, [], None]
)
async def test_malformed_issue_refusal_aborts_and_poisons_environment(status, body):
    world = World()
    issued = []

    async def handle(request):
        if request.url.path == "/issue":
            issued.append(request)
            return httpx.Response(
                status, content=json.dumps(body), headers={"content-type": "application/json"}
            )
        return world.handle(request)

    client = AsyncServeClient("http://world", timeout=600, transport=httpx.MockTransport(handle))
    async with CommandEnvironment(client, toolset=DefaultToolset(), panorama=False) as env:
        await env.prepare()
        with pytest.raises(ValueError, match="string detail"):
            await env.call((b.Call("one", "say", {"text": "hello"}),))
        with pytest.raises(RuntimeError, match="failed"):
            await env.call((b.Call("two", "say", {"text": "again"}),))
        assert len(issued) == 1
