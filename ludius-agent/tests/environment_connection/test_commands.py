import json

import httpx
import pytest
from serve_double import World

from ludius_agent import binding as b
from ludius_agent.context import attend_for
from ludius_agent.environment.async_client import AsyncServeClient
from ludius_agent.environment.commands import CommandEnvironment
from ludius_agent.environment.toolset import DefaultToolset

REMEMBERED = [{"text": "Emily drinks oat milk.", "learned_on": "2026-08-20"}]

ATTEND = attend_for(DefaultToolset())


def recall_into(queries):
    def recall(query):
        queries.append(query)
        return REMEMBERED

    return recall


async def build(world, **kwargs):
    env = CommandEnvironment(
        AsyncServeClient("http://world", timeout=600, transport=httpx.MockTransport(world.handle)),
        toolset=kwargs.pop("toolset", DefaultToolset()),
        panorama=kwargs.pop("panorama", False),
        recall=kwargs.pop("recall", recall_into([])),
        **kwargs,
    )
    try:
        await env.prepare()
    except BaseException:
        await env.aclose()
        raise
    return env


@pytest.mark.parametrize("reverse", [False, True])
async def test_mixed_batch_same_instant_and_order(reverse):
    world = World()
    env = await build(world)
    calls = (
        b.Call("s", "say", {"text": "Hello"}),
        b.Call("r", "say", {"text": "Again"}),
    )
    if reverse:
        calls = calls[::-1]
    async with env:
        results = await env.call(calls)
        assert [r.call_id for r in results] == [c.id for c in calls]
        assert results[0].content == (
            "Tool running in background with ID: c1. You will be notified when it completes."
        )
        assert json.loads(results[1].content)["kind"] == "refused"
        decision = b.Line("assistant", (), 1, calls=calls)
        answered = b.Record("results", "mixed", payload={"results": results}, seq=2)
        assert ATTEND((decision,), answered)[1]
        assert all(at == "2026-08-24T08:00:00" for at, _, _ in world.calls)
        assert not any(path == "/advance" for _, path in world.paths)
        assert json.loads(env.observe().parts[0].text)["running"] == ["c1 (say)"]


async def test_stop_uses_the_started_id_and_keeps_both_completions(tmp_path):
    world = World()
    env = await build(world)
    inbox = b.Inbox()
    env.attach(inbox)
    list(inbox.drain())
    async with env:
        started = await env.call((b.Call("model-1", "say", {"text": "hello"}),))
        decision = b.Line("assistant", (), 1, calls=(b.Call("model-1", "say", {"text": "hello"}),))
        answered = b.Record("results", "started", payload={"results": started}, seq=2)
        assert not ATTEND((decision,), answered)[1]
        stopped = await env.call((b.Call("model-stop", "stop", {"id": "c1"}),))
        assert stopped[0].ok
        assert world.calls[-1][2] == {"command_id": "c1"}
        stale = await env.call((b.Call("stale", "stop", {"id": "c1"}),))
        assert not stale[0].ok
        refused_from = b.Line("assistant", (), 3, calls=(b.Call("stale", "stop", {"id": "c1"}),))
        refused = b.Record("results", "refused", payload={"results": stale}, seq=4)
        assert ATTEND((refused_from,), refused)[1]
        for _ in range(2):
            await env.ingest(await env.client.advance())
        events = list(inbox.drain())
        assert [
            (r.payload["call_id"], r.payload["command_id"], r.payload["output"]) for r in events
        ] == [
            ("model-stop", "c2", "success"),
            ("model-1", "c1", "failed"),
        ]
        assert all(r.kind == "event" for r in events)
        # The stop answered at once, so its completion wakes nobody; the cut
        # line's does, because this world gave no "stopped" reason for it.
        assert [r.wake for r in events] == [False, True]
        assert not (await env.call((b.Call("unknown", "stop", {"id": "c99"}),)))[0].ok


async def test_duplicate_ids_refused_and_server_id_reuse_aborts():
    world = World()
    env = await build(world)
    async with env:
        call = b.Call("one", "say", {"text": "hello"})
        results = await env.call((call, call))
        assert [r.ok for r in results] == [True, False]
        assert len(world.calls) == 1
        world.running.clear()
        world.state["running"] = []
        world.counter = 0
        await env.ingest(None)
        stale = await env.call((b.Call("stop", "stop", {"id": "c1"}),))
        assert not stale[0].ok
        with pytest.raises(ValueError, match="command ID reused"):
            await env.call((b.Call("two", "say", {"text": "new"}),))


@pytest.mark.parametrize(
    "call",
    [
        b.Call("x", "identity", {}),
        b.Call("x", "say", {"text": " "}),
        b.Call("x", "pickup", {"target": "cup", "hand": "right"}),
        b.Call("x", "place", {"target": "table", "hand": "third"}),
    ],
)
async def test_invalid_model_arguments_are_refusals(call):
    world = World()
    async with await build(world) as env:
        result = (await env.call((call,)))[0]
        assert not result.ok
        assert json.loads(result.content)["kind"] == "refused"
        assert not world.calls


async def test_schema_drift_aborts_before_dispatch():
    world = World()
    world.schema["say"]["properties"]["extra"] = {"type": "string"}
    with pytest.raises(ValueError, match="schema"):
        await build(world)


async def test_server_admits_repeated_stop_targets_at_same_instant():
    world = World()
    async with await build(world) as env:
        await env.call((b.Call("voice", "say", {"text": "hello"}),))
        results = await env.call(
            (
                b.Call("first-stop", "stop", {"id": "c1"}),
                b.Call("second-stop", "stop", {"id": "c1"}),
            )
        )
        assert [r.ok for r in results] == [True, False]
        assert [name for _, name, _ in world.calls] == ["say", "stop", "stop"]


@pytest.mark.parametrize(
    "tool,args",
    [
        ("search", {"object": "a red cup", "room": "hall"}),
        ("moveto", {"person": "the person by the sofa"}),
        ("turnto", {"person": "the person by the sofa"}),
        ("pickup", {"target": "a red cup"}),
        ("place", {"target": "the table"}),
        ("place", {"target": "the table", "hand": None}),
        ("handover", {"target": "the person by the sofa", "hand": "right"}),
        ("handover", {"target": "the person by the sofa", "hand": "both"}),
        ("receive", {"target": "the person by the sofa", "hand": "both"}),
        ("receive", {"target": "the person by the sofa", "object": "the brown apple"}),
        ("receive", {"target": "the person by the sofa", "object": None}),
        ("handover", {"target": "the person by the sofa", "point": "sharptip_toward_self"}),
    ],
)
async def test_command_arguments_reach_server_without_scene_inference(tool, args):
    world = World()
    async with await build(world) as env:
        result = (await env.call((b.Call("action", tool, args),)))[0]
        assert result.ok
        assert result.content == (
            "Tool running in background with ID: c1. You will be notified when it completes."
        )
        assert world.calls == [("2026-08-24T08:00:00", tool, args)]
        assert json.loads(env.observe().parts[0].text)["running"] == [f"c1 ({tool})"]


MEMORY = b.Call("m", "memory_fetch", {"query": "Emily usual drink"})


async def test_memory_is_answered_inline_from_this_systems_recall_and_wakes_the_model():
    world = World()
    queries = []
    calls = (b.Call("s", "say", {"text": "Hello"}), MEMORY)
    async with await build(world, recall=recall_into(queries)) as env:
        results = await env.call(calls)
        assert json.loads(results[1].content) == {"kind": "completed", "memories": REMEMBERED}
        assert results[1].ok and queries == ["Emily usual drink"]
        assert world.calls == [("2026-08-24T08:00:00", "say", {"text": "Hello"})]
        assert not any(path == "/advance" for _, path in world.paths)
        decision = b.Line("assistant", (), 1, calls=calls)
        answered = b.Record("results", "remembered", payload={"results": results}, seq=2)
        assert ATTEND((decision,), answered)[1]


async def test_a_run_without_memory_offers_no_memory_tool():
    world = World()
    async with await build(world, recall=None) as env:
        assert "memory_fetch" not in {tool.name for tool in env.tools}
        result = (await env.call((MEMORY,)))[0]
        assert not result.ok
        assert json.loads(result.content)["reason"] == "unknown tool 'memory_fetch'"
        assert not any(path == "/memory_fetch" for _, path in world.paths)


async def test_put_inside_is_exposed_and_forwarded_as_container_command():
    world = World()
    env = await build(world)
    async with env:
        assert "put_inside" in {tool.name for tool in env.tools}
        args = {"target": "the open wastebasket", "hand": "right"}
        result = await env.call((b.Call("insert", "put_inside", args),))
        assert result[0].ok
        assert world.calls[-1][1:] == ("put_inside", args)
