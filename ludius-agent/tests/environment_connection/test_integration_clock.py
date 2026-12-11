"""The owned clock and generic runner against actual served calendar semantics."""

import asyncio
from datetime import datetime, timedelta

import pytest
from inbox.fakes import FakePolicy

from ludius_agent import binding as b
from ludius_agent.environment.async_client import AsyncServeClient
from ludius_agent.environment.clock import ClockedEnvironment
from ludius_agent.environment.toolset import DefaultToolset
from ludius_agent.runner import launch, require_ludius_root

from .clock_world import execution, journals

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("surface", ["calendar", "opening"])
async def test_actual_serve_owned_clock_closes_after_consuming_surface(tmp_path, surface):
    (tmp_path / "serve").mkdir()
    with launch(
        "emily-alone", tmp_path / "serve", ludius_root=require_ludius_root(), no_renderer=True
    ) as serve:
        with serve.client() as metadata:
            started = metadata.observation().at
            assert metadata.event() is None
            cutoff = (
                datetime.fromisoformat(metadata.identity()["ends_at"])
                if surface == "calendar"
                else started + timedelta(seconds=3.6)
            )
        client = AsyncServeClient(serve.base_url, timeout=600)
        policy = FakePolicy()
        if surface == "opening":
            policy = FakePolicy(
                b.Decision(
                    "speak",
                    calls=(b.Call("voice", "say", {"text": "Hello"}), b.Call("bad", "unknown", {})),
                ),
                b.Decision("stop", calls=(b.Call("stop", "stop", {"id": "c1"}),)),
                b.Decision("rest"),
            )
        async with ClockedEnvironment(
            client, toolset=DefaultToolset(), panorama=False, cutoff=cutoff
        ) as env:
            async with asyncio.timeout(600):
                await env.prepare()
                assert env.state.at == started
                await env.supervise(execution(env, tmp_path, policy=policy))
                assert env.exhausted
                assert env.state.at <= cutoff
        logs = journals(tmp_path)
        assert len(logs) == 1
        assert all(log[0]["kind"] == "event" and log[-1]["kind"] == "session_close" for log in logs)
        events = [row for log in logs for row in log if row["kind"] == "event"]
        assert events[0]["payload"]["trigger"] == "speech"
        assert events[0]["payload"]["text"] == "Hi, I'm Emily. You must be the new robot."
        assert events[0]["t_world"] == (started + timedelta(seconds=3.6)).isoformat()
        if surface == "opening":
            outcomes = [
                (r["payload"]["call_id"], r["payload"]["output"])
                for r in events
                if r["payload"]["kind"] == "command_result"
            ]
            assert outcomes == [("stop", "success"), ("voice", "failed")]
            assert {row["t_world"] for row in events} == {cutoff.isoformat()}
        else:
            assert len(events) > 1
