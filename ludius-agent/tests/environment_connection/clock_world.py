"""Bounded HTTP world and real-session fixtures for advancement tests."""

import json
from datetime import datetime, timedelta

import httpx
from inbox.fakes import FakeCompactor, FakePolicy
from serve_double import World

from ludius_agent import binding as b
from ludius_agent.context import attend_for
from ludius_agent.environment.async_client import AsyncServeClient
from ludius_agent.environment.toolset import DefaultToolset

START = datetime(2026, 8, 24, 8)

ATTEND = attend_for(DefaultToolset())


def at(seconds):
    return START + timedelta(seconds=seconds)


class ClockWorld(World):
    def __init__(self, *, events=(), park=None):
        super().__init__()
        self.bounds = []
        self.park = park
        self.check = lambda: None
        for i, second in enumerate(events):
            self.events.append(
                {**self.opening, "event_id": f"scheduled-{i}", "time": at(second).isoformat()}
            )

    def handle(self, request):
        if request.url.path != "/advance":
            return super().handle(request)
        self.check()
        bound = datetime.fromisoformat(json.loads(request.content)["until"])
        assert bound >= datetime.fromisoformat(self.now)
        self.bounds.append(bound)
        event = None
        if self.events and datetime.fromisoformat(self.events[0]["time"]) <= bound:
            event = self.events.pop(0)
            point = datetime.fromisoformat(event["time"])
            if event["kind"] == "command_result":
                self.running.pop(event["command_id"])
                self.state["running"] = list(self.running)
        else:
            point = min(bound, self.park) if self.park else bound
            point = max(point, datetime.fromisoformat(self.now))
        self.state["clock"].update(date=point.date().isoformat(), time=point.time().isoformat())
        return httpx.Response(200, json={"event": event})


async def build_clock(world, cutoff=5000, **kwargs):
    from ludius_agent.environment import clock

    client = AsyncServeClient(
        "http://world", timeout=1, transport=httpx.MockTransport(world.handle)
    )

    env = clock.ClockedEnvironment(
        client, toolset=DefaultToolset(), panorama=False, cutoff=at(cutoff), **kwargs
    )
    await env.prepare()
    return env


def execution(env, tmp_path, *, policy=None, compactor=None):
    return b.run(
        env=env,
        policy=policy or FakePolicy(),
        attend=ATTEND,
        render=lambda transcript, tools: (),
        compactor=compactor or FakeCompactor(fold=1),
        run_dir=tmp_path / "run",
        session_completed=env.session_completed,
    )


def journals(tmp_path):
    return [
        [json.loads(row) for row in p.read_text().splitlines()]
        for p in sorted((tmp_path / "run").glob("session-*.jsonl"))
    ]
