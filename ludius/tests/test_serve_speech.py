"""Actual HTTP routes expose completed speech and quiet episode starts."""

import sys
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient
from reaction_fixtures import START
from test_evaluation_lifecycle import benchmark

from ludius.simulator.render.cache import RenderCache
from ludius.simulator.render.config import RenderConfig

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.__main__ import make_app


def served(tmp_path, *, quiet=False):
    bench, _ = benchmark(tmp_path, two_episodes=False, quiet=quiet)
    bench.house = SimpleNamespace(places=bench._world.places)
    bench.cache = RenderCache(tmp_path / "render", RenderConfig(), "test")
    bench._views = {}
    bench._last_event = bench.sim.event()
    return make_app(bench), bench


def test_http_has_no_future_text_then_completed_payload_and_observation(tmp_path):
    app, bench = served(tmp_path)
    with TestClient(app) as client:
        assert client.get("/event").json() == {"event": None}
        ends = bench.sim.speech.active["emily"].ends_at
        before = ends - timedelta(microseconds=1)
        assert client.post("/advance", json={"until": before.isoformat()}).json() == {"event": None}
        assert client.get("/observation").json()["clock"]["time"] == before.time().isoformat()
        event = client.post("/advance", json={"until": ends.isoformat()}).json()["event"]
        assert event["time"] == ends.isoformat()
        assert event["output"]["text"] == "hello"
        assert set(event["output"]) == {"text", "speaker"}
        assert client.get("/observation").json()["clock"]["time"] == ends.time().isoformat()
        assert client.post("/advance", json={"until": ends.isoformat()}).json() == {"event": None}


def test_http_quiet_start_accepts_a_command_and_advances(tmp_path):
    app, bench = served(tmp_path, quiet=True)
    with TestClient(app) as client:
        assert client.get("/event").json() == {"event": None}
        assert bench.sim.scene.at == START
        command = client.post("/issue", json={"command": "say", "arguments": {"text": "Hello?"}})
        assert command.status_code == 200
        event = client.post("/advance").json()["event"]
        assert event["kind"] == "command_result"
        assert event["command_id"] == command.json()["command_id"]
        assert client.get("/observation").json()["running"] == []


def test_a_view_key_says_nothing_of_the_house(tmp_path):
    app, bench = served(tmp_path)
    with TestClient(app) as client:
        first, again = (
            client.get("/observation").json()["view"].removeprefix("/view/") for _ in range(2)
        )
    # The same view under two keys: a key that followed the view would change
    # when anyone anywhere in the house moved.
    assert first != again
    assert bench._views[first] is bench._views[again]
