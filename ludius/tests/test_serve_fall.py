"""The public fall event observes the committed view without private fields."""

import sys
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient
from test_evaluation_lifecycle import benchmark
from test_fall_reactions import make

from ludius.simulator.render.cache import RenderCache
from ludius.simulator.render.config import RenderConfig

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.__main__ import make_app


def test_http_fall_has_new_view_and_no_identity_or_posture_payload(tmp_path):
    bench, _ = benchmark(tmp_path / "benchmark", two_episodes=False)
    bench.sim = make(tmp_path / "fall", after_speech=True)
    bench.house = SimpleNamespace(places=bench.sim.world.places)
    bench.cache = RenderCache(tmp_path / "render", RenderConfig(), "test")
    bench._views = {}
    bench._last_event = bench.sim.event()
    with TestClient(make_app(bench)) as client:
        initial = client.get("/observation").json()
        client.post(
            "/issue", json={"command": "say", "arguments": {"text": "Hello?"}}
        ).raise_for_status()
        events = []
        for _ in range(5):
            event = client.post("/advance").json()["event"]
            if event:
                events.append(event)
            if event and event.get("trigger") == "fall":
                break
        fall = events[-1]
        assert fall["trigger"] == "fall" and fall["output"] == {}
        assert bench.sim.scene.people["emily"].posture == "lying_on_floor"
        assert client.get("/observation").json()["view"] != initial["view"]
