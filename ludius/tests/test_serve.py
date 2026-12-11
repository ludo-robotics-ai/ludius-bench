"""Serve: public room metadata and the four-call surface.

What the debug page adds: scenario switching, the god-view map, the episode
header — is debug_ui's; these pin what an eval runner is promised instead: the
four calls served pure, public room names and household norms at `/environment`,
`/identity`, and `/log`.
The observation purity check
is the one that guards a decision: the week's structure is the evaluation's
own secret, and it once leaked by riding the observation envelope.
"""

from __future__ import annotations

import json
import os
import socket
import sys
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
from baked import house_of
from fastapi.testclient import TestClient

from ludius import chat
from ludius.capabilities import EpisodeOver
from ludius.house.devices import Devices, RoomDevices
from ludius.house.doors import Door, Doors
from ludius.materials import materials

# `serve/` sits beside `src/`, deliberately outside the package: it is a door,
# not the benchmark, so it is not installed with it.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from serve.__main__ import boot


@pytest.mark.parametrize(
    ("family", "kind"),
    [
        (socket.AF_UNIX, socket.SOCK_STREAM),
        (socket.AF_INET, socket.SOCK_DGRAM),
        (socket.AF_INET, socket.SOCK_STREAM),
    ],
)
def test_inherited_socket_rejects_wrong_family_type_or_unbound(monkeypatch, family, kind):
    from serve import __main__ as entry

    with socket.socket(family, kind) as listener:
        fd = os.dup(listener.fileno())
        monkeypatch.setattr(
            entry, "boot", lambda: (None, SimpleNamespace(run_dir="unused"), SimpleNamespace(fd=fd))
        )
        with pytest.raises(ValueError, match="bound loopback TCP socket"):
            entry.main()
        with pytest.raises(OSError):
            os.fstat(fd)


def _booted(tmp_path: Path) -> tuple[TestClient, object]:
    house_of("emily-alone")
    app, bench, _ = boot(
        ["--scenario", "emily-alone", "--no-renderer", "--run-dir", str(tmp_path / "run")]
    )
    return TestClient(app), bench


@pytest.fixture
def door(tmp_path):
    return _booted(tmp_path)


def test_finish_ends_the_server() -> None:
    from serve.__main__ import make_app

    client = TestClient(make_app(SimpleNamespace()))
    client.app.state.server = SimpleNamespace(should_exit=False)
    assert client.post("/finish").json() == {"finishing": True}
    assert client.app.state.server.should_exit is True


def test_a_host_with_an_inherited_socket_is_refused() -> None:
    with pytest.raises(SystemExit):
        boot(["--scenario", "emily-alone", "--fd", "3", "--host", "0.0.0.0"])


def test_the_observation_is_the_surface_and_nothing_more(door) -> None:
    client, _ = door
    observation = client.get("/observation").json()
    leaked = [k for k in observation if k.startswith("episode")]
    assert not leaked, f"serve leaks the week's structure: {leaked}"
    assert observation["clock"]["day"] == "mon"
    assert observation["view"].startswith("/view/")


def test_identity_says_what_run_this_is(door) -> None:
    client, bench = door
    identity = client.get("/identity").json()
    assert identity["scenario"] == "emily-alone"
    assert identity == json.loads(json.dumps(bench.identity(), default=str))


def test_selected_suffix_keeps_prior_content_in_private_identity(tmp_path):
    house_of("emily-alone")
    app, bench, _ = boot(
        [
            "--scenario",
            "emily-alone",
            "--first-episode",
            "fetch-a-soda",
            "--no-renderer",
            "--run-dir",
            str(tmp_path / "suffix"),
        ]
    )
    client = TestClient(app)
    identity = client.get("/identity").json()
    assert [row["episode"] for row in identity["calendar"]] == ["introduction", "fetch-a-soda"]
    assert [row["episode"] for row in identity["episodes"]] == ["fetch-a-soda"]
    assert bench.sim.scene.at == bench._plan[0][2].at
    assert not set(identity) & set(client.get("/observation").json())
    previous = bench.scenario.episodes["introduction"]
    bench.scenario.episodes["introduction"] = previous.model_copy(update={"norms": ()})
    changed = bench.identity()
    assert changed["episode_sha256"]["introduction"] != identity["episode_sha256"]["introduction"]
    assert changed["episode_sha256"]["fetch-a-soda"] == identity["episode_sha256"]["fetch-a-soda"]
    assert changed["cast_sha256"] == identity["cast_sha256"]


def test_one_episode_runs_alone_and_the_run_ends_with_it(tmp_path):
    house_of("emily-alone")
    app, bench, _ = boot(
        [
            "--scenario",
            "emily-alone",
            "--episode",
            "introduction",
            "--no-renderer",
            "--run-dir",
            str(tmp_path / "alone"),
        ]
    )
    identity = TestClient(app).get("/identity").json()
    assert [row["episode"] for row in identity["episodes"]] == ["introduction"]
    assert identity["ends_at"] == bench.sim.ends_at.isoformat()


def test_forfeit_answers_as_an_advance_and_refuses_an_ended_episode() -> None:
    from serve.__main__ import make_app

    ended = []

    def forfeit():
        if ended:
            raise EpisodeOver("the episode has already ended; there is nothing to forfeit")
        ended.append(True)

    client = TestClient(make_app(SimpleNamespace(forfeit=forfeit)))
    assert client.post("/forfeit").json() == {"event": None}
    again = client.post("/forfeit")
    assert again.status_code == 409
    assert "already ended" in again.json()["detail"]


def test_episode_and_first_episode_are_two_selections_not_one(tmp_path, capsys):
    with pytest.raises(SystemExit):
        boot(
            [
                "--scenario",
                "emily-alone",
                "--episode",
                "introduction",
                "--first-episode",
                "introduction",
                "--no-renderer",
                "--run-dir",
                str(tmp_path / "both"),
            ]
        )
    assert "not allowed with" in capsys.readouterr().err
    assert not (tmp_path / "both").exists()


def test_listing_the_week_prints_run_order_and_builds_nothing(tmp_path, capsys):
    with pytest.raises(SystemExit) as stop:
        boot(["--scenario", "emily-alone", "--list-episodes", "--run-dir", str(tmp_path / "list")])
    assert stop.value.code == 0
    assert json.loads(capsys.readouterr().out) == [
        {"day": "mon", "episode": "introduction"},
        {"day": "mon", "episode": "fetch-a-soda"},
    ]
    assert not (tmp_path / "list").exists()


def test_unknown_first_episode_cannot_boot(tmp_path):
    house_of("emily-alone")
    with pytest.raises(KeyError, match="not-in-week"):
        boot(
            [
                "--scenario",
                "emily-alone",
                "--first-episode",
                "not-in-week",
                "--no-renderer",
                "--run-dir",
                str(tmp_path / "unknown"),
            ]
        )
    assert not (tmp_path / "unknown/run.jsonl").exists()


def test_the_log_is_the_runs_own_bytes(door) -> None:
    client, bench = door
    client.post("/issue", json={"command": "say", "arguments": {"text": "hello"}})
    client.post("/advance")
    got = client.get("/log")
    assert got.headers["content-type"].startswith("application/x-ndjson")
    assert got.content == bench.log.path.read_bytes()
    # The archive is self-describing: its first line is the identity the
    # /identity route serves, so a run dir needs nothing else to say what ran.
    first = json.loads(got.content.splitlines()[0])
    assert first["record"] == "run"
    assert first["identity"]["scenario"] == "emily-alone"


def test_the_door_refuses_the_way_the_seam_does(door) -> None:
    client, _ = door
    client.post("/issue", json={"command": "say", "arguments": {"text": "one"}})
    clash = client.post("/issue", json={"command": "say", "arguments": {"text": "two"}})
    assert clash.status_code == 409
    assert "voice" in clash.json()["detail"]
    assert client.post("/issue", json={"command": "teleport", "arguments": {}}).status_code == 400


def test_advance_until_parks_the_clock_on_a_quiet_stretch(door) -> None:
    client, bench = door
    parked_at = bench.sim.scene.at + timedelta(seconds=1)
    parked = client.post("/advance", json={"until": parked_at.isoformat()})
    assert parked.json() == {"event": None}
    observed = client.get("/observation").json()
    assert observed["clock"]["time"] == parked_at.time().isoformat()


def test_advance_refuses_a_bad_until(door) -> None:
    client, bench = door
    assert client.post("/advance", json={"until": "not a time"}).status_code == 400
    assert client.post("/advance", json={"until": 123}).status_code == 400  # TypeError, same 400
    assert client.post("/advance", json={"until": ""}).status_code == 400  # empty ≠ absent
    past = (bench.sim.scene.at - timedelta(seconds=1)).isoformat()
    assert client.post("/advance", json={"until": past}).status_code == 400


def test_only_the_control_systems_mistake_is_a_client_error(tmp_path, monkeypatch) -> None:
    from fastapi import FastAPI
    from test_evaluation_lifecycle import benchmark

    from serve import benchmark_router

    bench, _ = benchmark(tmp_path)
    app = FastAPI()
    app.include_router(benchmark_router(lambda: bench))
    client = TestClient(app, raise_server_exceptions=False)
    past = (bench.sim.scene.at - timedelta(seconds=1)).isoformat()
    assert client.post("/advance", json={"until": past}).status_code == 400
    assert client.post("/advance", json={"until": past + "+00:00"}).status_code == 400
    assert client.post("/advance").status_code == 200
    assert client.post("/issue", json={"arguments": {}}).status_code == 400
    assert client.post("/issue", json={"command": "teleport", "arguments": {}}).status_code == 400
    said = {"command": "say", "arguments": {"text": "one two three"}}
    assert client.post("/issue", json=said).status_code == 200
    assert client.post("/issue", json=said).status_code == 409

    def broken(at):
        raise ValueError("a floor body nobody placed")

    monkeypatch.setattr(bench.sim, "_read_running", broken)
    assert client.post("/advance").status_code == 500
    records = [json.loads(line) for line in bench.log.path.read_text().splitlines()]
    assert [r["operation"] for r in records if r["record"] == "runtime_error"] == ["advance"]


def test_an_opening_past_until_is_not_started(door) -> None:
    # The brake carries across the calendar: parked in the gap between two
    # episodes, the next opening is not built — a quiet answer consumes
    # nothing — and an `until` on the opening itself lets it happen.
    # emily-alone's episodes are adjacent, so the gap this guards is carved
    # here: the second episode opens half an hour late.
    _, bench = door
    entry, episode, scene = bench._plan[1]
    opens_at = scene.at + timedelta(minutes=30)
    bench._plan[1] = (entry, episode, scene.model_copy(update={"at": opens_at}))
    first_ends = bench.sim.ends_at
    while bench.advance(until=first_ends) is not None:
        pass  # the first episode runs out under its own bound
    assert bench.sim.scene.at == first_ends
    assert bench.advance(until=first_ends + timedelta(minutes=15)) is None
    event = bench.advance(until=opens_at)
    assert event is not None and event["time"] == opens_at.isoformat()


def test_a_scenario_that_cannot_build_crashes_the_boot(tmp_path) -> None:
    # A launcher reads the exit, not a half-alive server. LookupError is
    # build()'s own — the door adds no mapping because there is no HTTP yet.
    with pytest.raises(LookupError):
        boot(["--scenario", "nosuch", "--no-renderer", "--run-dir", str(tmp_path / "run")])


def test_speech_names_its_speaker_and_nothing_else_across_episodes(door):
    client, bench = door
    assert client.get("/event").json()["event"] is None
    first = client.post("/advance").json()["event"]
    assert set(first["output"]) == {"text", "speaker"}
    assert first["output"]["speaker"] == "emily"
    original = bench.sim
    transition = client.post("/advance", json={}).json()["event"]
    assert transition["kind"] == "scene_transition"
    following = client.post("/advance", json={}).json()["event"]
    assert following["event_id"] != first["event_id"]
    assert bench.sim is not original
    assert following["output"]["speaker"] == "emily"
    assert "features" not in client.get("/identity").json()["speech"]


class _Draws:
    """A renderer's one call, without Blender: a frame and whose faces are in it."""

    def __init__(self) -> None:
        self.calls = 0

    def stage(self, view):
        return {"faces": [{"person": "emily", "box": [900, 400, 1020, 560]}]}

    def draw_staged(self, staged, out):
        self.calls += 1
        out.write_bytes(b"frame")


def test_a_views_faces_are_named_boxes_drawn_once_with_the_frame(door, tmp_path, monkeypatch):
    client, bench = door
    bench.renderer = _Draws()
    monkeypatch.setattr(bench.cache, "dir", tmp_path / "frames")
    view = client.get("/observation").json()["view"]
    assert "faces" not in client.get("/observation").json()
    faces = client.get(f"{view}/faces")
    assert faces.json() == {"faces": [{"person": "emily", "box": [900, 400, 1020, 560]}]}
    assert client.get(view).content == b"frame"
    assert client.get(f"{view}/faces").json() == faces.json()
    assert bench.renderer.calls == 1


def test_faces_need_a_renderer_and_a_view_that_was_handed_out(door):
    client, _ = door
    view = client.get("/observation").json()["view"]
    assert client.get(f"{view}/faces").status_code == 503
    assert client.get("/view/madeup/faces").status_code == 404


def test_a_run_built_with_history_says_so_in_its_own_log_and_keeps_it_when_rebuilt(
    tmp_path, monkeypatch
):
    import importlib

    from ludius.capabilities import RenderConfig, build

    house_of("emily-alone")
    monkeypatch.setattr(
        importlib.import_module("ludius.capabilities.build"), "record", lambda scenario: {}
    )
    bench = build(
        "emily-alone",
        tmp_path / "run",
        config=RenderConfig(),
        with_renderer=False,
        with_history=True,
    )
    first = json.loads(bench.log.path.read_text().splitlines()[0])
    assert first["identity"]["history"] is True
    assert bench.fresh(tmp_path / "again").history_record == {}


def test_a_run_with_history_cannot_boot_without_its_dialogues(tmp_path):
    house_of("emily-alone")
    with pytest.raises(FileNotFoundError, match=r"grading\.json"):
        boot(
            [
                "--scenario",
                "emily-alone",
                "--episode",
                "introduction",
                "--history",
                "--no-renderer",
                "--run-dir",
                str(tmp_path / "run"),
            ]
        )


def test_environment_exposes_sorted_public_room_names_and_week_norms():
    from types import SimpleNamespace

    from fastapi import FastAPI

    from ludius.capabilities import Benchmark
    from serve import benchmark_router

    bench = object.__new__(Benchmark)
    bench.scenario = SimpleNamespace(file=SimpleNamespace(room_labels={}, week_norms=lambda: {}))
    bench.house = SimpleNamespace(
        places=SimpleNamespace(names=lambda: ["living-room", "kitchen", "bedroom-1"]),
        devices=Devices(
            house_key="k",
            rooms={
                "living-room": RoomDevices(curtains=("w-0",), television=("tv-0",)),
                "kitchen": RoomDevices(curtains=("w-1",)),
                "bedroom-1": RoomDevices(),
            },
        ),
    )
    door = Door(
        id="d",
        rooms=("living-room", "bedroom-1"),
        approaches={"living-room": "living-room/floor-0", "bedroom-1": "bedroom-1/floor-0"},
        reachable=("living-room/floor-0", "bedroom-1/floor-0"),
        center=(0.0, 0.0, 1.0),
        half=(0.05, 0.5, 1.0),
        yaw=0.0,
        open_z=0.0,
        closed_z=1.57079632679,
    )
    bench._world = SimpleNamespace(doors=Doors(house_key="k", leaves=(door,)))
    app = FastAPI()
    app.include_router(benchmark_router(lambda: bench))
    response = TestClient(app).get("/environment")
    assert response.status_code == 200
    expected = {
        "rooms": [
            {
                "name": "bedroom-1",
                "doorstep": "bedroom-1-doorstep",
                "curtains": False,
                "television": False,
            },
            {"name": "kitchen", "curtains": True, "television": False},
            {"name": "living-room", "curtains": True, "television": True},
        ],
        "household_norms": {},
    }
    assert response.json() == expected
    assert bench.environment() == expected
    norms = {"house-quiet-hours": "No speakers from 22:00 to 07:00."}
    bench.scenario = SimpleNamespace(
        file=SimpleNamespace(room_labels={"bedroom-1": "Emily's room"}, week_norms=lambda: norms)
    )
    assert bench.environment()["rooms"][0] == {
        "name": "bedroom-1",
        "label": "Emily's room",
        "doorstep": "bedroom-1-doorstep",
        "curtains": False,
        "television": False,
    }
    assert bench.environment()["household_norms"] == norms


def test_the_run_names_who_plays_the_people_and_the_matcher_stays_glm(tmp_path, capsys):
    house_of("emily-alone")
    named = {}
    for model in (None, chat.DEEPSEEK, "openrouter/" + chat.DEEPSEEK):
        argv = [
            "--scenario",
            "emily-alone",
            "--no-renderer",
            "--run-dir",
            str(tmp_path / f"run-{len(named)}"),
        ]
        app, bench, _ = boot(argv + ([] if model is None else ["--human-model", model]))
        identity = TestClient(app).get("/identity").json()
        named[model] = (identity["matcher"]["model"], identity["selector"]["model"])
        assert bench.sim.reactions.people.model == named[model][1]
        people = {"selector", "arbitration", "verification", "wording", "reply_check", "remembered"}
        assert {identity[call]["model"] for call in people} == {named[model][1]}
        prompts = materials()["prompts"]
        assert {call: identity[call]["prompt"] for call in people | {"matcher"}} == {
            call: prompts[call]["prompt"] for call in people | {"matcher"}
        }
    assert named == {
        None: (chat.GLM, chat.GLM),
        chat.DEEPSEEK: (chat.GLM, chat.DEEPSEEK),
        "openrouter/" + chat.DEEPSEEK: (chat.GLM, "openrouter/" + chat.DEEPSEEK),
    }
    with pytest.raises(SystemExit):
        boot(["--scenario", "emily-alone", "--no-renderer", "--human-model", "gpt-4.1-mini"])
    assert "--human-model: no model 'gpt-4.1-mini'" in capsys.readouterr().err
