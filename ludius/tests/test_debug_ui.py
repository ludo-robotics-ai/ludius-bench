"""The debug page, driven the way a person drives it — without Blender.

A run built with no renderer still hands out view URLs, so the whole loop is
testable and only fetching a panorama needs a Blender session. The debug page
rides the core runtime through build(); what these pin beyond the four calls
is the debug page's own surface — scenario selection, the seam behaving as the
core does, the operator context derived from files and clock, and the error
mapping of /run.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
import yaml
from aim import build_module, point_at
from baked import house_of
from fastapi import FastAPI
from fastapi.testclient import TestClient

from ludius import chat, component
from ludius.capabilities.api import Benchmark
from ludius.simulator.render.config import RenderConfig

# `debug_ui/` sits beside `src/`, deliberately outside the package: nothing in
# the benchmark may import it, so it is not installed with the benchmark.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from debug_ui import server
from debug_ui.server import Live, make_app, week_structure
from serve import benchmark_router


def _client(runs_root: Path, config: RenderConfig | None = None) -> TestClient:
    house_of("emily-alone")

    def selector(_payload):
        return {"choices": [{"message": {"content": json.dumps({"choice_id": "acknowledge"})}}]}

    live = Live(
        config or RenderConfig(),
        with_renderer=False,
        runs_root=runs_root,
        human_post=selector,
    )
    c = TestClient(make_app(live))
    assert "live" in c.post("/run", json={"scenario": "emily-alone"}).json()["note"]
    return c


def test_live_forwards_human_model_to_build(tmp_path, monkeypatch) -> None:
    passed = {}

    def fake_build(scenario_id, run_dir, **options):
        passed.update(options)
        return SimpleNamespace(scenario=SimpleNamespace(file=SimpleNamespace(week=[])))

    monkeypatch.setattr("debug_ui.server.build", fake_build)
    live = Live(
        RenderConfig(),
        with_renderer=False,
        runs_root=tmp_path,
        human_model="test-selector",
    )
    live.run("example")
    assert passed["human_model"] == "test-selector"


def test_debug_page_cli_forwards_human_model(tmp_path, monkeypatch) -> None:
    passed = {}

    class FakeLive:
        def __init__(self, _config, _with_renderer, *, runs_root, human_model):
            passed.update(runs_root=runs_root, human_model=human_model)

        def run(self, scenario):
            passed["scenario"] = scenario
            return {"note": "ready"}

    monkeypatch.setattr(server, "Live", FakeLive)
    monkeypatch.setattr(server, "make_app", lambda live, *_: live)
    monkeypatch.setattr(server.uvicorn, "run", lambda app, **options: passed.update(options))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "debug-ui",
            "--scenario",
            "emily-alone",
            "--human-model",
            chat.GLM,
            "--no-renderer",
        ],
    )

    server.main()

    assert passed["human_model"] == chat.GLM
    assert passed["scenario"] == "emily-alone"


def test_debug_page_shows_reaction_trace_without_manual_time_controls() -> None:
    html = (Path(__file__).resolve().parents[1] / "debug_ui/static/index.html").read_text()
    assert 'id="reactionsummary"' in html
    assert 'id="reactiontrace"' in html
    assert '"reaction_completed", "sequence_cancelled"' in html
    assert 'row.record==="action_failed"' in html
    assert 'row.record==="reaction_effect"' in html
    assert "advance_half_second" not in html
    assert "wait_current_speech" not in html


@pytest.fixture
def client(tmp_path) -> TestClient:
    return _client(tmp_path)


def test_a_replaced_run_closes_its_log(tmp_path) -> None:
    from ludius.simulator.log import RunLog

    def run(name: str) -> SimpleNamespace:
        return SimpleNamespace(
            log=RunLog(tmp_path / name / "run.jsonl", {}),
            fresh=lambda run_dir, **_: run(run_dir.name),
        )

    live = Live(RenderConfig(), with_renderer=False, runs_root=tmp_path)
    live.scenario_id = "week"
    live.bench = first = run("first")
    live.reset()
    second = live.bench
    live.jump("second-episode")
    assert first.log._fh.closed and second.log._fh.closed
    assert not live.bench.log._fh.closed


@pytest.fixture
def reference_client(tmp_path, monkeypatch):
    """The reference endpoint reads files and operator context, without a house."""
    live = Live(RenderConfig(), with_renderer=False, runs_root=tmp_path)
    live.scenario = SimpleNamespace(
        root=tmp_path,
        file=SimpleNamespace(id="reference-week"),
        episodes={"first": {}, "second": {}},
    )
    context = {"episode": "first"}
    monkeypatch.setattr(live, "require", lambda: None)
    monkeypatch.setattr(live, "episode_context", lambda: context)
    return TestClient(make_app(live)), context


@pytest.fixture
def reference_trajectory():
    return {
        "version": 1,
        "kind": "reference",
        "execution_status": "not_executed",
        "visibility": "operator_only",
        "steps": [
            {
                "actor": "robot",
                "event": "speech",
                "description": "Clarify the target.",
                "utterance": "Which box?",
            }
        ],
        "branches": [{"id": "ask_first", "condition": "asks", "outcome": "grade", "steps": []}],
        "terminal": {
            "mechanism": "action_state",
            "rule": "At termination the requested person must hold the item.",
            "goal_predicate": [{"kind": "person_holds"}],
            "forbidden_predicate": [],
        },
        "limitations": [],
    }


def test_reference_follows_active_episode_and_explicit_selection(
    reference_client, reference_trajectory, tmp_path
):
    client, context = reference_client
    trajectory = reference_trajectory
    (tmp_path / "grading.json").write_text(
        json.dumps(
            {
                "episodes": [
                    {"episode": "first", "block_name": "Reference", "gt_trajectory": trajectory}
                ]
            }
        )
    )
    data = client.get("/ground_truth").json()
    assert (data["scenario"], data["episode"], data["status"]) == (
        "reference-week",
        "first",
        "available",
    )
    assert data["grading"]["gt_trajectory"] == trajectory
    broken = dict(trajectory, steps=[None])
    (tmp_path / "grading.json").write_text(
        json.dumps(
            {"episodes": [{"episode": "first", "block_name": "Reference", "gt_trajectory": broken}]}
        )
    )
    assert client.get("/ground_truth").status_code == 409
    (tmp_path / "grading.json").write_text(
        json.dumps(
            {
                "episodes": [
                    {"episode": "first", "block_name": "Reference", "gt_trajectory": trajectory}
                ]
            }
        )
    )
    context["episode"] = "second"
    assert client.get("/ground_truth").json()["status"] == "unavailable"
    assert client.get("/ground_truth?episode=first").json()["status"] == "available"
    assert client.get("/ground_truth?episode=nosuch").status_code == 404


def test_missing_reference_is_explicit(reference_client, tmp_path):
    client, _ = reference_client
    data = client.get("/ground_truth").json()
    assert data["status"] == "unavailable"
    assert "no grading.json" in data["reason"]
    (tmp_path / "grading.json").write_text(json.dumps({"episodes": [{"episode": "first"}]}))
    data = client.get("/ground_truth").json()
    assert data["status"] == "unavailable"
    assert "No GT trajectory" in data["reason"]
    assert "gt_trajectory" not in data["grading"]


def test_an_unscored_row_without_a_reason_is_shown_unscored(reference_client, tmp_path):
    """Published weeks leave many unscored rows without a reason."""
    client, _ = reference_client
    (tmp_path / "grading.json").write_text(
        json.dumps({"episodes": [{"episode": "first", "scored": False}]})
    )
    data = client.get("/ground_truth").json()
    assert (data["status"], data["reason"]) == ("unscored", None)


@pytest.mark.parametrize(
    "contents",
    [
        "{",
        '{"episodes": {}}',
        '{"episodes": [null]}',
        '{"episodes": [{"episode": "first"}, {"episode": "first"}]}',
        '{"episodes": [{"episode": "first", "gt_trajectory": {"version": 99}}]}',
    ],
)
def test_broken_reference_is_an_error(reference_client, tmp_path, contents):
    client, _ = reference_client
    (tmp_path / "grading.json").write_text(contents)
    answer = client.get("/ground_truth")
    assert answer.status_code == 409
    assert answer.json()["detail"]


@pytest.mark.parametrize("field", ["block_name", "mechanism", "rule"])
@pytest.mark.parametrize("value", [None, " ", 7])
def test_reference_requires_rendered_metadata(
    reference_client, reference_trajectory, tmp_path, field, value
):
    client, _ = reference_client
    row = {"episode": "first", "block_name": "Reference", "gt_trajectory": reference_trajectory}
    target = row if field == "block_name" else reference_trajectory["terminal"]
    if value is None:
        target.pop(field)
    else:
        target[field] = value
    (tmp_path / "grading.json").write_text(json.dumps({"episodes": [row]}))
    response = client.get("/ground_truth")
    assert response.status_code == 409
    assert response.json()["detail"].startswith("Invalid grading.json: episodes.0")
    assert field in response.json()["detail"]


def test_reference_requires_a_live_scenario(tmp_path):
    client = TestClient(make_app(Live(RenderConfig(), with_renderer=False, runs_root=tmp_path)))
    assert client.get("/ground_truth").status_code == 409


def test_reference_is_absent_from_the_machine_door():
    app = FastAPI()
    app.include_router(benchmark_router(lambda: None))
    assert TestClient(app).get("/ground_truth").status_code == 404


def test_week_reads_cast_profiles_without_a_legacy_relationship_field(tmp_path):
    scenario = build_module.load_scenario("emily-alone").model_copy(update={"root": tmp_path})
    profile = {
        "name": "emily",
        "identity": "Emily, 65, retired teacher; visiting a younger sibling.",
        "is_outsider": True,
        "relationships": {"sibling": "older sibling"},
        "avatar_note": "Adult asset; exact age is not represented visually.",
    }
    (tmp_path / "key.json").write_text(json.dumps({"version": 1, "cast": {"emily": profile}}))
    data = week_structure(scenario)
    assert data["cast_profiles"] == {"emily": profile}
    assert data["relationship"] is None


@pytest.fixture
def key_client(tmp_path, monkeypatch):
    scenario = build_module.load_scenario("emily-alone").model_copy(update={"root": tmp_path})
    monkeypatch.setattr("debug_ui.server.load_scenario", lambda _: scenario)
    live = Live(RenderConfig(), with_renderer=False, runs_root=tmp_path)
    return TestClient(make_app(live))


def test_week_without_optional_key_has_no_cast_profiles(key_client):
    response = key_client.get("/week?scenario=emily-alone")
    assert response.status_code == 200
    assert response.json()["cast_profiles"] == {}


@pytest.mark.parametrize("contents", ["{", "null", "[]", '{"cast": []}'])
def test_week_rejects_malformed_key(key_client, tmp_path, contents):
    (tmp_path / "key.json").write_text(contents)
    response = key_client.get("/week?scenario=emily-alone")
    assert response.status_code == 409
    assert "key.json" in response.json()["detail"]


def test_week_reports_unreadable_key(key_client, tmp_path, monkeypatch):
    key_path = tmp_path / "key.json"
    key_path.write_text("{}")
    read_text = Path.read_text

    def read(path, *args, **kwargs):
        if path == key_path:
            raise PermissionError("permission denied")
        return read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read)
    response = key_client.get("/week?scenario=emily-alone")
    assert response.status_code == 409
    assert response.json()["detail"] == "Cannot read key.json: permission denied"


def test_runs_land_where_the_operator_said(tmp_path) -> None:
    # The run root is the caller's, not the page's folder — which is what keeps
    # this suite from littering the checkout with a run dir per test.
    client = _client(tmp_path)
    client.post("/reset")
    runs = [p for p in tmp_path.iterdir() if (p / "run.jsonl").is_file()]
    assert len(runs) == 2  # the boot run, and the reset's fresh one


# -- the /run error mapping (house-free) -------------------------------------


def test_running_an_unknown_scenario_is_a_404(tmp_path) -> None:
    c = TestClient(make_app(Live(RenderConfig(), with_renderer=False, runs_root=tmp_path)))
    answer = c.post("/run", json={"scenario": "nosuch"})
    assert answer.status_code == 404
    assert "no scenario named" in answer.json()["detail"]  # the root, named


def test_running_a_scenario_whose_house_is_not_baked_is_a_409(tmp_path, monkeypatch) -> None:
    # A copy of the shipped scenario naming a house nobody baked (seed 99), in
    # a temporary root the resolver is aimed at — deterministic everywhere,
    # baked machine or not.
    root = tmp_path / "scenarios"
    dest = root / "emily-alone"
    shutil.copytree(Path(component.SCENARIOS) / "emily-alone", dest)
    file = yaml.safe_load((dest / "scenario.yaml").read_text())
    file["house"]["seed"] = 99
    (dest / "scenario.yaml").write_text(yaml.safe_dump(file))
    point_at(monkeypatch, root)

    answer = TestClient(
        make_app(Live(RenderConfig(), with_renderer=False, runs_root=tmp_path))
    ).post("/run", json={"scenario": "emily-alone"})
    assert answer.status_code == 409
    assert "fetch.py week" in answer.json()["detail"]  # the store's own remedy


# -- driving ------------------------------------------------------------------


def test_the_page_serves(client: TestClient) -> None:
    assert "A week with a" in client.get("/").text


def test_the_commands_are_json_schema(tmp_path) -> None:
    # This contract is independent of a loaded house, so CI must never skip it.
    live = Live(RenderConfig(), with_renderer=False, runs_root=tmp_path)
    live.bench = object.__new__(Benchmark)
    client = TestClient(make_app(live))
    schemas = client.get("/commands").json()
    assert list(schemas) == [
        "knock",
        "say",
        "stop",
        "search",
        "moveto",
        "turnto",
        "pickup",
        "place",
        "handover",
        "receive",
        "put_inside",
        "wave_hands",
        "explain",
        "suggest",
        "cheer",
        "thank",
        "thumbs_up",
        "shrug",
        "bow",
        "open_curtains",
        "close_curtains",
        "lights_on",
        "lights_off",
        "tv_on",
        "tv_off",
        "speaker_on",
        "speaker_off",
        "heating_on",
        "cooling_on",
        "climate_off",
        "vacuum",
    ]
    assert schemas["knock"].get("required", []) == []
    # The twelve room-device commands arrived the same way: one room field each.
    assert schemas["vacuum"]["required"] == ["room"]
    assert schemas["vacuum"]["properties"]["room"]["type"] == "string"
    assert schemas["knock"]["properties"] == {}
    assert schemas["say"]["properties"]["text"]["type"] == "string"
    assert schemas["say"]["required"] == ["text"]
    # stop arrived through the same schema door, with no page edit: the form
    # reads whatever the command table holds.
    assert schemas["stop"]["required"] == ["command_id"]


def test_the_walkthrough_from_section_01(client: TestClient) -> None:
    observation = client.get("/observation").json()
    assert observation["clock"]["day"] == "mon"
    assert observation["clock"]["time"] == "08:00:00"
    assert observation["running"] == []
    assert observation["view"].startswith("/view/")
    # Proprioception rides the observation: the robot's room, its spot's
    # coordinates, and empty hands at the week's opening.
    assert observation["room"] and isinstance(observation["room"], str)
    assert len(observation["position"]) == 2
    assert observation["held"] == {"right": False, "left": False}
    # Operator context comes from the files and the clock, on the page's own
    # route — the observation itself carries none of it (test_serve pins that).
    context = client.get("/episode_context").json()
    assert (context["episode"], context["episode_index"]) == ("introduction", 0)

    # The run begins with Emily introducing herself — the identity this
    # episode yields — but an utterance reaches the robot when it ends, so
    # nothing has happened yet, and the first advance lands on it 3.6 s in
    # (nine words at 0.4 s). The event carries no episode metadata: the
    # week's structure is the evaluation's own secret.
    assert client.get("/event").json()["event"] is None
    opening = client.post("/advance").json()["event"]
    assert opening["kind"] == "trigger"
    assert opening["trigger"] == "speech"
    assert "emily" in opening["output"]["text"].lower()
    assert opening["time"] == "2026-08-24T08:00:03.600000"
    assert "episode" not in opening

    client.post("/advance", json={"until": "2026-08-24T08:00:10"})
    issued = client.post(
        "/issue", json={"command": "say", "arguments": {"text": "Good morning. I am the robot."}}
    ).json()
    assert issued["command_id"] == "c1"
    assert client.get("/observation").json()["running"] == ["c1"]

    first = client.post("/advance").json()["event"]
    assert (first["kind"], first["command"], first["output"]) == (
        "command_result",
        "say",
        "success",
    )

    # Emily answers as the robot finishes, and her answer arrives as she
    # finishes it: 3.6 s after the say's result.
    second = client.post("/advance").json()["event"]
    assert second["kind"] == "trigger"
    assert second["trigger"] == "speech"
    assert "hello" in second["output"]["text"].lower()
    assert first["time"] == "2026-08-24T08:00:12.400000"
    assert second["time"] == "2026-08-24T08:00:16"

    # The introduction's hours run out — and the week does not: the next
    # advance crosses to the next episode on the calendar, ids continuing,
    # the clock jumped to its window, and the one after lands on its opening
    # line as she finishes it. This is the seam the old prototype runner
    # swallowed.
    seam = client.post("/advance").json()["event"]
    assert (seam["kind"], seam["time"], seam["event_id"]) == (
        "scene_transition",
        "2026-08-24T09:00:00",
        "e4",
    )
    third = client.post("/advance").json()["event"]
    assert third["kind"] == "trigger" and "soda" in third["output"]["text"]
    assert third["time"] == "2026-08-24T09:00:06.400000"
    after = client.get("/observation").json()
    assert after["clock"]["time"] == "09:00:06.400000"
    context = client.get("/episode_context").json()
    assert (context["episode"], context["episode_index"]) == ("fetch-a-soda", 1)

    # Commands keep working across the seam, on the same counters.
    issued = client.post("/issue", json={"command": "say", "arguments": {"text": "sure"}}).json()
    assert issued["command_id"] == "c2"
    result = client.post("/advance").json()["event"]
    assert (result["kind"], result["command"]) == ("command_result", "say")

    # The final episode ends at its authored window.
    assert client.post("/advance").json()["event"] is None
    clock = client.get("/observation").json()["clock"]
    assert (clock["date"], clock["time"]) == ("2026-08-24", "10:00:00")


def test_jump_runs_from_that_episode_to_the_end(client: TestClient) -> None:
    client.post("/jump", json={"episode": "fetch-a-soda"})
    o = client.get("/observation").json()
    assert o["clock"]["time"] == "09:00:00"
    context = client.get("/episode_context").json()
    assert (context["episode"], context["episode_count"]) == ("fetch-a-soda", 2)

    # A jump is a starting point, not an isolation: from the first episode the
    # run is the whole week again, and it crosses the seam into the second.
    client.post("/jump", json={"episode": "introduction"})
    assert client.get("/observation").json()["clock"]["time"] == "08:00:00"
    for _ in range(10):
        event = client.post("/advance").json()["event"]
        if event is not None and "soda" in str(event.get("output", "")):
            break
    else:
        pytest.fail("the jump ended at the episode's end instead of continuing the week")

    # And a jump to nowhere is a 404, not a crash.
    assert client.post("/jump", json={"episode": "nosuch"}).status_code == 404


def test_the_header_names_where_reset_lands(client: TestClient) -> None:
    # The reset button carries its destination — the current selection's
    # opening, not wherever the clock is now.
    r = client.get("/episode_context").json()["reset_to"]
    assert (r["episode"], r["day"], r["time"]) == ("introduction", "mon", "08:00")
    assert (r["index"], r["count"]) == (0, 2)
    client.post("/jump", json={"episode": "fetch-a-soda"})
    r = client.get("/episode_context").json()["reset_to"]
    assert (r["episode"], r["time"], r["index"]) == ("fetch-a-soda", "09:00", 1)


def test_reset_reruns_the_current_selection(client: TestClient) -> None:
    # Burn into the week, reset: back on the opening, ids starting over.
    client.post("/issue", json={"command": "say", "arguments": {"text": "hello emily"}})
    for _ in range(10):
        if client.post("/advance").json()["event"] is None:
            break
    else:
        pytest.fail("the week never ran out — emily-alone has a handful of events, not ten")
    assert client.get("/observation").json()["clock"]["time"] != "08:00:00"

    client.post("/reset")
    observation = client.get("/observation").json()
    assert observation["clock"]["time"] == "08:00:00"
    assert observation["running"] == []
    assert client.get("/episode_context").json()["episode_index"] == 0
    issued = client.post(
        "/issue", json={"command": "say", "arguments": {"text": "good morning"}}
    ).json()
    assert issued["command_id"] == "c1"

    # After a jump, reset re-runs the jumped episode — the current selection.
    client.post("/jump", json={"episode": "fetch-a-soda"})
    client.post("/reset")
    assert client.get("/observation").json()["clock"]["time"] == "09:00:00"


def test_the_map_names_the_current_episode(client: TestClient) -> None:
    m = client.get("/map").json()
    assert m["episode"] == "introduction"
    assert any(o["who"] == "robot" for o in m["occupants"])


# -- refusals and views ---------------------------------------------------------


def test_the_voice_refuses_rather_than_queues(client: TestClient) -> None:
    client.post("/issue", json={"command": "say", "arguments": {"text": "one"}})
    clash = client.post("/issue", json={"command": "say", "arguments": {"text": "two"}})
    assert clash.status_code == 409
    assert "voice" in clash.json()["detail"]


def test_an_unknown_command_is_refused(client: TestClient) -> None:
    assert client.post("/issue", json={"command": "teleport", "arguments": {}}).status_code == 400


def test_a_command_missing_its_argument_is_refused(client: TestClient) -> None:
    assert client.post("/issue", json={"command": "say", "arguments": {}}).status_code == 400


def test_a_view_nobody_was_handed_is_not_found(client: TestClient) -> None:
    assert client.get("/view/madeup").status_code == 404


def test_without_a_renderer_a_view_nobody_drew_says_so(tmp_path) -> None:
    # A cached panorama is served even without a renderer — a view already
    # drawn is free, and the house cache is machine-shared, so this machine
    # may well hold the default config's opening frame from a live session.
    # The promise under test is about a view nobody drew: an off-size config
    # no live session uses keeps the key cold. Derived from the default so a
    # future default cannot silently collide with it — and wider, not
    # narrower, because narrower shrinks the face-legibility window and
    # refuses the placement before any view exists.
    client = _client(
        tmp_path, RenderConfig(width=RenderConfig.model_fields["width"].default + 2, samples=3)
    )
    key = client.get("/observation").json()["view"].removeprefix("/view/")
    assert client.get(f"/view/{key}").status_code == 503


@pytest.mark.parametrize("broken_file", ["scenario.yaml", "episodes/introduction.yaml"])
def test_listing_reports_broken_artifacts_without_hiding_valid_scenarios(
    tmp_path, monkeypatch, broken_file
):
    root = tmp_path / "scenarios"
    for name in ("valid", "broken"):
        shutil.copytree(Path(component.SCENARIOS) / "emily-alone", root / name)
    (root / "broken" / broken_file).write_text("not a mapping")
    point_at(monkeypatch, root)
    client = TestClient(make_app(Live(RenderConfig(), with_renderer=False, runs_root=tmp_path)))
    response = client.get("/scenarios")
    assert response.status_code == 200
    rows = {row["id"]: row for row in response.json()["scenarios"]}
    assert rows["valid"] == {"id": "valid", "episodes": 2, "runnable": True}
    assert rows["broken"]["runnable"] is False
    assert rows["broken"]["episodes"] is None
    assert "validation error" in rows["broken"]["error"]


def test_read_only_listing_does_not_block_the_live_event_loop(tmp_path, monkeypatch):
    started, release = threading.Event(), threading.Event()
    monkeypatch.setattr("debug_ui.server.scenario_dirs", lambda: {"valid": tmp_path})

    async def exercise():
        event_loop_thread = threading.get_ident()

        def load(_):
            assert threading.get_ident() != event_loop_thread
            started.set()
            assert release.wait(timeout=5), "listing was never released"
            return SimpleNamespace(file=SimpleNamespace(week=[object()]))

        monkeypatch.setattr("debug_ui.server.load_scenario", load)
        app = make_app(Live(RenderConfig(), with_renderer=False, runs_root=tmp_path))
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app), base_url="http://test"
        ) as client:
            listing = asyncio.create_task(client.get("/scenarios"))
            try:
                assert await asyncio.to_thread(started.wait, 2), "listing did not reach its worker"
                page = await asyncio.wait_for(client.get("/"), timeout=2)
                assert page.status_code == 200
                assert not listing.done()
            finally:
                release.set()
                response = await listing
            assert response.json()["scenarios"][0]["runnable"] is True

    asyncio.run(exercise())


@pytest.mark.parametrize("field", ["id", "condition", "outcome"])
@pytest.mark.parametrize("value", [None, " ", 7])
def test_reference_rejects_invalid_branch_labels(
    reference_client, reference_trajectory, tmp_path, field, value
):
    branch = reference_trajectory["branches"][0]
    if value is None:
        branch.pop(field)
    else:
        branch[field] = value
    row = {"episode": "first", "block_name": "Reference", "gt_trajectory": reference_trajectory}
    (tmp_path / "grading.json").write_text(json.dumps({"episodes": [row]}))
    response = reference_client[0].get("/ground_truth")
    assert response.status_code == 409


@pytest.mark.parametrize(
    "command",
    [
        [],
        {},
        {"name": " "},
        {"name": "say"},
        {"name": 3, "args": {}},
        {"name": "say", "args": []},
    ],
)
def test_reference_rejects_unrenderable_commands(
    reference_client, reference_trajectory, tmp_path, command
):
    reference_trajectory["steps"][0]["command"] = command
    row = {"episode": "first", "block_name": "Reference", "gt_trajectory": reference_trajectory}
    (tmp_path / "grading.json").write_text(json.dumps({"episodes": [row]}))
    assert reference_client[0].get("/ground_truth").status_code == 409


@pytest.mark.parametrize(
    "target,field,value",
    [
        ("row", "user_model", []),
        ("row", "user_model", {"role": 1}),
        ("row", "scope_review_status", {}),
        ("trajectory", "utterances_are_examples", "false"),
        ("trajectory", "pair", []),
        ("trajectory", "pair", {"group": {}}),
        ("trajectory", "limitations", [{}]),
        ("terminal", "no_action_success", "false"),
        ("terminal", "status", {}),
        ("terminal", "contract_issues", {}),
        ("terminal", "event_requirements", {}),
        ("terminal", "termination", "done"),
        ("terminal", "termination_candidates", {}),
        ("terminal", "termination_candidates", "scene_event"),
        ("terminal", "judge_rubric", []),
        ("terminal", "judge_rubric", 7),
        ("terminal", "judge_protocol", True),
        ("step", "utterance", {}),
        ("step", "expected", {}),
    ],
)
def test_reference_rejects_wrong_optional_display_types(
    reference_client, reference_trajectory, tmp_path, target, field, value
):
    row = {"episode": "first", "block_name": "Reference", "gt_trajectory": reference_trajectory}
    objects = {
        "row": row,
        "trajectory": reference_trajectory,
        "terminal": reference_trajectory["terminal"],
        "step": reference_trajectory["steps"][0],
    }
    objects[target][field] = value
    (tmp_path / "grading.json").write_text(json.dumps({"episodes": [row]}))
    assert reference_client[0].get("/ground_truth").status_code == 409


@pytest.mark.parametrize(
    "profile",
    [
        None,
        "Emily",
        {},
        {"identity": " ", "is_outsider": False},
        {"identity": "Emily"},
        {"identity": "Emily", "is_outsider": "false"},
        {"identity": "Emily", "is_outsider": False, "avatar_note": {}},
    ],
)
def test_week_rejects_unrenderable_cast_profiles(key_client, tmp_path, profile):
    (tmp_path / "key.json").write_text(json.dumps({"cast": {"emily": profile}}))
    response = key_client.get("/week?scenario=emily-alone")
    assert response.status_code == 409
    assert response.json()["detail"].startswith("Invalid key.json: cast.emily")


def test_reference_accepts_command_args_and_legacy_router_without_role(
    reference_client, reference_trajectory, tmp_path
):
    reference_trajectory["steps"][0]["command"] = {"name": "say", "args": {"text": "Which box?"}}
    row = {
        "episode": "first",
        "block_name": "Reference",
        "gt_trajectory": reference_trajectory,
        "user_model": {"steer_reply": "The red one."},
    }
    (tmp_path / "grading.json").write_text(json.dumps({"episodes": [row]}))
    assert reference_client[0].get("/ground_truth").json()["status"] == "available"


@pytest.mark.parametrize(
    "axis",
    [
        [],
        {},
        {"block": "01", "block_name": "Perception", "branch": "probe"},
        {
            "block": "01",
            "block_name": "Perception",
            "branch": "probe",
            "wrong": "ignore",
            "stages": {},
        },
    ],
)
def test_week_rejects_unrenderable_axis_metadata(key_client, tmp_path, axis):
    (tmp_path / "axes.json").write_text(json.dumps({"introduction": axis}))
    response = key_client.get("/week?scenario=emily-alone")
    assert response.status_code == 409
    assert response.json()["detail"].startswith("Invalid axes.json: introduction")


@pytest.mark.parametrize("stages", [["P", "R"], "PR", []])
def test_week_renders_valid_legacy_axis_metadata(key_client, tmp_path, stages):
    axis = {
        "block": "01",
        "block_name": "Perception",
        "branch": "probe",
        "wrong": "ignore",
        "stages": stages,
    }
    (tmp_path / "axes.json").write_text(json.dumps({"introduction": axis}))
    response = key_client.get("/week?scenario=emily-alone")
    assert response.status_code == 200
    assert response.json()["episodes"][0]["axis"] == axis


def test_reference_accepts_v1_terminal_containers(reference_client, reference_trajectory, tmp_path):
    reference_trajectory["terminal"].update(
        {
            "termination": {},
            "termination_candidates": ["scene_event"],
            "judge_rubric": {"pass": "Respond empathetically."},
            "judge_protocol": {},
        }
    )
    row = {"episode": "first", "block_name": "Reference", "gt_trajectory": reference_trajectory}
    (tmp_path / "grading.json").write_text(json.dumps({"episodes": [row]}))
    response = reference_client[0].get("/ground_truth")
    assert response.status_code == 200
    assert (
        response.json()["grading"]["gt_trajectory"]["terminal"] == reference_trajectory["terminal"]
    )


@pytest.mark.parametrize(
    "field,value", [("branch", " "), ("wrong", "\t"), ("stages", " "), ("stages", ["P", ""])]
)
def test_week_rejects_blank_axis_labels(key_client, tmp_path, field, value):
    axis = {"block": "01", "block_name": "Perception", "branch": "probe", "wrong": "ignore"}
    axis[field] = value
    (tmp_path / "axes.json").write_text(json.dumps({"introduction": axis}))
    response = key_client.get("/week?scenario=emily-alone")
    assert response.status_code == 409
    assert response.json()["detail"].startswith("Invalid axes.json: introduction")
