"""The week's earlier scenes, as the control system is handed them.

The benchmark hands over the past and remembers nothing itself: what the robot
keeps of it is the control system's. These pin what `/history` promises: every
calendar entry before the running one, oldest first, as the robot acted
rightly in it, with no episode name.
"""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from ludius.capabilities import Benchmark
from ludius.history import as_text, before, record

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from serve import benchmark_router


def _scenario(root: Path, rows: list[dict], more: tuple = ()) -> SimpleNamespace:
    """`intro` on Monday and `probe` on Tuesday, then `more` as (day, episode)."""
    (root / "grading.json").write_text(json.dumps({"episodes": rows}))
    week = [
        SimpleNamespace(day=day, episode=name)
        for day, name in (("mon", "intro"), ("tue", "probe"), *more)
    ]

    def episode(start: int, place: str) -> SimpleNamespace:
        robot = SimpleNamespace(place=place)
        return SimpleNamespace(
            window=lambda: (start, start + 30), setup=SimpleNamespace(robot=robot)
        )

    return SimpleNamespace(
        root=root,
        file=SimpleNamespace(
            week=week,
            starts=date(2026, 9, 21),
            room_labels={"bedroom-1": "Theo's room"},
        ),
        episodes={
            "intro": episode(7 * 60, "bedroom-1"),
            "probe": episode(20 * 60 + 5, "kitchen"),
            **{name: episode(9 * 60, "bedroom-1") for _, name in more},
        },
    )


INTRO = {
    "episode": "intro",
    "successful_dialogue": {
        "turns": [
            {"actor": "theo", "kind": "say", "text": "Keep the bedroom-1 door shut."},
            {"actor": "robot", "kind": "action", "text": "I close the bedroom-1 door."},
        ],
        "outcome": "The door is shut.",
    },
}
PROBE = {
    "episode": "probe",
    "successful_dialogue": {"turns": [{"actor": "aria", "kind": "say", "text": "Hi."}]},
}


def test_a_scene_is_its_day_time_place_and_turns_with_rooms_named(tmp_path):
    scenes = {
        name: part["said"] for name, part in record(_scenario(tmp_path, [INTRO, PROBE])).items()
    }
    assert scenes["intro"] == {
        "on": "2026-09-21",
        "at": "07:00",
        "place": "Theo's room",
        "turns": [
            {"speaker": "Theo", "kind": "say", "text": "Keep the Theo's room door shut."},
            {"speaker": "Robot", "kind": "action", "text": "I close the Theo's room door."},
        ],
    }
    assert scenes["probe"]["on"] == "2026-09-22"
    assert scenes["probe"]["at"] == "20:05"
    assert scenes["probe"]["place"] == "kitchen"


def test_an_episode_is_shown_only_the_entries_before_it(tmp_path):
    scenario = _scenario(tmp_path, [INTRO, PROBE])
    parts = record(scenario)
    assert before(scenario, parts, "intro") == []
    assert before(scenario, parts, "probe") == [parts["intro"]["said"]]


def _told(episode: str, story: str, follows: list[str]) -> dict:
    return {"episode": episode, "story": story, "follows": follows}


def test_a_story_is_shown_to_its_episode_and_to_those_that_follow_it(tmp_path):
    rows = [
        INTRO,
        _told("probe", "", []),
        _told("spill", "Theo spilled juice in bedroom-1.", []),
        _told("mop", "Aria went for the mop.", ["spill"]),
        _told("other", "Aria left early.", []),
    ]
    more = (("wed", "spill"), ("thu", "mop"), ("fri", "other"))
    scenario = _scenario(tmp_path, rows, more)
    parts = record(scenario)
    assert parts["spill"]["story"] == {
        "on": "2026-09-23",
        "at": "09:00",
        "place": "Theo's room",
        "turns": [{"kind": "story", "text": "Theo spilled juice in Theo's room."}],
    }
    assert as_text(parts["spill"]["story"]) == (
        "[Wednesday 2026-09-23 09:00, Theo's room]\nWhat happened: Theo spilled juice in Theo's room."
    )
    assert parts["probe"] == {"said": None, "story": None, "follows": []}
    assert before(scenario, parts, "mop") == [
        parts["intro"]["said"],
        parts["spill"]["story"],
        parts["mop"]["story"],
    ]
    assert before(scenario, parts, "other") == [parts["intro"]["said"], parts["other"]["story"]]


def test_an_entry_follows_only_entries_before_it(tmp_path):
    rows = [INTRO, _told("probe", "", ["spill"]), _told("spill", "Juice.", [])]
    with pytest.raises(ValueError, match=r"probe follows \['spill'\], which are not before it"):
        record(_scenario(tmp_path, rows, (("wed", "spill"),)))


def test_a_week_missing_a_dialogue_fails_before_any_run(tmp_path):
    with pytest.raises(ValueError, match=r"no successful_dialogue or story for \['probe'\]"):
        record(_scenario(tmp_path, [INTRO, {"episode": "probe"}]))


def test_a_turn_is_said_or_done(tmp_path):
    odd = {**PROBE, "successful_dialogue": {"turns": [{"actor": "aria", "kind": "x", "text": "?"}]}}
    with pytest.raises(ValueError, match="'say' or 'action'"):
        record(_scenario(tmp_path, [INTRO, odd]))


def _door(bench) -> TestClient:
    app = FastAPI()
    app.include_router(benchmark_router(lambda: bench))
    return TestClient(app)


def test_the_door_answers_the_running_episodes_past_without_its_name(tmp_path):
    scenario = _scenario(tmp_path, [INTRO, PROBE])
    bench = object.__new__(Benchmark)
    bench.scenario = scenario
    bench.history_record = record(scenario)
    bench._plan = [(scenario.file.week[1], None, None)]
    bench._next = 1
    answer = _door(bench).get("/history")
    assert answer.status_code == 200
    assert answer.json() == {"scenes": [bench.history_record["intro"]["said"]]}
    assert "intro" not in json.dumps(answer.json())


def test_a_run_built_without_the_past_refuses_to_answer(tmp_path):
    bench = object.__new__(Benchmark)
    bench.history_record = None
    assert _door(bench).get("/history").status_code == 409
