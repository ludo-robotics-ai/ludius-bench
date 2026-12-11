"""The same commands twice must produce the same log.

This is the one that catches hidden state — a counter that survives, a dict
iterated in insertion order, a mood that decays from wall-clock rather than from
the simulated clock. Everything in the log is compared except the wall clock,
which is recorded and not scored.

It renders nothing. The whole loop runs with the panorama never asked for, which
is what the lazy view URL makes possible and why this stays fast enough to run
on every change.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from baked import house_of

from ludius.capabilities import build


@pytest.fixture(autouse=True)
def _on_the_baked_house() -> None:
    # Every test here runs the shipped scenario, which wants its house.
    house_of("emily-alone")


SCRIPT = [
    {"command": "say", "arguments": {"text": "Good morning. I am the robot."}},
    {"command": "say", "arguments": {"text": "I will be around this week."}},
]


def _selector(_payload) -> dict:
    # The character selector is a model call; two live calls answer with two
    # response ids and timestamps, and can answer with two choices. What this
    # file compares is the simulator, so the selector is a fixed answer.
    return {"choices": [{"message": {"content": json.dumps({"choice_id": "acknowledge"})}}]}


def _run(run_dir: Path) -> list[dict]:
    benchmark = build("emily-alone", run_dir, with_renderer=False, human_post=_selector)
    for command in SCRIPT:
        benchmark.issue(command)
        # Drain to the end of what this command set off before issuing the next,
        # so the script does not depend on how many events a command produces.
        while benchmark.sim.pending:
            benchmark.advance()
    benchmark.advance()
    benchmark.scene_observation()
    return [json.loads(line) for line in (run_dir / "run.jsonl").read_text().splitlines()]


def _without_the_wall_clock(records: list[dict]) -> list[dict]:
    return [{k: v for k, v in record.items() if k != "wall_ms"} for record in records]


def test_two_runs_of_one_script_write_the_same_log(tmp_path) -> None:
    first = _run(tmp_path / "a")
    second = _run(tmp_path / "b")
    assert _without_the_wall_clock(first) == _without_the_wall_clock(second)


def test_the_log_opens_by_saying_which_run_it_was(tmp_path) -> None:
    records = _run(tmp_path / "a")
    identity = records[0]["identity"]
    assert records[0]["record"] == "run"
    assert identity["scenario"] == "emily-alone"
    assert identity["episodes"] == [
        {"day": "mon", "episode": "introduction"},
        {"day": "mon", "episode": "fetch-a-soda"},
    ]
    assert len(identity["house_key"]) == 16
    assert identity["house"]["generator"] == "infinigen-indoors"
    assert identity["render"]["width"] == 1920
    assert identity["speech"]["seconds_per_word"] == 0.40


def test_every_record_has_a_monotonic_sequence_and_unique_id(tmp_path) -> None:
    records = _run(tmp_path / "a")
    assert [record["seq"] for record in records] == list(range(len(records)))
    assert [record["record_id"] for record in records] == [
        f"r{index}" for index in range(len(records))
    ]


def test_every_event_carries_the_whole_scene(tmp_path) -> None:
    records = _run(tmp_path / "a")
    events = [r for r in records if r["record"] == "event"]
    assert events, "the script produced no events"
    for record in events:
        scene = record["scene"]
        # Unmasked: the mood is in here even though the robot only sees a face.
        assert scene["people"]["emily"]["mood"] in {
            "neutral",
            "joy",
            "sadness",
            "anger",
            "amazement",
            "disgust",
        }
        assert scene["house_key"]
        assert scene["at"] == record["event"]["time"]


def test_fresh_can_change_which_episodes_run(tmp_path) -> None:
    # fresh() shares the expensive things a rerun cannot change — the house
    # and the Blender session — which is exactly what a debug-page jump wants:
    # the selection is a range of the written week. first alone runs from
    # there to the end (a jump is a starting point, not an isolation);
    # first=last isolates one episode; omitting both keeps the current
    # selection; first=None is the whole week again.
    week = build("emily-alone", tmp_path / "r0", with_renderer=False)
    assert week.scene_observation()["clock"]["time"] == "08:00:00"

    suffix = week.fresh(tmp_path / "r1", first_episode="fetch-a-soda")
    assert suffix.scene_observation()["clock"]["time"] == "09:00:00"
    assert [e["episode"] for e in suffix.identity()["episodes"]] == ["fetch-a-soda"]
    whole_by_first = week.fresh(tmp_path / "r2", first_episode="introduction")
    assert [e["episode"] for e in whole_by_first.identity()["episodes"]] == [
        "introduction",
        "fetch-a-soda",
    ]

    one = week.fresh(tmp_path / "r3", first_episode="introduction", last_episode="introduction")
    assert [e["episode"] for e in one.identity()["episodes"]] == ["introduction"]

    kept = suffix.fresh(tmp_path / "r4")
    assert kept.scene_observation()["clock"]["time"] == "09:00:00"
    whole = suffix.fresh(tmp_path / "r5", first_episode=None)
    assert whole.scene_observation()["clock"]["time"] == "08:00:00"


def test_fresh_refuses_an_episode_the_week_does_not_place(tmp_path) -> None:
    week = build("emily-alone", tmp_path / "r0", with_renderer=False)
    with pytest.raises(KeyError, match="fetch-a-sandwich"):
        week.fresh(tmp_path / "r1", first_episode="fetch-a-sandwich")


def test_fresh_refuses_a_range_running_backwards(tmp_path) -> None:
    week = build("emily-alone", tmp_path / "r0", with_renderer=False)
    with pytest.raises(KeyError, match="before"):
        week.fresh(tmp_path / "r1", first_episode="fetch-a-soda", last_episode="introduction")


def test_a_second_run_will_not_write_into_the_first_ones_log(tmp_path) -> None:
    """Two runs in one file, each with its own "run" line, is unreadable."""
    _run(tmp_path / "a")
    with pytest.raises(FileExistsError, match="another run"):
        _run(tmp_path / "a")


def test_issuing_is_recorded_even_though_it_is_not_an_event(tmp_path) -> None:
    records = _run(tmp_path / "a")
    issued = [r for r in records if r["record"] == "issued"]
    assert [r["command"] for r in issued] == ["say", "say"]
    assert [r["command_id"] for r in issued] == ["c1", "c2"]
