"""Episode evaluation seals before the next authored scene becomes active."""

import json
from datetime import timedelta
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest
from reaction_fixtures import START, errand_world, scene_with
from start_fixtures import combine_models, initial_models

from ludius.capabilities import CommandInvalid, EpisodeOver
from ludius.capabilities.api import Benchmark
from ludius.episodes.model import Episode
from ludius.episodes.reactions import authored_action_ids
from ludius.house.devices import Devices
from ludius.simulator.commands import utterance_seconds
from ludius.simulator.log import RunLog
from ludius.simulator.people_prompts import HUMAN_MODEL


def episode(episode_id, opening, *, evaluation=None):
    return Episode.model_validate(
        {
            "id": episode_id,
            "people": [{"person": "emily", "at": "+0d 08:00-08:01", "occupation": "home"}],
            "termination": {"max_simulated_seconds": 10, "max_robot_commands": 20},
            "setup": {"robot": {"place": "hall", "at": "floor-2", "facing": "floor-1"}},
            "user_models": combine_models(
                initial_models(
                    person="emily",
                    text=opening,
                    emotion="neutral",
                    action_id=f"{episode_id}-opening",
                ),
                {},
            ),
            "evaluation": evaluation,
        }
    )


def benchmark(tmp_path, *, two_episodes=True, quiet=False, limits_seconds=10, commands=20):
    first = episode(
        "first",
        "hello",
        evaluation={
            "criteria": [
                {
                    "id": "stayed",
                    "template": "at_end",
                    "check": {"kind": "robot_in_room", "room_id": "hall"},
                }
            ]
        },
    )
    if quiet:
        first = first.model_copy(update={"user_models": {}})
    first = first.model_copy(
        update={
            "termination": first.termination.model_copy(
                update={"max_simulated_seconds": limits_seconds, "max_robot_commands": commands}
            )
        }
    )
    cutoff = START + timedelta(seconds=10)
    first_scene = scene_with({})
    second_scene = first_scene.model_copy(
        update={
            "at": cutoff,
            "robot": first_scene.robot.model_copy(update={"at": "floor-0"}),
        }
    )
    plan = [(SimpleNamespace(day="mon"), first, first_scene)]
    if two_episodes:
        second = episode("second", "next scene")
        plan.append((SimpleNamespace(day="tue"), second, second_scene))

    bench = Benchmark.__new__(Benchmark)
    bench._plan = plan
    bench.run_dir = Path(tmp_path)
    bench.log = RunLog(bench.run_dir / "run.jsonl", {"scenario": "test"})
    bench._world = errand_world(tmp_path)
    bench._character_profiles = {}
    bench._human_post = None
    bench._human_model = HUMAN_MODEL
    bench._next = 0
    bench._evaluations = []
    bench._pending_events = []
    bench._pending_transition = None
    bench._start()
    return bench, cutoff


def finish_opening(bench):
    bench.advance(until=max(line.ends_at for line in bench.sim.speech.active.values()))


@pytest.mark.parametrize("limit", [60, 120])
def test_authored_window_wins_over_longer_or_equal_time_budget(tmp_path, limit):
    bench, _ = benchmark(tmp_path, two_episodes=False, quiet=True, limits_seconds=limit)
    while bench.advance() is not None:
        pass
    assert bench.sim.scene.at == START + timedelta(minutes=1)
    assert bench.sim.ending.reason == "calendar_window"


def test_transition_seals_old_scene_and_cancels_future_command(tmp_path):
    bench, cutoff = benchmark(tmp_path)
    finish_opening(bench)
    bench.advance(until=cutoff - timedelta(seconds=1))
    command = bench.issue(
        {"command": "say", "arguments": {"text": "one two three four five six seven"}}
    )["command_id"]

    transition = bench.advance(until=cutoff)

    assert transition["kind"] == "scene_transition"
    assert transition["cancelled_command_ids"] == [command]
    assert bench.event() == transition
    assert bench.sim.scene.at == cutoff
    assert bench.sim.scene.robot.at == "floor-0"
    result = bench.evaluation_results()["episodes"][0]
    assert result["status"] == "pass"
    bundle = json.loads(Path(result["bundle_path"]).read_text())
    assert bundle["evidence_input"]["final_state"]["robot"]["at"] == "floor-2"
    assert bundle["evidence_input"]["final_state"]["running"] == []
    assert any(
        row["record"] == "command_interrupted"
        and row["command_id"] == command
        and row["reason"] == "episode_end"
        for row in bundle["evidence_input"]["records"]
    )
    with pytest.raises(CommandInvalid, match="initialize"):
        bench.issue({"command": "say", "arguments": {"text": "too early"}})
    assert bench.advance()["output"]["text"] == "next scene"


def test_final_state_ends_interrupted_character_speech_at_cutoff(tmp_path):
    bench, cutoff = benchmark(tmp_path, two_episodes=False)
    finish_opening(bench)
    bench.advance(until=cutoff - timedelta(seconds=1))
    bench.sim._start_speech("emily", "one two three four", "neutral", "script")
    bench.sim._commit()

    while bench.advance() is not None:
        pass

    result = bench.evaluation_results()["episodes"][0]
    bundle = json.loads(Path(result["bundle_path"]).read_text())
    assert (
        bundle["evidence_input"]["final_state"]["people"]["emily"]["speaking_until"]
        == cutoff.isoformat()
    )


def test_a_forfeit_seals_the_episode_at_the_clock(tmp_path):
    bench, cutoff = benchmark(tmp_path)
    finish_opening(bench)
    bench.advance(until=cutoff - timedelta(seconds=1))
    at = bench.sim.scene.at
    assert at < cutoff
    bench.forfeit()
    result = bench.evaluation_results()["episodes"][0]
    assert result["status"] == "forfeit"
    bundle = json.loads(Path(result["bundle_path"]).read_text())
    assert (bundle["termination"]["reason"], bundle["termination"]["at"]) == (
        "forfeit",
        at.isoformat(),
    )


def test_an_episode_that_has_ended_cannot_be_forfeited(tmp_path):
    bench, _cutoff = benchmark(tmp_path, two_episodes=False)
    while bench.advance() is not None:
        pass
    with pytest.raises(EpisodeOver, match="already ended"):
        bench.forfeit()


def test_an_episode_its_command_budget_ended_cannot_be_forfeited(tmp_path):
    bench, _cutoff = benchmark(tmp_path, commands=1)
    finish_opening(bench)
    with pytest.raises(CommandInvalid):
        bench.issue({"command": "teleport", "arguments": {}})
    assert bench.sim.ending.reason == "command_limit"
    with pytest.raises(EpisodeOver, match="already ended"):
        bench.forfeit()


def test_a_forfeit_interrupts_what_runs_and_the_log_ends_it_as_forfeit(tmp_path):
    bench, cutoff = benchmark(tmp_path)
    finish_opening(bench)
    bench.advance(until=cutoff - timedelta(seconds=1))
    command = bench.issue({"command": "say", "arguments": {"text": "one two three four"}})
    bench.forfeit()
    rows = [json.loads(line) for line in (Path(tmp_path) / "run.jsonl").read_text().splitlines()]
    [ended] = [row for row in rows if row.get("record") == "episode_ended"]
    assert ended["reason"] == "forfeit"
    assert any(
        row.get("record") == "command_interrupted"
        and row["command_id"] == command["command_id"]
        and row["reason"] == "episode_end"
        for row in rows
    )


def test_final_episode_seals_once(tmp_path):
    bench, _cutoff = benchmark(tmp_path, two_episodes=False)
    while bench.advance() is not None:
        pass
    result = bench.evaluation_results()["episodes"][0]
    path = Path(result["bundle_path"])
    frozen = path.read_bytes()

    assert result["status"] == "pass"
    assert bench.advance() is None
    assert path.read_bytes() == frozen
    # Sealed with what its ids are, for a judge that reads only ids.
    assert json.loads(frozen)["names"] == bench._world.names(bench.sim.scene)


def test_final_command_completion_is_returned_and_remains_current_event(tmp_path):
    bench, cutoff = benchmark(tmp_path, two_episodes=False)
    finish_opening(bench)
    bench.advance(until=cutoff - timedelta(seconds=utterance_seconds("hello")))
    command = bench.issue({"command": "say", "arguments": {"text": "hello"}})["command_id"]

    result = bench.advance()

    assert result["kind"] == "command_result"
    assert result["command_id"] == command
    assert bench.event() == result
    assert bench.evaluation_results()["episodes"][0]["bundle_path"] is not None


def test_midweek_command_completion_is_delivered_before_scene_transition(tmp_path):
    bench, cutoff = benchmark(tmp_path)
    finish_opening(bench)
    bench.advance(until=cutoff - timedelta(seconds=utterance_seconds("hello")))
    command = bench.issue({"command": "say", "arguments": {"text": "hello"}})["command_id"]

    result = bench.advance()

    assert result["kind"] == "command_result"
    assert result["command_id"] == command
    assert bench.event() == result
    assert bench.sim.scene.robot.at == "floor-2"

    transition = bench.advance()

    assert transition["kind"] == "scene_transition"
    assert bench.event() == transition
    assert bench.sim.scene.robot.at == "floor-0"


def test_authored_action_ids_are_unique_and_reach_speech_records(tmp_path):
    authored = episode("one", "hello")
    assert authored_action_ids(authored.user_models) == {"one-opening"}
    bench, _cutoff = benchmark(tmp_path, two_episodes=False)
    lifecycle = [
        row
        for row in (json.loads(line) for line in bench.log.path.read_text().splitlines())
        if row["record"].startswith("utterance_")
    ]
    assert lifecycle
    assert {row["source_action_id"] for row in lifecycle} == {"first-opening"}


def test_duplicate_authored_action_ids_fail():
    value = episode("one", "hello").model_dump(mode="json")
    initial = value["user_models"]["emily"]["reactions"]
    value["user_models"] = {
        "emily": {
            "reactions": [
                {
                    "id": "reply",
                    "on": {"kind": "speech_finished", "speaker": "robot", "heard_by": "emily"},
                    "response": {
                        "mode": "fixed",
                        "actions": [{"id": "one-opening", "kind": "say", "text": "reply"}],
                    },
                }
            ]
        }
    }
    value["user_models"]["emily"]["reactions"].extend(initial)
    with pytest.raises(ValueError, match="unique"):
        Episode.model_validate(value)


@pytest.mark.parametrize("bad_reference", ["action", "dialogue_partner"])
def test_benchmark_rejects_unknown_authored_reference_before_logging(
    tmp_path, monkeypatch, bad_reference
):
    from ludius.scenarios import model as scenarios
    from ludius.simulator.render.config import RenderConfig

    authored = episode(
        "bad",
        "hello",
        evaluation={
            "criteria": [
                {
                    "id": "closing",
                    "template": "all_conversation",
                    "check": {
                        "kind": "llm_rubric",
                        "facts": {"closing_action_ref": "missing"},
                        "rubric": [{"id": "stop", "requirement": "Stop after closing."}],
                    },
                }
            ]
        },
    )
    if bad_reference == "dialogue_partner":
        authored = authored.model_copy(
            update={
                "evaluation": None,
                "termination": authored.termination.model_copy(
                    update={"dialogue_partner": "missing", "max_dialogue_exchanges": 1}
                ),
            }
        )
    entries = (
        SimpleNamespace(day="mon", episode="good"),
        SimpleNamespace(day="fri", episode="bad"),
    )
    scenario = SimpleNamespace(
        validate_places=lambda *_args, **_kwargs: None,
        episodes={"good": episode("good", "hello"), "bad": authored},
        file=SimpleNamespace(week=entries, starts=START, id="test"),
        cast={},
    )
    # `Scenario`'s own checks, on a stand-in whose places pass and whose
    # entries compose to a bare scene.
    scenario.compose_entry = partial(scenarios.Scenario.compose_entry, scenario)
    scenario.validate = partial(scenarios.Scenario.validate, scenario)
    world = errand_world(tmp_path)
    house = SimpleNamespace(
        places=world.places,
        doors=world.doors,
        devices=Devices.bare(world.places.house_key, world.places.names()),
        floor_placements=None,
    )
    monkeypatch.setattr(scenarios, "compose", lambda *_args, **_kwargs: scene_with({}))

    with pytest.raises(ValueError, match=r"missing|dialogue partner"):
        Benchmark(scenario, house, RenderConfig(), tmp_path / "run", world)
    assert not (tmp_path / "run/run.jsonl").exists()
