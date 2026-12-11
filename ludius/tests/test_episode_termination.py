"""Execution budgets stop real scheduler work and retain the boundary evidence."""

import json
from datetime import timedelta

import pytest
from reaction_fixtures import START, errand_world, scene_with
from start_fixtures import runtime_models

from ludius.episodes.termination import HeardTermination, Termination
from ludius.simulator.engine import BadCommand, Simulator
from ludius.simulator.log import RunLog


def simulator(tmp_path, **limits):
    return Simulator(
        scene_with({}),
        START + timedelta(minutes=5),
        {},
        RunLog(tmp_path / "run.jsonl", {}),
        errand_world(tmp_path),
        termination=Termination(max_simulated_seconds=120, **limits),
    )


def test_time_budget_seals_at_120_seconds(tmp_path):
    sim = simulator(tmp_path, max_robot_commands=20)
    sim.advance()
    assert sim.scene.at == START + timedelta(seconds=120)
    assert sim.final_state is not None
    assert sim.ending.reason == "time_limit"


@pytest.mark.parametrize("name", ["", "   "])
def test_blank_termination_references_fail_at_authored_field(name):
    with pytest.raises(ValueError, match="action_ids"):
        HeardTermination(action_ids=(name,), grace_seconds=0)
    with pytest.raises(ValueError, match="dialogue_partner"):
        Termination(
            max_simulated_seconds=120,
            max_robot_commands=20,
            dialogue_partner=name,
            max_dialogue_exchanges=1,
        )


@pytest.mark.parametrize("observation", [None, 120])
def test_deadline_tie_retains_completed_observation(tmp_path, observation):
    sim = simulator(tmp_path, max_robot_commands=20, observation_seconds=observation)
    sim.advance()
    assert sim.ending.reason == ("time_limit" if observation is None else "observation_complete")


def test_refused_attempts_consume_budget_without_advancing_time(tmp_path):
    sim = simulator(tmp_path, max_robot_commands=2)
    for _ in range(2):
        with pytest.raises(BadCommand):
            sim.issue("does-not-exist", {})
    assert sim.ending.command_attempts == 2
    assert sim.final_state is not None
    assert sim.ending.reason == "command_limit"
    assert sim.scene.at == START


@pytest.mark.parametrize("next_command", ["say", "stop"])
def test_last_allowed_command_finishes_before_budget_seals(tmp_path, next_command):
    sim = simulator(tmp_path, max_robot_commands=1)
    command = sim.issue("say", {"text": "Thank you for telling me."})
    arguments = {"text": "One more."} if next_command == "say" else {"command_id": command}
    with pytest.raises(BadCommand, match="budget exhausted"):
        sim.issue(next_command, arguments)
    records = [json.loads(line) for line in (tmp_path / "run.jsonl").read_text().splitlines()]
    refused = [r for r in records if r["record"] == "refused"]
    assert len(refused) == 1
    assert refused[0]["arguments"] == arguments
    assert "budget exhausted" in refused[0]["why"]
    while sim.advance() is not None:
        pass
    assert not sim.scene.running
    assert sim.ending.command_attempts == 1
    assert sim.ending.reason == "command_limit"
    assert sim.scene.at > START


def test_command_limit_interrupts_unfinished_character_speech(tmp_path):
    sim = simulator(tmp_path, max_robot_commands=1)
    sim._start_speech(
        "emily", "These words continue well after the robot finishes.", "neutral", "long-line"
    )
    sim.issue("say", {"text": "Okay."})
    while sim.advance() is not None:
        pass
    utterance = next(u for u in sim.speech.utterances.values() if u.speaker == "emily")
    assert sim.ending.reason == "command_limit"
    assert utterance.status == "interrupted"
    assert sim.scene.at < utterance.ends_at


def test_exchange_counts_completed_heard_reply_not_opening(tmp_path):
    models = runtime_models(
        {
            "emily": {
                "reactions": [
                    {
                        "id": "reply",
                        "on": {"kind": "speech_finished", "speaker": "robot", "heard_by": "emily"},
                        "response": {
                            "mode": "fixed",
                            "max_uses": 3,
                            "actions": [{"kind": "say", "text": "Thank you."}],
                        },
                    }
                ]
            }
        }
    )
    sim = Simulator(
        scene_with({}),
        START + timedelta(minutes=5),
        models,
        RunLog(tmp_path / "run.jsonl", {}),
        errand_world(tmp_path),
        termination=Termination(
            max_simulated_seconds=120,
            max_robot_commands=20,
            dialogue_partner="emily",
            max_dialogue_exchanges=1,
        ),
    )
    sim.issue("say", {"text": "That sounds lovely."})
    while sim.advance() is not None:
        pass
    assert sim.ending.dialogue_exchanges == 1
    assert sim.ending.reason == "dialogue_limit"
    assert sim.final_state is not None
    assert sim.scene.at < START + timedelta(seconds=120)


@pytest.mark.parametrize("heard", [True, False])
@pytest.mark.parametrize("time_limit", [17, 120])
def test_disclosure_deadline_requires_actual_hearing(tmp_path, heard, time_limit):
    models = runtime_models(
        {
            "emily": {
                "reactions": [
                    {
                        "id": "disclose",
                        "on": {"kind": "episode_started"},
                        "response": {
                            "mode": "fixed",
                            "actions": [
                                {
                                    "kind": "say",
                                    "id": "fact",
                                    "text": "The cookbook belongs to me.",
                                },
                            ],
                        },
                    }
                ]
            }
        }
    )
    world = errand_world(tmp_path)
    scene = scene_with({})
    if not heard:
        from hearing_fixtures import separate_listener

        world, scene = separate_listener(world, scene)
        world = world.model_copy(update={"nav": world.nav.model_copy(update={"edges": ()})})
    sim = Simulator(
        scene,
        START + timedelta(minutes=5),
        models,
        RunLog(tmp_path / "run.jsonl", {}),
        world,
        termination=Termination(
            max_simulated_seconds=time_limit,
            max_robot_commands=20,
            after_heard=HeardTermination(action_ids=("fact",), grace_seconds=15),
        ),
    )
    while sim.advance() is not None:
        pass
    utterance = next(u for u in sim.speech.utterances.values() if u.source_action_id == "fact")
    if heard:
        assert sim.ending.reason == "disclosure_complete"
        assert sim.scene.at == utterance.ends_at + timedelta(seconds=15)
    else:
        assert sim.ending.reason == "time_limit"
        assert sim.scene.at == START + timedelta(seconds=time_limit)


@pytest.mark.parametrize("exhaust", [True, False])
def test_early_command_budget_does_not_complete_observation(tmp_path, exhaust):
    sim = simulator(tmp_path, max_robot_commands=1, observation_seconds=30)
    if exhaust:
        with pytest.raises(BadCommand):
            sim.issue("not-a-command", {})
    while sim.advance() is not None:
        pass
    records = [json.loads(line) for line in (tmp_path / "run.jsonl").read_text().splitlines()]
    completed = [r for r in records if r["record"] == "observation_completed"]
    assert bool(completed) is not exhaust
    if not exhaust:
        assert sim.scene.at == START + timedelta(seconds=30)
