"""Starting an episode is an internal event using ordinary authored actions."""

from datetime import timedelta

import pytest
from reaction_fixtures import END, START, errand_world, scene_with
from test_reactions import records

from ludius.episodes.model import Episode
from ludius.simulator.engine import Simulator
from ludius.simulator.log import RunLog


def episode(*, silent=False):
    return Episode.model_validate(
        {
            "id": "start-test",
            "setup": {"robot": {"place": "hall", "facing": "emily"}},
            "user_models": {}
            if silent
            else {
                "emily": {
                    "reactions": [
                        {
                            "id": "request",
                            "on": {"kind": "episode_started"},
                            "response": {
                                "mode": "fixed",
                                "actions": [
                                    {
                                        "id": "original-request",
                                        "kind": "say",
                                        "text": "Bring the cup.",
                                    }
                                ],
                            },
                        }
                    ]
                }
            },
        }
    )


def test_start_runs_once_with_authored_action_id(tmp_path):
    ep = episode()
    sim = Simulator(
        scene_with({}),
        END,
        ep.user_models,
        RunLog(tmp_path / "run.jsonl", {}),
        world=errand_world(tmp_path),
    )
    assert sim.event() is None
    assert sim.advance(until=START) is None
    event = sim.advance()
    assert event.output["text"] == "Bring the cup."
    assert sim.reactions.completed == {"request"}
    assert sim.advance(until=event.time + timedelta(seconds=1)) is None
    rows = records(sim)
    assert len([r for r in rows if r.get("kind") == "episode_started"]) == 1
    assert [r["source_action_id"] for r in rows if r["record"] == "action_finished"] == [
        "original-request"
    ]


def test_silent_episode_accepts_commands_without_an_opening(tmp_path):
    ep = episode(silent=True)
    sim = Simulator(
        scene_with({}),
        END,
        ep.user_models,
        RunLog(tmp_path / "run.jsonl", {}),
        world=errand_world(tmp_path),
    )
    assert sim.event() is None
    sim.issue("say", {"text": "Anyone home?"})
    assert sim.advance().command == "say"
    assert sim.advance() is None


def test_old_opening_field_is_rejected():
    data = episode(silent=True).model_dump(mode="json")
    data["opens"] = {"trigger": "speech", "person": "emily", "text": "hi", "emotion": "neutral"}
    with pytest.raises(ValueError, match="opens"):
        Episode.model_validate(data)
