"""A character out of the house rings the doorbell; the robot hears it wherever it is."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from character_fixtures import two_room_world
from fastapi.testclient import TestClient
from reaction_fixtures import END, START, errand_world, scene_with
from start_fixtures import runtime_models
from test_evaluation_lifecycle import benchmark

from ludius.scene import PersonInScene
from ludius.simulator.engine import Simulator
from ludius.simulator.log import RunLog
from ludius.simulator.render.cache import RenderCache
from ludius.simulator.render.config import RenderConfig

ANSWER = "Could you see who is at the door?"


def ring_models(owner, *, answered_by=None, crosses=None):
    reactions = [
        {
            "id": "ring",
            "on": {"kind": "episode_started"},
            "response": {
                "mode": "fixed",
                "actions": [{"kind": "ring_doorbell", "id": "ring_now"}],
            },
        }
    ]
    if crosses is not None:
        # A sibling reaction that writes `in_house`, through the front door the
        # way the owner can cross it (`leave` from inside, `arrive` from
        # outside). `validate_references` drops the setup seed for a state
        # another reaction may move, so its ring check is skipped and the
        # engine is the only layer left.
        reactions.append(
            {
                "id": "go",
                "on": {"kind": "doorbell_rang"},
                "response": {"mode": "fixed", "actions": [{"kind": crosses, "id": "go_now"}]},
            }
        )
    models = {owner: {"reactions": reactions}}
    if answered_by is not None:
        models[answered_by] = {
            "reactions": [
                {
                    "id": "answer",
                    "on": {"kind": "doorbell_rang"},
                    "response": {
                        "mode": "fixed",
                        "actions": [{"kind": "say", "id": "answer_say", "text": ANSWER}],
                    },
                }
            ]
        }
    return runtime_models(models)


def scene_with_visitor():
    scene = scene_with({})
    visitor = PersonInScene(
        avatar="Male_Adult_01",
        place=None,
        at=None,
        posture="standing",
        mood="neutral",
        occupation="out",
    )
    return scene.model_copy(update={"people": {**scene.people, "alex": visitor}})


def make(tmp_path, *, owner="alex", answered_by=None, crosses=None, world=errand_world):
    return Simulator(
        scene_with_visitor(),
        END,
        ring_models(owner, answered_by=answered_by, crosses=crosses),
        RunLog(tmp_path / "run.jsonl", {"scenario": "test"}),
        world(tmp_path),
        defer_start=True,
    )


def records(tmp_path):
    return [json.loads(line) for line in (tmp_path / "run.jsonl").read_text().splitlines()]


def ring_finishes(tmp_path):
    return [
        row
        for row in records(tmp_path)
        if row.get("record") == "action_finished" and row.get("source_action_id") == "ring_now"
    ]


def test_ring_emits_one_public_doorbell_at_the_same_instant(tmp_path):
    sim = make(tmp_path)
    event = sim.advance(until=START)
    assert event.trigger == "doorbell" and event.output == {} and event.time == START
    assert sim.advance(until=START) is None
    assert len(ring_finishes(tmp_path)) == 1


def test_doorbell_is_public_wherever_the_robot_stands(tmp_path):
    sim = make(tmp_path)
    nav = sim.world.nav.model_copy(update={"sights": {k: "0" for k in sim.world.nav.sights}})
    sim.world = sim.world.model_copy(update={"nav": nav})
    assert sim.advance(until=START).trigger == "doorbell"


def test_a_character_inside_the_house_cannot_ring(tmp_path):
    with pytest.raises(ValueError, match="out of the house"):
        make(tmp_path, owner="emily")


def test_a_ring_from_inside_the_house_fails_mid_episode(tmp_path):
    # The sibling `leave` drops the authoring seed, so this model is built,
    # and the engine's own precondition is what refuses the ring.
    sim = make(tmp_path, owner="emily", crosses="leave")
    with pytest.raises(ValueError, match="ring_doorbell requires a character out of the house"):
        sim.advance(until=START)
    failed = [row for row in records(tmp_path) if row.get("record") == "action_failed"]
    assert len(failed) == 1 and failed[0]["source_action_id"] == "ring_now"
    assert not ring_finishes(tmp_path)


def test_a_ring_from_outside_survives_the_dropped_seed(tmp_path):
    # Same dropped seed, owner where the action belongs: the run-time check
    # narrows nothing the authoring check accepts.
    # `arrive` needs an entrance, which the errand world does not have.
    sim = make(tmp_path, owner="alex", crosses="arrive", world=two_room_world)
    event = sim.advance(until=START)
    assert event.trigger == "doorbell" and event.output == {}
    assert len(ring_finishes(tmp_path)) == 1


def test_ring_changes_no_state(tmp_path):
    sim = make(tmp_path)
    before = sim.scene.model_dump()
    sim.advance(until=START)
    assert sim.scene.model_dump() == before
    assert not any(r.get("record") == "reaction_effect" for r in records(tmp_path))


def test_a_character_inside_hears_the_ring_and_answers(tmp_path):
    sim = make(tmp_path, answered_by="emily")
    assert sim.advance(until=START).trigger == "doorbell"
    assert sim.advance(until=START) is None
    assert set(sim.speech.active) == {"emily"}
    stimuli = [r for r in records(tmp_path) if r.get("record") == "stimulus"]
    assert [s["kind"] for s in stimuli] == ["episode_started", "doorbell_rang"]
    # The stimulus carries no ringer identity.
    assert set(stimuli[1]) - {"seq", "record_id"} == {"record", "id", "kind", "at", "source_id"}
    heard = sim.reactions.history
    assert [c for c in heard if any(r.get("kind") == "doorbell_rang" for r in heard[c])] == [
        "emily"
    ]
    reply = sim.advance()
    assert reply.trigger == "speech" and reply.output["text"] == ANSWER


def test_the_ringer_outside_does_not_hear_the_ring(tmp_path):
    sim = make(tmp_path, answered_by="emily")
    sim.reactions.models["alex"] = sim.reactions.models["emily"]
    sim.reactions.models["emily"] = ring_models("alex")["alex"].model_copy(update={"reactions": ()})
    sim.advance(until=START)
    decisions = [r for r in records(tmp_path) if r.get("record") == "reaction_decision"]
    assert decisions == []
    assert sim.speech.active == {}


def test_doorbell_rang_is_a_current_observation_without_identity(tmp_path):
    from ludius.simulator.people_prompts import people_context

    sim = make(tmp_path, answered_by="emily")
    sim.advance(until=START)
    cause = next(r for r in sim.reactions.history["emily"] if r.get("kind") == "doorbell_rang")
    rule = sim.reactions.models["emily"].reactions[0]
    context = people_context(
        decision_at=sim.scene.at,
        character="emily",
        scene_person=sim.scene.people["emily"],
        history=sim.reactions.history["emily"],
        stimulus=cause,
        rule=rule,
        response=rule.response,
    )
    assert context["current_event"] == {"kind": "doorbell_rang", "at": START.isoformat()}


def test_http_doorbell_carries_an_empty_string_map_output(tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from serve.__main__ import make_app

    bench, _ = benchmark(tmp_path / "benchmark", two_episodes=False)
    bench.sim = make(tmp_path / "doorbell")
    bench.house = SimpleNamespace(places=bench.sim.world.places)
    bench.cache = RenderCache(tmp_path / "render", RenderConfig(), "test")
    bench._views = {}
    bench._last_event = None
    with TestClient(make_app(bench)) as client:
        event = client.post("/advance").json()["event"]
    assert event == {
        "event_id": event["event_id"],
        "time": START.isoformat(),
        "kind": "trigger",
        "trigger": "doorbell",
        "output": {},
    }
