"""Character door actions share the physical door used by knock and hearing."""

from __future__ import annotations

from datetime import timedelta

import pytest
from test_doors import leaf
from test_reaction_transitions import knock_sim
from test_reactions import records

from ludius.episodes.reactions import UserModel
from ludius.simulator.commands import utterance_seconds


def _open_then_say(tmp_path):
    sim = knock_sim(tmp_path)
    data = sim.reactions.models["emily"].model_dump(mode="json")
    data["reactions"][0]["response"]["actions"] = [
        {"kind": "open_door", "room_id": "bedroom"},
        {"kind": "say", "text": "Why are you here?", "emotion": "neutral"},
    ]
    sim.reactions.models["emily"] = UserModel.model_validate(data)
    return sim


def test_open_door_finishes_before_the_next_speech_action(tmp_path):
    sim = _open_then_say(tmp_path)
    sim.issue("knock", {})
    knock = sim.advance()

    midpoint = knock.time + timedelta(seconds=0.5)
    assert sim.advance(until=midpoint) is None
    assert sim.scene.closed_doors == (leaf().id,)

    reply = sim.advance()
    assert reply.output["text"] == "Why are you here?"
    assert reply.time == knock.time + timedelta(seconds=2.6)
    assert sim.scene.closed_doors == ()

    actions = [
        row
        for row in records(sim)
        if row["record"] == "action_started" and row.get("reaction_id") != "initial-instruction"
    ]
    assert [row["action"]["kind"] for row in actions] == ["open_door", "say"]
    assert any(row["record"] == "reaction_effect" for row in records(sim))


def test_open_door_failure_stops_the_remaining_sequence(tmp_path):
    sim = _open_then_say(tmp_path)
    sim.issue("knock", {})
    knock = sim.advance()
    sim.advance(until=knock.time + timedelta(seconds=0.5))
    sim.scene = sim.scene.model_copy(update={"closed_doors": ()})

    with pytest.raises(RuntimeError, match="already open"):
        sim.advance()

    assert any(row["record"] == "action_failed" for row in records(sim))
    assert not any(
        row["record"] == "utterance_started" and row.get("text") == "Why are you here?"
        for row in records(sim)
    )
    assert "reply" not in sim.reactions.completed
    assert not sim.reactions.busy


def test_door_completion_at_episode_end_lands_before_sequence_stops(tmp_path):
    sim = _open_then_say(tmp_path)
    sim.issue("knock", {})
    knock = sim.advance()
    sim.ending.ends_at = knock.time + timedelta(seconds=1)

    assert sim.advance() is None

    assert sim.scene.closed_doors == ()
    assert not sim.reactions.busy
    assert [
        row["record"]
        for row in records(sim)
        if row["record"] in {"action_finished", "action_interrupted"}
        and row.get("reaction_id") != "initial-instruction"
    ] == ["action_finished"]
    assert any(row["record"] == "sequence_cancelled" for row in records(sim))
    assert not any(
        row["record"] == "utterance_started" and row.get("text") == "Why are you here?"
        for row in records(sim)
    )


def test_open_door_room_must_be_reachable_from_the_character(tmp_path):
    sim = _open_then_say(tmp_path)
    data = sim.reactions.models["emily"].model_dump(mode="json")
    data["reactions"][0]["response"]["actions"][0]["room_id"] = "kitchen"
    model = UserModel.model_validate(data)

    with pytest.raises(KeyError, match="within reach"):
        sim.reactions.models["emily"] = model
        sim.issue("knock", {})
        sim.advance()
        sim.advance()


def test_door_sweep_failure_at_completion_records_failed_action(tmp_path, monkeypatch):
    sim = _open_then_say(tmp_path)
    sim.issue("knock", {})
    knock = sim.advance()
    sim.advance(until=knock.time + timedelta(seconds=0.5))

    def blocked(*args):
        raise ValueError("door sweep crosses floor body")

    monkeypatch.setattr("ludius.simulator.character_actions.validate_door_motion", blocked)
    with pytest.raises(ValueError, match="sweep crosses"):
        sim.advance()
    assert sim.scene.closed_doors == (leaf().id,)
    assert any(row["record"] == "action_failed" for row in records(sim))
    assert not sim.reactions.busy


def test_duplicate_door_completion_does_not_finish_following_speech(tmp_path):
    sim = _open_then_say(tmp_path)
    sim.issue("knock", {})
    knock = sim.advance()
    sim.advance(until=knock.time + timedelta(seconds=0.5))
    queued = next(item for item in sim._due if item.what == "action_finish")
    sim.enqueue(queued.what, queued.payload, queued.at)
    reply = sim.advance()
    assert reply.output["text"] == "Why are you here?"
    assert reply.time == knock.time + timedelta(seconds=1 + utterance_seconds("Why are you here?"))
    assert (
        len(
            [
                row
                for row in records(sim)
                if row["record"] == "action_finished" and row["action"]["kind"] == "open_door"
            ]
        )
        == 1
    )
    assert "emily" not in sim.speech.active
