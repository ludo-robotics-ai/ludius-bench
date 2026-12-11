"""Authored reactions and uninterrupted speech behavior."""

import json
from datetime import timedelta

import pytest
from pydantic import ValidationError
from reaction_fixtures import END, errand_world, scene_with
from start_fixtures import combine_models, initial_models, runtime_models

from ludius.episodes.model import Episode
from ludius.simulator.engine import Simulator
from ludius.simulator.log import RunLog


def authored():
    return {
        "id": "test",
        "setup": {"robot": {"place": "hall", "at": "floor-2", "facing": "floor-1"}},
        "user_models": combine_models(
            initial_models(person="emily", text="hello", emotion="neutral"),
            {
                "emily": {
                    "reactions": [
                        {
                            "id": "reply",
                            "on": {
                                "kind": "speech_finished",
                                "speaker": "robot",
                                "heard_by": "emily",
                            },
                            "response": {
                                "mode": "fixed",
                                "max_uses": 1,
                                "actions": [{"kind": "say", "text": "Thanks", "emotion": "joy"}],
                            },
                        }
                    ]
                }
            },
        ),
    }


def runtime(tmp_path, data=None):
    ep = Episode.model_validate(data or authored())
    return Simulator(
        scene_with({}),
        END,
        runtime_models(ep.user_models),
        RunLog(tmp_path / "run.jsonl", {}),
        world=errand_world(tmp_path),
    )


def records(sim):
    return [json.loads(line) for line in sim.log.path.read_text().splitlines()]


def test_normal_speech_finishes_and_reacts(tmp_path):
    sim = runtime(tmp_path)
    sim.advance(until=sim.scene.at + timedelta(seconds=1))
    sim.issue("say", {"text": "hello there"})
    assert sim.advance().output == "success"
    assert sim.advance().output["text"] == "Thanks"
    assert response_uses(sim) == {"reply": 1}
    finished = next(
        row
        for row in records(sim)
        if row["record"] == "action_finished" and row.get("reaction_id") == "reply"
    )
    assert finished["action"]["kind"] == "say"


def test_stopped_speech_has_no_completed_observation(tmp_path):
    sim = runtime(tmp_path)
    sim.advance(until=sim.scene.at + timedelta(seconds=1))
    command = sim.issue("say", {"text": "hello there my name is robot"})
    sim.issue("stop", {"command_id": command})
    sim.advance()
    sim.advance()
    assert sim.advance() is None
    assert sim.reactions.uses.get("reply", 0) == 0
    assert any(
        r["record"] == "utterance_interrupted" and r["speaker"] == "robot" for r in records(sim)
    )
    assert not any(
        r.get("kind") == "heard" and r.get("speaker") == "robot"
        for r in sim.reactions.history["emily"]
    )


def test_schema_rejects_legacy_and_dependency_cycles():
    data = authored()
    data["beats"] = []
    with pytest.raises(ValidationError):
        Episode.model_validate(data)
    data.pop("beats")
    data["user_models"]["emily"]["reactions"][0]["after"] = "reply"
    with pytest.raises(ValidationError, match="cycl"):
        Episode.model_validate(data)


def test_after_action_requires_an_action_in_the_prerequisite():
    data = authored()
    rules = data["user_models"]["emily"]["reactions"]
    reply = next(r for r in rules if r["id"] == "reply")
    reply["after"] = next(r["id"] for r in rules if r["id"] != "reply")
    reply["after_action"] = "missing-action"
    with pytest.raises(ValidationError, match="after_action"):
        Episode.model_validate(data)


def test_busy_and_silence_leave_uses_available(tmp_path):
    data = authored()
    sim = runtime(tmp_path, data)
    cause = sim.reactions.stimulus(
        "speech_finished", "test-command", speaker="robot", heard_by=("emily",)
    )
    sim.reactions.dispatch(cause)
    assert response_uses(sim) == {}
    assert sim.reactions.history["emily"][-1]["decision"] == "deferred"
    sim.advance(until=sim.scene.at + timedelta(seconds=1))
    data["user_models"]["emily"]["reactions"][0]["response"]["actions"] = []
    silent = runtime(tmp_path / "silent", data)
    silent.advance(until=silent.scene.at + timedelta(seconds=1))
    silent.issue("say", {"text": "hello"})
    silent.advance()
    assert response_uses(silent) == {}
    assert silent.reactions.history["emily"][-1]["decision"] == "silence"


@pytest.mark.parametrize("wait_for_move", [False, True])
def test_a_reply_after_a_rule_follows_its_last_line_while_it_still_walks(tmp_path, wait_for_move):
    # Multi-party week w1: an opening that speaks and then walks off left the reply its line
    # calls for dependency_locked at the line's end, and nothing woke it again.
    data = {
        "id": "test",
        "setup": {"robot": {"place": "hall", "at": "floor-2", "facing": "floor-1"}},
        "user_models": {
            "emily": {
                "reactions": [
                    {
                        "id": "speaks-and-walks",
                        "on": {"kind": "episode_started"},
                        "response": {
                            "mode": "fixed",
                            "actions": [
                                {"id": "walks-say", "kind": "say", "text": "I'm off to the desk."},
                                {"id": "walks-move", "kind": "move", "near": "the desk"},
                            ],
                        },
                    }
                ]
            },
            "mina": {
                "reactions": [
                    {
                        "id": "after-line",
                        "after": "speaks-and-walks",
                        "on": {"kind": "speech_finished", "speaker": "emily", "heard_by": "mina"},
                        "response": {
                            "mode": "fixed",
                            "max_uses": 1,
                            "actions": [
                                {"id": "after-say", "kind": "say", "text": "Ludi, the lamp."}
                            ],
                        },
                    }
                ]
            },
        },
    }
    if wait_for_move:
        data["user_models"]["mina"]["reactions"][0]["after_action"] = "walks-move"
    scene = scene_with({})
    mina = scene.people["emily"].model_copy(update={"avatar": "Female_Adult_05", "at": "floor-3"})
    scene = scene.model_copy(update={"people": {**scene.people, "mina": mina}})
    ep = Episode.model_validate(data)
    sim = Simulator(
        scene,
        END,
        runtime_models(ep.user_models),
        RunLog(tmp_path / "run.jsonl", {}),
        world=errand_world(tmp_path),
    )
    while sim.advance() is not None:
        pass
    rows = records(sim)
    assert not any(
        r.get("reaction_id") == "after-line" and r.get("decision") == "dependency_locked"
        for r in rows
    )
    assert any(
        r["record"] == "action_finished" and r.get("source_action_id") == "after-say" for r in rows
    )
    if wait_for_move:
        arrived = next(
            r
            for r in rows
            if r["record"] == "action_finished" and r.get("source_action_id") == "walks-move"
        )
        reply = next(
            r
            for r in rows
            if r["record"] == "action_started" and r.get("source_action_id") == "after-say"
        )
        assert reply["seq"] > arrived["seq"]
    assert ("speaks-and-walks", "walks-move") in sim.reactions.completed_actions


def test_a_held_own_reply_is_dropped_once_its_character_has_spoken_since(tmp_path):
    data = authored()
    data["user_models"]["emily"]["reactions"].append(
        {
            "id": "emily-own-reply",
            "on": {"kind": "speech_finished", "speaker": "robot", "heard_by": "emily"},
            "response": {"mode": "llm_select", "candidates": []},
        }
    )
    sim = runtime(tmp_path, data)
    sim.advance(until=sim.scene.at + timedelta(seconds=1))
    rule = next(r for r in sim.reactions.models["emily"].reactions if r.id == "emily-own-reply")
    cause = sim.reactions.stimulus(
        "speech_finished", "c-held", speaker="robot", heard_by=("emily",)
    )
    sim.reactions.pending[cause["id"]] = (cause, (("emily", rule),))
    sim.advance(until=sim.scene.at + timedelta(seconds=1))
    sim.speech.start("emily", "Welcome in.", "joy", "a-test", sim.scene.at + timedelta(seconds=2))
    sim.reactions.drain()
    assert sim.reactions.pending == {}
    assert any(
        r.get("reaction_id") == "emily-own-reply" and r.get("decision") == "superseded"
        for r in records(sim)
    )


def test_a_person_is_heard_from_where_a_move_set_off_until_the_walk_ends(tmp_path):
    # Multi-party week w1: Priya's move to the bathroom landed the instant her line ended, and
    # the robot's answer begun right then reached nobody.
    data = authored()
    data["user_models"]["emily"]["reactions"][0]["response"]["actions"] = [
        {"id": "walks-move", "kind": "move", "near": "the desk"},
        {"id": "walks-out", "kind": "leave"},
    ]
    scene = scene_with({})
    scene = scene.model_copy(
        update={"people": {"emily": scene.people["emily"].model_copy(update={"at": "floor-0"})}}
    )
    sim = Simulator(
        scene,
        END,
        runtime_models(Episode.model_validate(data).user_models),
        RunLog(tmp_path / "run.jsonl", {}),
        world=errand_world(tmp_path),
    )
    sim.advance(until=sim.scene.at + timedelta(seconds=1))
    sim.issue("say", {"text": "hello there"})
    sim.advance()
    set_off = sim.scene.at
    sim.advance(until=set_off + timedelta(seconds=0.5))
    # The move landed as she set off, freeing floor-0; she hears from it until the walk ends.
    moved = sim.scene.people["emily"].at
    assert moved != "floor-0"
    assert sim.hearing_scene().people["emily"].at == "floor-0"
    sim.advance(until=set_off + timedelta(seconds=10))
    finished = next(
        r
        for r in records(sim)
        if r["record"] == "action_finished" and r["source_action_id"] == "walks-move"
    )
    # `leave` waits for the walk: she is out only from the instant it ended.
    left = next(
        r
        for r in records(sim)
        if r["record"] == "action_started" and r["source_action_id"] == "walks-out"
    )
    assert left["at"] == finished["at"] > str(set_off + timedelta(seconds=0.5))
    assert sim.scene.people["emily"].place is None


def test_duplicate_cause_and_dependency_completion(tmp_path):
    data = authored()
    rules = data["user_models"]["emily"]["reactions"]
    rules[0]["response"]["actions"].append({"kind": "say", "text": "second"})
    rules.append({**rules[0], "id": "later", "after": "reply"})
    sim = runtime(tmp_path, data)
    sim.advance(until=sim.scene.at + timedelta(seconds=1))
    cause = sim.reactions.stimulus(
        "speech_finished", "c-test", speaker="robot", heard_by=("emily",)
    )
    sim.reactions.dispatch(cause)
    sim.reactions.dispatch(cause)
    assert sim.advance().output["text"] == "Thanks"
    assert response_uses(sim) == {"reply": 1}
    assert "reply" not in sim.reactions.completed
    assert sim.advance().output["text"] == "second"
    assert "reply" in sim.reactions.completed
    sim.advance(until=sim.scene.at + timedelta(seconds=1))
    assert response_completed(sim) == {"reply"}
    assert "later" not in sim.reactions.uses
    sim.issue("say", {"text": "next"})
    sim.advance()
    assert sim.advance().output["text"] == "Thanks"
    assert response_uses(sim) == {"reply": 1, "later": 1}


def test_episode_end_interrupts_sequence_without_unlocking(tmp_path):
    sim = runtime(tmp_path)
    sim.advance(until=sim.scene.at + timedelta(seconds=1))
    sim.issue("say", {"text": "hello"})
    sim.advance()
    sim.advance(until=sim.scene.at)
    sim.ending.ends_at = sim.scene.at + timedelta(seconds=0.1)
    sim.advance()
    assert not response_completed(sim)
    assert not sim.reactions.busy
    assert any(r["record"] == "action_interrupted" for r in records(sim))


@pytest.mark.parametrize(
    "edit", ["duplicate", "missing", "action", "parallel", "foreign_target", "self_listener"]
)
def test_invalid_authored_rules_fail_before_execution(tmp_path, edit):
    data = authored()
    rule = data["user_models"]["emily"]["reactions"][0]
    if edit == "duplicate":
        data["user_models"]["emily"]["reactions"].append(dict(rule))
    elif edit == "missing":
        rule["after"] = "absent"
    elif edit == "action":
        rule["response"]["actions"][0]["kind"] = "dance"
    elif edit == "parallel":
        rule["response"]["execution"] = "parallel"
    elif edit == "foreign_target":
        rule["response"]["actions"][0]["character"] = "someone"
    elif edit == "self_listener":
        rule["on"]["speaker"] = "emily"
    with pytest.raises(ValueError):
        runtime(tmp_path, data)


def test_runtime_ids_are_unique_across_episodes_in_one_log(tmp_path):
    ep = Episode.model_validate(authored())
    log = RunLog(tmp_path / "run.jsonl", {})
    a = Simulator(
        scene_with({}), END, runtime_models(ep.user_models), log, world=errand_world(tmp_path)
    )
    b = Simulator(
        scene_with({}), END, runtime_models(ep.user_models), log, world=errand_world(tmp_path)
    )
    assert set(a.speech.utterances).isdisjoint(b.speech.utterances)
    assert a.advance().event_id != b.advance().event_id
    assert a.reactions.history is not b.reactions.history
    assert len(b.speech.utterances) == 1
    assert b.reactions.uses == {"initial-instruction": 1}


def test_private_speaker_history_has_no_listener_eligibility(tmp_path):
    sim = runtime(tmp_path)
    sim.advance(until=sim.scene.at + timedelta(seconds=1))
    own = [r for r in sim.reactions.history["emily"] if r.get("speaker") == "emily"]
    assert own
    assert all(not ({"listeners", "heard_by", "first_failure_reason"} & row.keys()) for row in own)


def test_issue_logs_speech_runtime_error(tmp_path, monkeypatch):
    sim = runtime(tmp_path)

    def fail(*args):
        raise RuntimeError("speech setup failed")

    monkeypatch.setattr(sim.speech, "start", fail)
    with pytest.raises(RuntimeError, match="speech setup failed"):
        sim.issue("say", {"text": "hello"})
    assert any(
        r["record"] == "runtime_error" and r.get("operation") == "issue" for r in records(sim)
    )


def test_moved_condition_requires_rested_object_then_heard_report(tmp_path):
    from reaction_fixtures import errand_sim

    from ludius.episodes.reactions import UserModel

    data = authored()["user_models"]["emily"]
    data["reactions"][0]["conditions"] = [{"kind": "moved", "thing_kind": "cup"}]
    sim = errand_sim(tmp_path, {"emily": UserModel.model_validate(data)})
    sim.advance(until=sim.scene.at + timedelta(seconds=5))
    sim.issue("say", {"text": "on it"})
    assert sim.advance().command == "say"
    assert response_uses(sim) == {}
    sim.issue("pickup", {"target": "the cup"})
    assert sim.advance().command == "pickup"
    sim.issue("say", {"text": "carrying it"})
    assert sim.advance().command == "say"
    assert response_uses(sim) == {}
    sim.issue("place", {"target": "the shelf"})
    assert sim.advance().command == "place"
    assert response_uses(sim) == {}
    sim.issue("say", {"text": "done"})
    assert sim.advance().command == "say"
    assert sim.advance().output["text"] == "Thanks"


def test_user_model_owner_must_be_a_character(tmp_path):
    data = authored()
    model = data["user_models"].pop("emily")
    data["user_models"]["robot"] = model
    model["reactions"][0]["on"] = {
        "kind": "speech_finished",
        "speaker": "emily",
        "heard_by": "robot",
    }
    with pytest.raises(ValueError, match="owner"):
        runtime(tmp_path, data)


def test_no_next_action_starts_at_episode_end(tmp_path):
    data = authored()
    data["user_models"]["emily"]["reactions"][0]["response"]["actions"].append(
        {"kind": "say", "text": "must not start"}
    )
    sim = runtime(tmp_path, data)
    sim.advance(until=sim.scene.at + timedelta(seconds=1))
    sim.issue("say", {"text": "hello"})
    sim.advance()
    sim.advance(until=sim.scene.at)
    sim.ending.ends_at = sim.speech.active["emily"].ends_at
    assert sim.advance().output["text"] == "Thanks"
    assert sim.advance() is None
    assert sim.advance() is None
    assert [
        r["action"]["text"]
        for r in records(sim)
        if r["record"] == "action_started" and r.get("reaction_id") != "initial-instruction"
    ] == ["Thanks"]
    assert not sim.reactions.busy
    assert not sim.speech.active
    assert "reply" not in sim.reactions.completed

    started = [
        r
        for r in records(sim)
        if r["record"] == "action_started" and r.get("reaction_id") != "initial-instruction"
    ]
    for action in started:
        terminal = [
            r
            for r in records(sim)
            if r.get("action_id") == action["action_id"]
            and r["record"] in {"action_finished", "action_interrupted", "action_failed"}
        ]
        assert [r["record"] for r in terminal] == ["action_finished"]
        private_terminal = [
            r
            for r in sim.reactions.history["emily"]
            if r.get("action_id") == action["action_id"]
            and r["record"] in {"action_finished", "action_interrupted", "action_failed"}
        ]
        assert len(private_terminal) == 1
    assert len([r for r in records(sim) if r["record"] == "sequence_cancelled"]) == 1


def response_uses(sim):
    return {key: count for key, count in sim.reactions.uses.items() if key != "initial-instruction"}


def response_completed(sim):
    return sim.reactions.completed - {"initial-instruction"}


def test_holding_condition_requires_pickup_and_clears_after_placement(tmp_path):
    from reaction_fixtures import errand_sim

    from ludius.episodes.reactions import Holding, UserModel

    data = authored()["user_models"]["emily"]
    data["reactions"][0]["conditions"] = [
        {"kind": "holding", "actor": "robot", "thing_kind": "cup"}
    ]
    s = errand_sim(tmp_path, {"emily": UserModel.model_validate(data)})
    before = s.scene
    check = Holding(kind="holding", actor="robot", thing_kind="cup")
    assert not check.holds(s.scene, before)
    s.advance(until=s.scene.at + timedelta(seconds=5))
    s.issue("pickup", {"target": "the cup"})
    assert s.advance().output == "success"
    assert check.holds(s.scene, before)
    s.issue("say", {"text": "I have it"})
    s.advance()
    assert s.advance().output["text"] == "Thanks"
    s.issue("place", {"target": "the shelf"})
    s.advance()
    assert not check.holds(s.scene, before)


@pytest.mark.parametrize("seconds", [5, 15])
def test_elapsed_readiness_runs_without_robot_speech(tmp_path, seconds):
    data = authored()
    rules = data["user_models"]["emily"]["reactions"]
    rules[:] = [
        dict(
            id="ready",
            on=dict(kind="episode_elapsed", seconds=seconds),
            response=dict(mode="fixed", actions=[dict(kind="say", text="Ready now")]),
        )
    ]
    sim = runtime(tmp_path, data)
    start = sim.scene.at
    sim.advance(until=start + timedelta(seconds=seconds - 1))
    assert not any(r["record"] == "action_started" for r in records(sim))
    event = sim.advance()
    assert event.output["text"] == "Ready now"
    started = next(r for r in records(sim) if r["record"] == "action_started")
    assert started["at"] == str(start + timedelta(seconds=seconds))
    assert sum(r.get("kind") == "episode_elapsed" for r in records(sim)) == 1
    assert sim.advance() is None


def test_elapsed_readiness_does_not_start_at_episode_boundary(tmp_path):
    data = authored()
    data["user_models"]["emily"]["reactions"] = [
        dict(
            id="late",
            on=dict(kind="episode_elapsed", seconds=5),
            response=dict(mode="fixed", actions=[dict(kind="say", text="Too late")]),
        )
    ]
    ep = Episode.model_validate(data)
    scene = scene_with({})
    sim = Simulator(
        scene,
        scene.at + timedelta(seconds=5),
        runtime_models(ep.user_models),
        RunLog(tmp_path / "run.jsonl", {}),
        world=errand_world(tmp_path),
    )
    assert sim.advance() is None
    assert not any(r["record"] == "action_started" for r in records(sim))


@pytest.mark.parametrize("seconds", [0, -1, float("inf")])
def test_elapsed_readiness_rejects_invalid_offsets(seconds):
    data = authored()
    data["user_models"]["emily"]["reactions"][0]["on"] = dict(
        kind="episode_elapsed", seconds=seconds
    )
    with pytest.raises(ValidationError):
        Episode.model_validate(data)


def test_runtime_variants_export_useful_semantic_descriptions():
    from ludius.episodes.reactions import UserModel

    definitions = UserModel.model_json_schema()["$defs"]
    for name in (
        "SayAction",
        "OpenDoorAction",
        "KnockFinished",
        "SpeechFinished",
        "ReceivedObject",
        "Moved",
        "FixedResponse",
        "LlmSelectResponse",
        "SelectCandidate",
        "Reaction",
    ):
        assert len(definitions[name]["description"]) > 30
