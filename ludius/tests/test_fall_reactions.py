import json
from datetime import timedelta

import pytest
from floor_fixtures import placements
from reaction_fixtures import END, START, errand_world, scene_with
from start_fixtures import combine_models, initial_models, runtime_models
from test_reaction_arbitration import model as selecting_model

from ludius.episodes.reactions import SayAction, UserModel
from ludius.simulator.engine import Simulator
from ludius.simulator.log import RunLog


def make(tmp_path, *, visible=True, at="floor-0", robot_at="floor-2", after_speech=False):
    scene = scene_with({})
    scene = scene.model_copy(
        update={
            "people": {"emily": scene.people["emily"].model_copy(update={"at": at})},
            "robot": scene.robot.model_copy(update={"at": robot_at}),
        }
    )
    on = {"kind": "speech_finished", "speaker": "robot", "heard_by": "emily"}
    fall_models = {
        "emily": UserModel.model_validate(
            {
                "reactions": [
                    {
                        "id": "collapse",
                        "on": on,
                        "response": {
                            "mode": "fixed",
                            "actions": [
                                {"kind": "fall", "id": "fall_now", "placement": "hall/fall-0"}
                            ],
                        },
                    }
                ]
            }
        )
    }
    models = runtime_models(
        combine_models(initial_models(person="emily", text="Hello", emotion="neutral"), fall_models)
    )
    sim = Simulator(
        scene,
        END,
        models,
        RunLog(tmp_path / "run.jsonl", {"scenario": "test"}),
        errand_world(tmp_path).model_copy(update={"floor_placements": placements(visible=visible)}),
    )
    sim.advance(until=START + timedelta(seconds=1))
    if not after_speech:
        trigger_fall(sim)
    return sim


def trigger_fall(sim, heard_by=("emily",)):
    utterance_id = "test-speech"
    cause = sim.reactions.stimulus(
        "speech_finished",
        utterance_id,
        utterance_id=utterance_id,
        speaker="robot",
        heard_by=heard_by,
    )
    for character in heard_by:
        sim.reactions.observe(
            character,
            {
                "kind": "heard",
                "at": sim.scene.at,
                "utterance_id": utterance_id,
                "speaker": "robot",
                "text": "Are you okay?",
            },
        )
    sim.reactions.dispatch(cause)


def records(tmp_path):
    return [json.loads(line) for line in (tmp_path / "run.jsonl").read_text().splitlines()]


def fall_finishes(tmp_path):
    return [
        row
        for row in records(tmp_path)
        if row.get("record") == "action_finished" and row.get("source_action_id") == "fall_now"
    ]


def fall_uses(sim):
    return {key: count for key, count in sim.reactions.uses.items() if key != "initial-instruction"}


def test_fall_commits_zero_time_state_before_single_public_event(tmp_path):
    sim = make(tmp_path)
    fall_at = sim.scene.at
    event = sim.advance(until=sim.scene.at)
    assert event.trigger == "fall" and event.output == {} and event.time == fall_at
    assert sim.scene.people["emily"].posture == "lying_on_floor"
    assert sim.scene.people["emily"].floor_placement == "hall/fall-0"
    assert sim.advance(until=sim.scene.at) is None
    completed = fall_finishes(tmp_path)
    assert len(completed) == 1 and completed[0]["source_action_id"] == "fall_now"


def test_hidden_fall_changes_state_without_trigger(tmp_path):
    sim = make(tmp_path, visible=False)
    # Hide both the standing source and the fallen endpoints.
    nav = sim.world.nav.model_copy(update={"sights": {k: "0" for k in sim.world.nav.sights}})
    sim.world = sim.world.model_copy(update={"nav": nav})
    assert sim.advance(until=sim.scene.at) is None
    assert sim.scene.people["emily"].posture == "lying_on_floor"


def test_collision_fails_before_state_change(tmp_path):
    sim = make(tmp_path, robot_at="floor-1")
    with pytest.raises(ValueError, match="overlaps robot"):
        sim.advance(until=sim.scene.at)
    assert sim.scene.people["emily"].posture == "standing"
    assert fall_finishes(tmp_path) == []


def test_fall_follows_normal_speech_completion(tmp_path):
    sim = make(tmp_path, after_speech=True)
    assert sim.advance(until=sim.scene.at) is None
    sim.issue("say", {"text": "Are you okay?"})
    assert sim.scene.people["emily"].posture == "standing"
    events = []
    while sim.scene.at < START + timedelta(seconds=5):
        event = sim.advance(until=START + timedelta(seconds=5))
        if event:
            events.append(event)
    fall = [e for e in events if getattr(e, "trigger", None) == "fall"]
    assert len(fall) == 1 and fall[0].time > START
    assert sim.scene.people["emily"].posture == "lying_on_floor"


def test_duplicate_queued_execution_does_not_repeat_fall(tmp_path):
    sim = make(tmp_path)
    pending = sim._due[0]
    sim.enqueue(pending.what, pending.payload, pending.at)
    assert sim.advance(until=sim.scene.at).trigger == "fall"
    assert sim.advance(until=sim.scene.at) is None
    assert len(fall_finishes(tmp_path)) == 1


def test_fall_waits_until_same_owner_finishes_speaking(tmp_path):
    sim = make(tmp_path, after_speech=True)
    sequence = sim.reactions.models["emily"].reactions[0]
    changed = sequence.model_copy(
        update={
            "response": sequence.response.model_copy(
                update={
                    "actions": (
                        SayAction(kind="say", text="I feel a little dizzy."),
                        *sequence.response.actions,
                    )
                }
            )
        }
    )
    sim.reactions.models["emily"] = UserModel(reactions=(changed,))
    trigger_fall(sim)
    assert sim.advance(until=sim.scene.at) is None
    assert set(sim.speech.active) == {"emily"}
    assert sim.scene.people["emily"].posture == "standing"
    events = []
    for _ in range(10):
        event = sim.advance(until=START + timedelta(seconds=4))
        if event:
            events.append(event)
        if sim.scene.at >= START + timedelta(seconds=4):
            break
    assert [e.trigger for e in events] == ["speech", "fall"]
    assert events[0].time == events[1].time


def test_changed_start_anchor_is_rejected_before_runtime(tmp_path):
    with pytest.raises(ValueError, match="start anchor"):
        make(tmp_path, at="floor-1")


@pytest.mark.parametrize("change", [{"posture": "sitting"}, {"holding": {"right": "cup-0"}}])
def test_changed_posture_or_occupied_hand_refuses_fall_without_state_mutation(tmp_path, change):
    sim = make(tmp_path)
    person = sim.scene.people["emily"].model_copy(update=change)
    sim.scene = sim.scene.model_copy(update={"people": {"emily": person}})
    before = sim.scene.model_dump()
    with pytest.raises(ValueError, match="standing, empty-handed"):
        sim.advance(until=sim.scene.at)
    assert sim.scene.model_dump() == before
    assert any(r.get("record") == "action_failed" for r in records(tmp_path))
    assert fall_finishes(tmp_path) == []


def test_owner_speech_defers_fall_without_interruption(tmp_path):
    sim = make(tmp_path, after_speech=True)
    sim._start_speech("emily", "I am still speaking here.", "neutral", "owner-line")
    ends = sim.speech.active["emily"].ends_at
    trigger_fall(sim)
    assert sim.advance(until=ends - timedelta(microseconds=1)) is None
    assert sim.scene.people["emily"].posture == "standing"
    assert fall_uses(sim) == {}
    assert sim.advance(until=ends).trigger == "speech"
    event = sim.advance(until=ends)
    assert event.trigger == "fall" and event.time == ends
    assert not any(r.get("record") == "utterance_interrupted" for r in records(tmp_path))


@pytest.mark.parametrize("mixed", [False, True])
def test_mixed_reaction_waits_as_whole_for_other_human_speech(tmp_path, mixed):
    sim = make(tmp_path, after_speech=True)
    other = sim.scene.people["emily"].model_copy(update={"at": "floor-3"})
    sim.scene = sim.scene.model_copy(update={"people": {**sim.scene.people, "alex": other}})
    sim.reactions.history["alex"] = []
    sim._start_speech("alex", "I am still speaking here.", "neutral", "other-line")
    ends = sim.speech.active["alex"].ends_at
    if mixed:
        rule = sim.reactions.models["emily"].reactions[0]
        response = rule.response.model_copy(
            update={"actions": (*rule.response.actions, SayAction(kind="say", text="Help me."))}
        )
        sim.reactions.models["emily"] = UserModel(
            reactions=(rule.model_copy(update={"response": response}),)
        )
    trigger_fall(sim)
    event = sim.advance(until=sim.scene.at)
    if mixed:
        assert event is None
        assert sim.scene.people["emily"].posture == "standing"
        assert fall_uses(sim) == {}
        event = sim.advance(until=ends)
        assert event.trigger == "fall" and event.time == ends
        # Her call for help starts as Alex finishes: his line waits for it.
        assert sim.advance(until=ends) is None
        assert [sim.advance().output["speaker"] for _ in range(2)] == ["alex", "emily"]
    else:
        assert event.trigger == "fall" and event.time < ends
        assert "alex" in sim.speech.active


def test_repeated_action_completion_does_not_complete_next_action(tmp_path):
    sim = make(tmp_path, after_speech=True)
    rule = sim.reactions.models["emily"].reactions[0]
    response = rule.response.model_copy(
        update={"actions": (*rule.response.actions, SayAction(kind="say", text="Help me."))}
    )
    sim.reactions.models["emily"] = UserModel(
        reactions=(rule.model_copy(update={"response": response}),)
    )
    trigger_fall(sim)
    sequence = sim.reactions.busy["emily"]
    assert sim.advance(until=sim.scene.at).trigger == "fall"
    sim.reactions.finish_action(sequence)
    assert sequence.index == 1
    assert sim.advance(until=sim.scene.at) is None
    speech = sim.advance(until=sim.speech.active["emily"].ends_at)
    assert speech.trigger == "speech"
    assert len(fall_finishes(tmp_path)) == 1


@pytest.mark.parametrize("choice", ["option-0", "option-1"])
def test_fixed_speech_and_physical_reaction_both_reach_arbitration(tmp_path, choice):
    sim = make(tmp_path, after_speech=True)
    other = sim.scene.people["emily"].model_copy(update={"at": "floor-3"})
    sim.scene = sim.scene.model_copy(update={"people": {**sim.scene.people, "alex": other}})
    sim.reactions.history["alex"] = []
    rule = sim.reactions.models["emily"].reactions[0]
    reply = rule.model_copy(
        update={
            "id": "alex-reply",
            "on": rule.on.model_copy(update={"heard_by": "alex"}),
            "response": rule.response.model_copy(
                update={"actions": (SayAction(kind="say", text="Are you okay?"),)}
            ),
        }
    )
    sim.reactions.models["alex"] = UserModel(reactions=(reply,))
    calls = []

    def select(payload):
        calls.append(payload)
        return {"choices": [{"message": {"content": json.dumps({"choice": choice})}}]}

    sim.reactions.people.post = select
    trigger_fall(sim, heard_by=("emily", "alex"))
    assert len(calls) == 1
    event = sim.advance(until=sim.scene.at)
    if choice == "option-0":
        assert event.trigger == "fall"
        assert "alex" not in sim.speech.active
    else:
        assert event is None
        assert set(sim.speech.active) == {"alex"}
        assert sim.scene.people["emily"].posture == "standing"
    assert not any(row.get("decision") == "scenario_speech_priority" for row in records(tmp_path))


def test_mixed_sequence_excludes_a_second_person_for_the_same_event(tmp_path):
    sim = make(tmp_path, after_speech=True)
    other = sim.scene.people["emily"].model_copy(update={"at": "floor-3"})
    sim.scene = sim.scene.model_copy(update={"people": {**sim.scene.people, "alex": other}})
    sim.reactions.history["alex"] = []
    rule = sim.reactions.models["emily"].reactions[0]
    mixed = rule.response.model_copy(
        update={"actions": (*rule.response.actions, SayAction(kind="say", text="Help me."))}
    )
    sim.reactions.models["emily"] = UserModel(
        reactions=(rule.model_copy(update={"response": mixed}),)
    )
    reply = rule.model_copy(
        update={
            "id": "alex-reply",
            "on": rule.on.model_copy(update={"heard_by": "alex"}),
            "response": selecting_model("alex").reactions[0].response,
        }
    )
    sim.reactions.models["alex"] = UserModel(reactions=(reply,))
    sim.reactions.people.post = lambda _payload: {
        "choices": [{"message": {"content": json.dumps({"choice": "option-0"})}}]
    }
    trigger_fall(sim, heard_by=("emily", "alex"))
    assert sim.advance(until=sim.scene.at).trigger == "fall"
    assert sim.advance(until=sim.scene.at) is None
    assert set(sim.speech.active) == {"emily"}
    ends = sim.speech.active["emily"].ends_at
    assert sim.advance(until=ends).output["text"] == "Help me."
    assert sim.advance(until=ends) is None
    assert "alex" not in sim.speech.active
    assert not any(r.get("record") == "utterance_interrupted" for r in records(tmp_path))


@pytest.mark.parametrize("initially_moved", [False, True])
def test_fall_condition_must_hold_at_event_and_after_wait(tmp_path, initially_moved):
    from ludius.episodes.reactions import Moved
    from ludius.scene import ThingInScene

    sim = make(tmp_path, after_speech=True)
    cup = ThingInScene(kind="cup", place="hall", at="surface-0")
    moved = cup.model_copy(update={"at": "surface-1"})
    sim.opening = sim.opening.model_copy(update={"things": {"cup-0": cup}})
    sim.scene = sim.scene.model_copy(
        update={"things": {"cup-0": moved if initially_moved else cup}}
    )
    rule = sim.reactions.models["emily"].reactions[0]
    rule = rule.model_copy(update={"conditions": (Moved(kind="moved", thing_kind="cup"),)})
    sim.reactions.models["emily"] = UserModel(reactions=(rule,))
    sim._start_speech("emily", "Still speaking.", "neutral", "owner-line")
    ends = sim.speech.active["emily"].ends_at
    trigger_fall(sim)
    assert bool(sim.reactions.pending) is initially_moved
    sim.scene = sim.scene.model_copy(
        update={"things": {"cup-0": cup if initially_moved else moved}}
    )
    assert sim.advance(until=ends).trigger == "speech"
    assert sim.advance(until=ends) is None
    assert sim.scene.people["emily"].posture == "standing"
    assert fall_uses(sim) == {}
    assert not sim.reactions.pending
    decisions = [
        row["decision"]
        for row in sim.reactions.history["emily"]
        if row.get("record") == "reaction_decision"
    ]
    assert decisions[-1] == "condition_false"


def test_competing_fall_rules_execute_only_the_selected_rule(tmp_path):
    sim = make(tmp_path, after_speech=True)
    rule = sim.reactions.models["emily"].reactions[0]
    second_action = rule.response.actions[0].model_copy(update={"id": "second-fall"})
    second_rule = rule.model_copy(
        update={
            "id": "second-collapse",
            "response": rule.response.model_copy(update={"actions": (second_action,)}),
        }
    )
    sim.reactions.models["emily"] = UserModel(reactions=(rule, second_rule))
    sim.reactions.people.post = lambda _payload: {
        "choices": [{"message": {"content": json.dumps({"choice": "option-0"})}}]
    }
    trigger_fall(sim)
    assert sim.advance(until=sim.scene.at).trigger == "fall"
    after_first = sim.scene.model_dump()
    assert sim.advance(until=sim.scene.at) is None
    assert sim.scene.model_dump() == after_first
    rows = records(tmp_path)
    assert len([row for row in rows if row.get("record") == "reaction_effect"]) == 1
    assert len(fall_finishes(tmp_path)) == 1
    assert any(
        row.get("record") == "reaction_decision"
        and row.get("reaction_id") == "second-collapse"
        and row.get("decision") == "not_selected"
        for row in rows
    )


def test_competing_event_waits_for_busy_character_before_selection(tmp_path):
    from ludius.simulator.reaction_runtime import ActionSequence

    sim = make(tmp_path, after_speech=True)
    other = sim.scene.people["emily"].model_copy(update={"at": "floor-3"})
    sim.scene = sim.scene.model_copy(update={"people": {**sim.scene.people, "alex": other}})
    sim.reactions.history["alex"] = []
    rule = sim.reactions.models["emily"].reactions[0]
    alex_rule = rule.model_copy(
        update={
            "id": "alex-reply",
            "on": rule.on.model_copy(update={"heard_by": "alex"}),
            "response": selecting_model("alex").reactions[0].response,
        }
    )
    sim.reactions.models["alex"] = UserModel(reactions=(alex_rule,))
    sim.reactions.busy["alex"] = ActionSequence("alex", "other", {}, (), index=0)
    requests = []

    def select(payload):
        requests.append(payload)
        return {"choices": [{"message": {"content": json.dumps({"choice": "option-0"})}}]}

    sim.reactions.people.post = select
    trigger_fall(sim, heard_by=("emily", "alex"))
    assert sim.reactions.pending
    assert not requests
    assert "emily" not in sim.reactions.busy
    sim.reactions.busy.pop("alex")
    sim.reactions.drain()
    assert len(requests) == 1
    assert sim.advance(until=sim.scene.at).trigger == "fall"
    assert not sim.reactions.pending


def test_arbitration_schema_names_only_complete_eligible_options():
    from ludius.simulator.people_prompts import arbitration_payload, parse_arbitration

    contexts = [
        {"character": {"id": "emily"}, "reaction_id": "collapse"},
        {"character": {"id": "alex"}, "reaction_id": "reply"},
    ]
    payload = arbitration_payload(contexts)
    schema = payload["response_format"]["json_schema"]["schema"]
    assert schema["properties"] == {
        "choice": {"type": ["string", "null"], "enum": ["option-0", "option-1", None]}
    }
    assert parse_arbitration(
        {"choices": [{"message": {"content": '{"choice": "option-1"}'}}]},
        [("emily", "collapse"), ("alex", "reply")],
    ) == ("alex", "reply")
