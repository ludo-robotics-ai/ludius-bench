"""One event chooses one resident and rule; speech waits without losing perception."""

import json
from datetime import timedelta

import pytest
from people_prompts_fakes import RecordedModel
from reaction_fixtures import END, errand_world, scene_with
from start_fixtures import combine_models, initial_models, runtime_models
from test_reactions import records

from ludius.episodes.reactions import UserModel
from ludius.simulator.engine import Simulator
from ludius.simulator.log import RunLog


def model(who, *, fixed=False, suffix="reply"):
    actions = [{"kind": "say", "text": f"{who} answers"}]
    response = (
        {"mode": "fixed", "actions": actions}
        if fixed
        else {
            "mode": "llm_select",
            "candidates": [
                {"id": "answer", "description": "A question for me", "actions": actions},
            ],
        }
    )
    return UserModel.model_validate(
        {
            "reactions": [
                {
                    "id": f"{who}-{suffix}",
                    "on": {"kind": "speech_finished", "speaker": "robot", "heard_by": who},
                    "response": response,
                }
            ]
        }
    )


def make(tmp_path, answers, *, fixed=False, long_opening=False):
    scene = scene_with({})
    scene = scene.model_copy(
        update={
            "people": {
                **scene.people,
                "jun": scene.people["emily"].model_copy(update={"at": "floor-3"}),
            }
        }
    )
    post = RecordedModel(*answers)
    requests = post.payloads

    sim = Simulator(
        scene,
        END,
        runtime_models(
            combine_models(
                initial_models(
                    person="emily",
                    text="wait " * 30 if long_opening else "hello",
                    emotion="neutral",
                ),
                {who: model(who, fixed=fixed) for who in scene.people},
            )
        ),
        RunLog(tmp_path / "run.jsonl", {}),
        world=errand_world(tmp_path),
        human_post=post,
    )
    if not long_opening:
        sim.advance(until=scene.at + timedelta(seconds=1))
    return sim, requests


def heard(sim, text="Jun, was yours Pepsi?"):
    uid = sim.log.runtime_id("u")
    cause = sim.reactions.stimulus(
        "speech_finished", uid, utterance_id=uid, speaker="robot", heard_by=("emily", "jun")
    )
    for who in sim.scene.people:
        sim.reactions.observe(
            who,
            {
                "kind": "heard",
                "at": sim.scene.at,
                "utterance_id": uid,
                "speaker": "robot",
                "text": text,
            },
        )
    return cause


def test_one_resident_and_rule_then_only_its_candidate(tmp_path):
    sim, requests = make(tmp_path, [{"choice": "option-1"}, {"choice_id": "answer"}])
    cause = heard(sim)
    sim.reactions.dispatch(cause)
    sim.reactions.dispatch(cause)
    assert sim.advance().output["text"] == "jun answers"
    sim.advance(until=sim.scene.at + timedelta(seconds=3))
    assert sim.reactions.completed == {"initial-instruction", "jun-reply"}
    assert sim.reactions.uses == {"initial-instruction": 1, "jun-reply": 1}
    assert len(requests) == 2
    own = json.loads(requests[1]["messages"][1]["content"])
    assert own["character"]["id"] == "jun"
    assert any(
        r.get("decision") == "not_selected" and r["character"] == "emily" for r in records(sim)
    )


@pytest.mark.parametrize("long_opening", [False, True])
def test_scenario_speech_suppresses_selectors_without_replaying_them(tmp_path, long_opening):
    sim, requests = make(tmp_path, [], long_opening=long_opening)
    existing = sim.reactions.models["jun"]
    fixed = model("jun", fixed=True, suffix="scenario").reactions[0]
    sim.reactions.models["jun"] = existing.model_copy(
        update={"reactions": (*existing.reactions, fixed)}
    )
    cause = heard(sim)
    sim.reactions.dispatch(cause)
    assert requests == []
    if long_opening:
        assert cause["id"] in sim.reactions.pending
    until = sim.scene.at + timedelta(seconds=20)
    while sim.scene.at < until:
        sim.advance(until=until)
    sim.reactions.dispatch(cause)
    sim.reactions.drain()
    assert requests == []
    assert sim.reactions.completed == {"initial-instruction", "jun-scenario"}
    assert sim.reactions.uses == {"initial-instruction": 1, "jun-scenario": 1}
    assert not sim.reactions.pending
    suppressed = {
        row["reaction_id"]
        for row in records(sim)
        if row.get("decision") == "scenario_speech_priority"
    }
    assert suppressed == {"emily-reply", "jun-reply"}


@pytest.mark.parametrize("unavailable", ["exhausted", "locked", "condition_false"])
def test_unavailable_scenario_speech_does_not_suppress_user_model(tmp_path, unavailable):
    from ludius.episodes.reactions import Moved

    sim, requests = make(tmp_path, [{"choice": "option-1"}, {"choice_id": "answer"}])
    fixed = model("jun", fixed=True, suffix="scenario").reactions[0]
    if unavailable == "exhausted":
        sim.reactions.uses[fixed.id] = fixed.response.max_uses
    elif unavailable == "locked":
        fixed = fixed.model_copy(update={"after": "not-completed"})
    else:
        fixed = fixed.model_copy(update={"conditions": (Moved(kind="moved", thing_kind="cup"),)})
    existing = sim.reactions.models["jun"]
    sim.reactions.models["jun"] = existing.model_copy(
        update={"reactions": (*existing.reactions, fixed)}
    )
    sim.reactions.dispatch(heard(sim))
    assert sim.advance().output["text"] == "jun answers"
    assert len(requests) == 2
    assert "jun-scenario" not in sim.reactions.completed


@pytest.mark.parametrize("long_opening", [False, True])
def test_competing_scenario_speeches_fail_without_model_call(tmp_path, long_opening):
    sim, requests = make(tmp_path, [], fixed=True, long_opening=long_opening)
    before_busy = set(sim.reactions.busy)
    with pytest.raises(ValueError, match="Multiple fixed speech reactions"):
        sim.reactions.dispatch(heard(sim))
    assert requests == []
    assert set(sim.reactions.busy) == before_busy
    assert sim.reactions.uses == {"initial-instruction": 1}
    assert sum(row.get("decision") == "scenario_speech_conflict" for row in records(sim)) == 2


@pytest.mark.parametrize(
    "answers",
    [
        [{"choice": None}],
        [{"choice": "option-1"}, {"choice_id": "none"}],
    ],
)
def test_no_response_never_retries_another_resident(tmp_path, answers):
    sim, requests = make(tmp_path, answers)
    sim.reactions.dispatch(heard(sim))
    sim.advance(until=sim.scene.at + timedelta(seconds=3))
    assert sim.reactions.uses == {"initial-instruction": 1}
    assert sim.reactions.completed == {"initial-instruction"}
    assert len(requests) == len(answers)


@pytest.mark.parametrize(
    "answer",
    [
        {"choice": "option-99"},
        {"choice": "missing"},
        {"choice": 1},
        {"choice": "option-1", "text": "invented"},
        [{"choice": "option-1"}],
    ],
)
def test_invalid_arbitration_fails_loudly_without_actions(tmp_path, answer):
    sim, _ = make(tmp_path, [answer])
    with pytest.raises(ValueError, match="arbitrat"):
        sim.reactions.dispatch(heard(sim))
    assert not sim.reactions.busy
    assert sim.reactions.uses == {"initial-instruction": 1}
    assert any(r["record"] == "arbitration_error" for r in records(sim))


def test_pending_preserves_original_hearing_and_uses_latest_history(tmp_path):
    sim, requests = make(
        tmp_path,
        [{"choice": "option-1"}, {"choice_id": "none"}],
        long_opening=True,
    )
    cause = heard(sim)
    sim.reactions.dispatch(cause)
    sim.reactions.dispatch(cause)
    assert requests == []
    heard(sim, "Never mind, I remember your order now.")
    sim.state_transition(
        sim.scene.model_copy(
            update={
                "people": {
                    **sim.scene.people,
                    "jun": sim.scene.people["jun"].model_copy(update={"at": "floor-0"}),
                }
            }
        )
    )
    sim.advance(until=sim.speech.active["emily"].ends_at + timedelta(seconds=1))
    assert len(requests) == 2
    own = json.loads(requests[-1]["messages"][1]["content"])
    assert own["current_event"]["text"] == "Jun, was yours Pepsi?"
    assert any(r.get("text") == "Never mind, I remember your order now." for r in own["history"])
    assert sim.reactions.uses == {"initial-instruction": 1}


def test_two_pending_events_do_not_overlap_speech(tmp_path):
    sim, _ = make(
        tmp_path,
        [
            {"choice": "option-1"},
            {"choice_id": "answer"},
            {"choice": "option-0"},
            {"choice_id": "answer"},
        ],
    )
    sim.reactions.dispatch(heard(sim))
    sim.reactions.dispatch(heard(sim, "Emily, and yours?"))
    sim.advance(until=sim.scene.at + timedelta(seconds=10))
    while sim.scene.at < END and sim.reactions.busy:
        sim.advance()
    started = [
        r for r in records(sim) if r["record"] == "utterance_started" and r["text"] != "hello"
    ]
    assert [r["speaker"] for r in started] == ["jun", "emily"]
    assert started[1]["at"] >= started[0]["ends_at"]


def test_multiple_matching_rules_for_one_owner_choose_exact_rule(tmp_path):
    sim, requests = make(
        tmp_path,
        [
            {"choice": "option-1"},
            {"choice_id": "answer"},
        ],
    )
    extra = model("emily", suffix="other").reactions[0]
    existing = sim.reactions.models["emily"]
    sim.reactions.models["emily"] = existing.model_copy(
        update={"reactions": (*existing.reactions, extra)}
    )
    sim.reactions.dispatch(heard(sim, "Emily, which drink was yours?"))
    sim.advance()
    assert "emily-other" in sim.reactions.completed
    assert "emily-reply" not in sim.reactions.uses
    assert len(requests) == 2


def test_condition_is_rechecked_after_wait_not_just_at_arrival(tmp_path):
    from ludius.episodes.reactions import Moved
    from ludius.scene import ThingInScene

    sim, requests = make(tmp_path, [], long_opening=True)
    original = ThingInScene(kind="cup", place="hall", at="surface-0")
    sim.opening = sim.opening.model_copy(update={"things": {"cup-0": original}})
    sim.state_transition(
        sim.scene.model_copy(
            update={"things": {"cup-0": original.model_copy(update={"at": "surface-1"})}}
        )
    )
    for who in ("emily", "jun"):
        value = sim.reactions.models[who]
        sim.reactions.models[who] = value.model_copy(
            update={
                "reactions": tuple(
                    rule.model_copy(update={"conditions": (Moved(kind="moved", thing_kind="cup"),)})
                    if rule.id.endswith("reply")
                    else rule
                    for rule in value.reactions
                )
            }
        )
    sim.reactions.dispatch(heard(sim))
    assert sim.reactions.pending
    sim.state_transition(sim.scene.model_copy(update={"things": {"cup-0": original}}))
    sim.advance(until=sim.speech.active["emily"].ends_at)
    assert not sim.reactions.pending
    assert requests == []
    assert sim.reactions.uses == {"initial-instruction": 1}


def test_episode_end_discards_deferred_causes(tmp_path):
    sim, requests = make(tmp_path, [], long_opening=True)
    sim.reactions.dispatch(heard(sim))
    assert sim.reactions.pending
    sim.ending.ends_at = sim.scene.at + timedelta(seconds=0.1)
    sim.advance()
    assert not sim.reactions.pending
    assert requests == []


@pytest.mark.parametrize("mixed", [False, True])
def test_other_person_speech_blocks_whole_mixed_response_but_not_physical_response(tmp_path, mixed):
    from test_open_door import _open_then_say

    sim = _open_then_say(tmp_path)
    models = sim.reactions.models
    value = models["emily"]
    if not mixed:
        rule = value.reactions[0]
        models["emily"] = value.model_copy(
            update={
                "reactions": (
                    rule.model_copy(
                        update={
                            "response": rule.response.model_copy(
                                update={"actions": (rule.response.actions[0],)}
                            )
                        }
                    ),
                )
            }
        )
    # A second resident executes an ordinary start reaction in the same engine.
    sim.scene = sim.scene.model_copy(
        update={
            "people": {
                **sim.scene.people,
                "jun": sim.scene.people["emily"].model_copy(update={"at": "floor-3"}),
            }
        }
    )
    sim.reactions.history["jun"] = []
    start = initial_models("jun", "wait " * 30)["jun"]
    start["reactions"][0]["id"] = "jun-initial"
    sim.reactions.models["jun"] = UserModel.model_validate(start)
    cause = sim.reactions.stimulus("episode_started", "second-resident")
    sim.reactions.dispatch(cause)
    sim.advance(until=sim.scene.at)
    speech_end = sim.speech.active["jun"].ends_at
    sim.issue("knock", {})
    knock = sim.advance()
    sim.advance(until=knock.time + timedelta(seconds=1))
    assert bool(sim.scene.closed_doors) == mixed
    if mixed:
        assert not any(
            r["record"] == "action_started" and r["action"]["kind"] == "open_door"
            for r in records(sim)
        )
        sim.advance(until=speech_end)
        sim.advance(until=speech_end + timedelta(seconds=1))
        assert sim.scene.closed_doors == ()


def test_selected_character_never_receives_another_private_history(tmp_path):
    sim, requests = make(tmp_path, [{"choice": "option-1"}, {"choice_id": "answer"}])
    sim.reactions.observe(
        "emily",
        {
            "kind": "heard",
            "at": sim.scene.at,
            "utterance_id": "private",
            "speaker": "robot",
            "text": "EMILY_ONLY_SECRET",
        },
    )
    sim.reactions.dispatch(heard(sim))
    assert "EMILY_ONLY_SECRET" in json.dumps(requests[0])
    assert "EMILY_ONLY_SECRET" not in json.dumps(requests[1])


def test_no_matching_event_never_calls_the_selector(tmp_path):
    sim, requests = make(tmp_path, [])
    cause = sim.reactions.stimulus(
        "speech_finished", "unheard", utterance_id="unheard", speaker="robot", heard_by=()
    )
    sim.reactions.dispatch(cause)
    assert not sim.reactions.pending
    assert requests == []


def test_shared_selector_schema_excludes_candidate_ids(tmp_path):
    sim, requests = make(tmp_path, [{"choice": None}])
    sim.reactions.dispatch(heard(sim))
    schema = requests[0]["response_format"]["json_schema"]
    assert schema["strict"] is True
    properties = schema["schema"]["properties"]
    assert properties == {
        "choice": {"type": ["string", "null"], "enum": ["option-0", "option-1", None]}
    }
    choices = json.loads(requests[0]["messages"][1]["content"])["eligible"]
    assert [(row["option_id"], row["character"]["id"], row["reaction_id"]) for row in choices] == [
        ("option-0", "emily", "emily-reply"),
        ("option-1", "jun", "jun-reply"),
    ]
