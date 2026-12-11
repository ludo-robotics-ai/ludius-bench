"""Bounded selector IDs and completed non-speech action history."""

import pytest
from reaction_fixtures import scene_with
from test_people_prompts import data

from ludius.episodes.model import Episode
from ludius.simulator.people_prompts import people_context, request_payload


@pytest.mark.parametrize(
    "fields",
    [
        {"kind": "speech_started", "speaker": "robot"},
        {"kind": "robot_command_observed", "command": "place", "phase": "finished"},
    ],
)
@pytest.mark.parametrize("current", [False, True])
def test_observed_onset_and_command_do_not_leak_private_arguments(fields, current):
    rule = Episode.model_validate(data()).user_models["emily"].reactions[0]
    scene = scene_with({})
    observed = {
        **fields,
        "id": "s1",
        "at": scene.at,
        "heard_by": ["emily", "jun"],
        "witnessed_by": ["emily", "jun"],
        "text": "unspoken remainder",
        "arguments": {"target": "private target"},
    }
    heard = {
        "kind": "heard",
        "at": scene.at,
        "speaker": "robot",
        "utterance_id": "u2",
        "text": "Done.",
    }
    context = people_context(
        decision_at=scene.at,
        character="emily",
        scene_person=scene.people["emily"],
        history=[observed] if current else [observed, heard],
        stimulus=observed
        if current
        else {
            "id": "s2",
            "kind": "speech_finished",
            "utterance_id": "u2",
            "speaker": "robot",
        },
        rule=rule,
        response=rule.response,
    )
    projected = context["current_event"] if current else context["history"][0]
    assert projected == {**fields, "at": scene.at.isoformat()}


def test_projection_keeps_completed_non_speech_actions():
    rule = Episode.model_validate(data()).user_models["emily"].reactions[0]
    at = scene_with({}).at
    history = [
        {
            "record": "action_finished",
            "at": at,
            "action_id": "a1",
            "action": {"kind": "open_door", "room_id": "bedroom"},
        },
        {"kind": "heard", "at": at, "utterance_id": "u1", "speaker": "robot", "text": "hi"},
    ]
    cause = {"kind": "speech_finished", "utterance_id": "u1", "speaker": "robot"}
    context = people_context(
        decision_at=scene_with({}).at,
        character="emily",
        scene_person=scene_with({}).people["emily"],
        history=history,
        stimulus=cause,
        rule=rule,
        response=rule.response,
    )
    assert context["history"] == [
        {
            "kind": "action_completed",
            "at": at.isoformat(),
            "actor": "emily",
            "action": {"kind": "open_door", "room_id": "bedroom"},
        }
    ]


def test_people_prompts_output_budget_covers_the_largest_candidate_id():
    candidate = "c" * 64
    authored = data()
    authored["user_models"]["emily"]["reactions"][0]["response"]["candidates"][0]["id"] = candidate
    rule = Episode.model_validate(authored).user_models["emily"].reactions[0]
    context = people_context(
        decision_at=scene_with({}).at,
        character="emily",
        scene_person=scene_with({}).people["emily"],
        history=[
            {
                "kind": "heard",
                "at": scene_with({}).at,
                "utterance_id": "u1",
                "speaker": "robot",
                "text": "hi",
            }
        ],
        stimulus={"kind": "speech_finished", "utterance_id": "u1", "speaker": "robot"},
        rule=rule,
        response=rule.response,
    )
    assert request_payload(context)["max_tokens"] >= 96

    authored["user_models"]["emily"]["reactions"][0]["response"]["candidates"][0]["id"] += "x"
    with pytest.raises(ValueError):
        Episode.model_validate(authored)


def test_context_summarizes_completed_choices_separately_from_silence():
    rule = Episode.model_validate(data()).user_models["emily"].reactions[0]
    at = scene_with({}).at
    history = [
        {
            "record": "reaction_completed",
            "at": at,
            "reaction_id": rule.id,
            "choice_id": "clarify",
        },
        {
            "record": "reaction_decision",
            "at": at,
            "reaction_id": rule.id,
            "decision": "silence",
            "choice_id": "none",
        },
        {"kind": "heard", "at": at, "utterance_id": "u1", "speaker": "robot", "text": "hi"},
    ]
    context = people_context(
        decision_at=scene_with({}).at,
        character="emily",
        scene_person=scene_with({}).people["emily"],
        history=history,
        stimulus={"kind": "speech_finished", "utterance_id": "u1", "speaker": "robot"},
        rule=rule,
        response=rule.response,
    )
    # Own replies are counted apart from the authored choices.
    assert context["response_state"] == {
        "completed_candidate_counts": {"clarify": 1},
        "own_reply_count": 0,
        "silence_count": 1,
    }
