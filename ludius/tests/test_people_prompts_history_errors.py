"""Malformed private selector history fails with an actionable error."""

import pytest
from reaction_fixtures import scene_with
from test_people_prompts import data

from ludius.episodes.model import Episode
from ludius.simulator.people_prompts import people_context


def test_current_speech_requires_a_matching_private_hearing_record():
    rule = Episode.model_validate(data()).user_models["emily"].reactions[0]
    cause = {
        "id": "s1",
        "kind": "speech_finished",
        "at": scene_with({}).at,
        "utterance_id": "missing",
        "speaker": "robot",
        "heard_by": ["emily"],
    }
    with pytest.raises(ValueError, match="hearing record"):
        people_context(
            decision_at=scene_with({}).at,
            character="emily",
            scene_person=scene_with({}).people["emily"],
            history=[],
            stimulus=cause,
            rule=rule,
            response=rule.response,
        )


@pytest.mark.parametrize("record", ["utterance_finished", "utterance_interrupted"])
def test_private_speech_end_requires_a_matching_start(record):
    rule = Episode.model_validate(data()).user_models["emily"].reactions[0]
    at = scene_with({}).at
    cause = {
        "id": "s1",
        "kind": "speech_finished",
        "at": at,
        "utterance_id": "heard-1",
        "speaker": "robot",
        "heard_by": ["emily"],
    }
    history = [
        {"record": record, "at": at, "utterance_id": "missing", "speaker": "emily"},
        {"kind": "heard", "at": at, "utterance_id": "heard-1", "speaker": "robot", "text": "hi"},
    ]
    with pytest.raises(ValueError, match=f"{record} has no matching utterance_started"):
        people_context(
            decision_at=scene_with({}).at,
            character="emily",
            scene_person=scene_with({}).people["emily"],
            history=history,
            stimulus=cause,
            rule=rule,
            response=rule.response,
        )
