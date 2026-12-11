import pytest
from pydantic import ValidationError

from ludius.episodes.evaluation import EvaluationSpec, validate_references


def criterion(check, template="at_end", **kw):
    return {"id": "c", "template": template, "check": check, **kw}


@pytest.mark.parametrize(
    "value",
    [
        criterion({"kind": "device_state", "device_id": "tv", "field": "power", "value": False}),
        criterion({"kind": "robot_in_room", "room_id": "hall"}, "first"),
        criterion({"kind": "robot_in_room", "room_id": "hall"}, "all_conversation"),
        criterion({"kind": "llm_rubric", "rubric": []}, "all_conversation"),
        criterion(
            {
                "kind": "event_count",
                "match": {"kind": "speech_finished", "typo": 1},
                "op": "eq",
                "value": 1,
            }
        ),
    ],
)
def test_invalid_schema(value):
    with pytest.raises(ValidationError):
        EvaluationSpec.model_validate({"criteria": [value]})


def test_duplicate_ids_and_empty_criteria():
    c = criterion({"kind": "robot_in_room", "room_id": "hall"})
    for criteria in ([], [c, c]):
        with pytest.raises(ValidationError):
            EvaluationSpec.model_validate({"criteria": criteria})


def test_references():
    spec = EvaluationSpec.model_validate(
        {
            "criteria": [
                criterion(
                    {"kind": "object_at", "object_id": "cup-0", "place": "hall", "at": "surface-0"}
                )
            ]
        }
    )
    state = {"robot": {}, "people": {}, "things": {"cup-0": {}}}
    validate_references(spec, state=state, rooms={"hall": {"surface-0"}}, authored_refs=set())
    with pytest.raises(ValueError, match="anchor"):
        validate_references(spec, state=state, rooms={"hall": set()}, authored_refs=set())


def test_schema_export_and_authored_fact_validation():
    assert "all_conversation" in str(EvaluationSpec.model_json_schema())
    spec = EvaluationSpec.model_validate(
        {
            "criteria": [
                criterion(
                    {
                        "kind": "llm_rubric",
                        "facts": {"closing_action_ref": "closing"},
                        "rubric": [
                            {"id": "silent", "requirement": "Do not extend the conversation"}
                        ],
                    },
                    "all_conversation",
                )
            ]
        }
    )
    with pytest.raises(ValueError, match="authored action"):
        validate_references(spec, state={"people": {}, "things": {}}, rooms={}, authored_refs=set())
    validate_references(
        spec, state={"people": {}, "things": {}}, rooms={}, authored_refs={"closing"}
    )


@pytest.mark.parametrize(
    "check",
    [
        {"kind": "all", "checks": []},
        {"kind": "any", "checks": []},
        {"kind": "event_count", "match": {}, "op": "eq", "value": 1},
        {"kind": "event_count", "match": {"record": "issued"}, "op": "eq", "value": True},
        {
            "kind": "event_count",
            "match": {"record": "issued", "source_reaction_id": "x"},
            "op": "eq",
            "value": 1,
        },
    ],
)
def test_empty_compounds_and_malformed_event_filters_fail(check):
    with pytest.raises(ValidationError):
        EvaluationSpec.model_validate({"criteria": [criterion(check)]})


def test_emo_protocol_and_scale_cannot_be_authored():
    for extra in ({"protocol": "other"}, {"threshold": 0.5}, {"dimensions": ["empathy"]}):
        with pytest.raises(ValidationError):
            EvaluationSpec.model_validate(
                {
                    "criteria": [
                        criterion(
                            {"kind": "llm_emo_support", "support_seeker": "amy", **extra},
                            "all_conversation",
                        )
                    ]
                }
            )


@pytest.mark.parametrize(
    "match",
    [
        {"record": "teleported"},
        {"kind": "imagined_success"},
        {"record": "selector_request"},
        {"record": "stimulus", "kind": "command_result"},
        {"record": "issued", "kind": "speech_finished"},
        {"record": "utterance_started", "status": "finished"},
        {"record": "issued", "status": "unknown"},
    ],
)
def test_event_registry_rejects_invented_or_incompatible_selectors(match):
    from ludius.episodes.evaluation import EventMatch

    with pytest.raises(ValidationError):
        EventMatch.model_validate(match)


def test_effect_records_have_record_selectors_without_invented_kind():
    from ludius.episodes.evaluation import EventMatch

    assert EventMatch(record="effect_applied", command="handover", status="effect")
    assert EventMatch(record="reaction_effect", source_action_id="admit", status="effect")
    with pytest.raises(ValidationError):
        EventMatch(record="effect_applied", kind="open_door")


def test_matcher_vocabulary_is_exported_in_json_schema():
    schema = EvaluationSpec.model_json_schema()
    match = schema["$defs"]["EventMatch"]["properties"]
    records = match["record"]["anyOf"][0]["enum"]
    assert "effect_applied" in records
    assert "selector_request" not in records
    assert "speech_finished" in match["kind"]["anyOf"][0]["enum"]


@pytest.mark.parametrize(
    "participants", [{"support_seeker": "robot"}, {"supporter": "amy", "support_seeker": "amy"}]
)
def test_emo_participants_must_differ_without_world_validation(participants):
    with pytest.raises(ValidationError, match="supporter and support seeker must differ"):
        EvaluationSpec.model_validate(
            {
                "criteria": [
                    criterion({"kind": "llm_emo_support", **participants}, "all_conversation")
                ]
            }
        )
