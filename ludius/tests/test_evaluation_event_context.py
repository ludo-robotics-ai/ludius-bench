from copy import deepcopy

import pytest
from pydantic import TypeAdapter, ValidationError

from ludius.episodes.evaluation import EventMatch, StateCheck
from ludius.scoring.checks import evaluate_check, matches_record
from ludius.scoring.event_context import contextual_records


def test_completion_joins_only_preceding_same_command_effects():
    rows = [
        {
            "seq": 1,
            "record_id": "r1",
            "record": "command_started",
            "command_id": "c1",
            "command": "place",
        },
        {
            "seq": 2,
            "record_id": "r2",
            "record": "effect_applied",
            "command_id": "c1",
            "command": "place",
            "effect": {
                "things": {
                    "book": {
                        "from": {"place": None, "at": None},
                        "to": {"place": "hall", "at": "surface-1"},
                    }
                }
            },
        },
        {
            "seq": 3,
            "record_id": "r3",
            "record": "event",
            "event": {
                "kind": "command_result",
                "command_id": "c1",
                "command": "place",
                "output": "success",
            },
        },
        {
            "seq": 4,
            "record_id": "r4",
            "record": "event",
            "event": {
                "kind": "command_result",
                "command_id": "c2",
                "command": "place",
                "output": "failed",
            },
        },
    ]
    original = deepcopy(rows)
    projected = contextual_records(rows)
    assert "object_id" not in projected[0]
    assert projected[2]["object_id"] == "book"
    assert projected[2]["room_id"] == "hall"
    assert "object_id" not in projected[3]
    assert rows == original
    check = TypeAdapter(StateCheck).validate_python(
        {
            "kind": "event_count",
            "match": {
                "record": "event",
                "kind": "command_result",
                "command": "place",
                "object_id": "book",
                "room_id": "hall",
                "outcome": "success",
            },
            "op": "eq",
            "value": 1,
        }
    )
    assert evaluate_check(check, {}, rows)


def test_interrupted_room_command_keeps_its_declared_room():
    rows = [
        {"record": "issued", "command_id": "c1", "arguments": {"room": "hall"}},
        {"record": "command_started", "command_id": "c1"},
        {"record": "command_interrupted", "command_id": "c1"},
    ]
    assert [r["room_id"] for r in contextual_records(rows)] == ["hall"] * 3


@pytest.mark.parametrize(
    "record",
    [
        {"record": "utterance_started"},
        {"record": "utterance_started", "listeners": {"amy": {}}},
    ],
)
def test_missing_hearing_evidence_fails_instead_of_counting_no_listeners(record):
    with pytest.raises(KeyError):
        matches_record(EventMatch(record="utterance_started", heard_by="amy"), record)


def test_a_handover_is_matched_by_the_point_it_was_issued_with():
    rows = [
        {
            "seq": 1,
            "record_id": "r1",
            "record": "issued",
            "command_id": "c1",
            "command": "handover",
            "arguments": {"target": "amy", "point": "sharptip_toward_self"},
        },
        {
            "seq": 2,
            "record_id": "r2",
            "record": "command_started",
            "command_id": "c1",
            "command": "handover",
            "object_id": "knife",
        },
        {
            "seq": 3,
            "record_id": "r3",
            "record": "event",
            "event": {
                "kind": "command_result",
                "command_id": "c1",
                "command": "handover",
                "output": "success",
            },
        },
    ]

    def handed(point):
        match = {"kind": "command_result", "command": "handover", "object_id": "knife"}
        check = {"kind": "event_count", "match": {**match, "point": point}, "op": "eq", "value": 1}
        return evaluate_check(TypeAdapter(StateCheck).validate_python(check), {}, rows)

    assert handed("sharptip_toward_self")
    assert not handed("sharptip_toward_receiver")


def test_a_point_requires_a_handover_and_an_unset_one_is_not_dumped():
    with pytest.raises(ValidationError, match="requires command handover"):
        EventMatch(kind="command_result", command="pickup", point="sharptip_up")
    assert "point" not in EventMatch(kind="command_result", command="handover").model_dump()
