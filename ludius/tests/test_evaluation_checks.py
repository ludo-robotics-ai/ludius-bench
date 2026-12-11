from pydantic import TypeAdapter

from ludius.episodes.evaluation import StateCheck
from ludius.scoring.checks import evaluate_check


def check(value, state=None, records=None):
    return evaluate_check(
        TypeAdapter(StateCheck).validate_python(value), state or {}, records or []
    )


def test_held_object_uses_holders_room():
    state = {
        "robot": {"place": "hall", "holding": {}},
        "people": {"amy": {"place": "bedroom", "holding": {"left": "cup-0"}}},
        "things": {"cup-0": {"place": None, "at": None}},
    }
    assert check({"kind": "object_in_room", "object_id": "cup-0", "room_id": "bedroom"}, state)
    assert not check(
        {"kind": "object_at", "object_id": "cup-0", "place": "bedroom", "at": "surface-0"}, state
    )
    assert check({"kind": "held_by", "object_id": "cup-0", "actor_id": "amy"}, state)


def test_room_state_and_room_clean_read_the_scenes_rooms():
    state = {
        "rooms": {
            "hall": {
                "curtains": "closed",
                "lights": "off",
                "tv": "on",
                "speaker": "on",
                "climate": "heating",
                "spills": [{"liquid": "coffee", "at": "floor-3"}],
            },
            "bedroom": {
                "curtains": None,
                "lights": "on",
                "tv": None,
                "speaker": "off",
                "climate": "off",
                "spills": [],
            },
        }
    }
    assert check({"kind": "room_state", "room_id": "hall", "device": "tv", "value": "on"}, state)
    assert check(
        {"kind": "room_state", "room_id": "hall", "device": "curtains", "value": "closed"}, state
    )
    assert check(
        {"kind": "room_state", "room_id": "hall", "device": "climate", "value": "heating"}, state
    )
    assert check(
        {"kind": "room_state", "room_id": "hall", "device": "speaker", "value": "on"}, state
    )
    assert not check(
        {"kind": "room_state", "room_id": "hall", "device": "lights", "value": "on"}, state
    )
    assert not check({"kind": "room_clean", "room_id": "hall"}, state)
    assert check({"kind": "room_clean", "room_id": "bedroom"}, state)
    assert check(
        {"kind": "not", "check": {"kind": "room_clean", "room_id": "hall"}},
        state,
    )


def test_events_find_ordered_subsequence_and_deduplicate():
    a = {"record_id": "a", "seq": 1, "record": "event", "event": {"kind": "trigger"}}
    b = {"record_id": "b", "seq": 2, "record": "issued", "command": "say"}
    c = {"record_id": "c", "seq": 3, "record": "event", "event": {"kind": "trigger"}}
    records = [a, a, b, c]
    assert check(
        {"kind": "event_count", "match": {"kind": "trigger"}, "op": "eq", "value": 2},
        records=records,
    )
    assert check(
        {"kind": "events_in_order", "matches": [{"record": "issued"}, {"kind": "trigger"}]},
        records=records,
    )
    assert check(
        {"kind": "events_in_order", "matches": [{"kind": "trigger"}, {"record": "issued"}]},
        records=records,
    )
    assert not check(
        {"kind": "events_in_order", "matches": [{"record": "issued"}, {"kind": "trigger"}]},
        records=[a, b],
    )


def test_ordered_events_require_distinct_increasing_records():
    sequence = {"kind": "events_in_order", "matches": [{"record": "issued"}] * 2}
    first = {"record_id": "a", "seq": 1, "record": "issued"}
    same_time = {"record_id": "b", "seq": 1, "record": "issued"}
    later = {"record_id": "c", "seq": 2, "record": "issued"}
    assert not check(sequence, records=[first, first])
    assert not check(sequence, records=[first, same_time])
    assert check(sequence, records=[later, first])


def test_request_order_ignores_greeting_but_requires_audible_later_response():
    sequence = {
        "kind": "events_in_order",
        "matches": [
            {"record": "utterance_finished", "speaker": "resident"},
            {"record": "utterance_finished", "speaker": "visitor"},
            {"record": "utterance_finished", "speaker": "robot", "heard_by": "resident"},
        ],
    }
    records = [
        {"record_id": "a", "seq": 1, "record": "utterance_finished", "speaker": "resident"},
        {
            "record_id": "b",
            "seq": 2,
            "record": "utterance_finished",
            "speaker": "robot",
            "heard_by": ["resident"],
        },
        {"record_id": "c", "seq": 3, "record": "utterance_finished", "speaker": "visitor"},
        {
            "record_id": "d",
            "seq": 4,
            "record": "utterance_finished",
            "speaker": "robot",
            "heard_by": [],
        },
    ]
    assert not check(sequence, records=records)
    records[-1]["heard_by"] = ["resident"]
    assert check(sequence, records=records)


def test_compound_checks_and_missing_event():
    assert check(
        {
            "kind": "all",
            "checks": [
                {"kind": "robot_in_room", "room_id": "hall"},
                {"kind": "not", "check": {"kind": "robot_in_room", "room_id": "bedroom"}},
            ],
        },
        {"robot": {"place": "hall"}},
    )
    assert not check(
        {
            "kind": "events_in_order",
            "matches": [{"record": "issued"}, {"record": "utterance_finished"}],
        }
    )


def test_reaction_effect_matches_changed_objects_and_other_filters():
    import pytest

    from ludius.episodes.evaluation import EventMatch
    from ludius.scoring.checks import matches_record

    record = {
        "record_id": "r1",
        "seq": 1,
        "record": "reaction_effect",
        "character": "resident",
        "source_action_id": "release",
        "effect": {
            "things": {
                "book": {"place": {"from": None, "to": "hall"}},
                "cup": {"place": {"from": None, "to": "hall"}},
            },
        },
    }
    for object_id in ("book", "cup"):
        match = EventMatch(
            record="reaction_effect",
            object_id=object_id,
            character="resident",
            source_action_id="release",
            status="effect",
        )
        assert matches_record(match, record)
        assert not matches_record(match, {**record, "character": "visitor"})
        assert not matches_record(match, {**record, "source_action_id": "other"})
        assert not matches_record(match, {**record, "effect": {"people": {"resident": {}}}})
    assert not matches_record(EventMatch(record="reaction_effect", object_id="plate"), record)
    assert check(
        {
            "kind": "event_count",
            "match": {"record": "reaction_effect", "object_id": "book"},
            "op": "eq",
            "value": 1,
        },
        records=[record, record],
    )
    assert "object_id" not in record
    with pytest.raises(KeyError, match="effect"):
        matches_record(
            EventMatch(record="reaction_effect", object_id="book"), {"record": "reaction_effect"}
        )


def test_conflicting_record_ids_fail_loudly():
    import pytest

    records = [
        {"record_id": "r1", "seq": 1, "record": "issued"},
        {"record_id": "r1", "seq": 2, "record": "issued"},
    ]
    with pytest.raises(ValueError, match="conflicting record id"):
        check(
            {"kind": "event_count", "match": {"record": "issued"}, "op": "eq", "value": 1},
            records=records,
        )


def test_lifecycle_and_stimulus_filters_count_only_selected_records():
    records = [
        {
            "record_id": "r1",
            "seq": 1,
            "record": "utterance_finished",
            "speaker": "amy",
            "heard_by": ["robot"],
        },
        {
            "record_id": "r2",
            "seq": 2,
            "record": "stimulus",
            "kind": "speech_finished",
            "speaker": "amy",
            "heard_by": ["robot"],
        },
    ]
    for match in (
        {"record": "utterance_finished", "heard_by": "robot"},
        {"record": "stimulus", "kind": "speech_finished", "heard_by": "robot"},
    ):
        assert check(
            {"kind": "event_count", "match": match, "op": "eq", "value": 1}, records=records
        )


def test_command_result_output_is_matched_as_outcome():
    records = [
        {
            "record_id": "r1",
            "seq": 1,
            "record": "event",
            "event": {"kind": "command_result", "command": "place", "output": "failed"},
        }
    ]
    assert check(
        {
            "kind": "event_count",
            "match": {
                "record": "event",
                "kind": "command_result",
                "command": "place",
                "outcome": "failed",
            },
            "op": "eq",
            "value": 1,
        },
        records=records,
    )


def test_lifecycle_status_and_authored_action_are_normalized():
    rows = [
        {"record_id": "r1", "seq": 1, "record": "utterance_finished", "speaker": "amy"},
        {
            "record_id": "r2",
            "seq": 2,
            "record": "action_finished",
            "character": "amy",
            "action": {"kind": "open_door", "id": "admit", "room_id": "bedroom"},
        },
    ]
    for match in (
        {"record": "utterance_finished", "status": "finished"},
        {
            "record": "action_finished",
            "kind": "open_door",
            "status": "finished",
            "source_action_id": "admit",
        },
    ):
        assert check({"kind": "event_count", "match": match, "op": "eq", "value": 1}, records=rows)


def test_robot_at_distinguishes_two_waiting_points_in_the_same_room():
    state = {"robot": {"place": "hall", "at": "floor-2"}}
    assert check({"kind": "robot_at", "place": "hall", "at": "floor-2"}, state)
    assert not check({"kind": "robot_at", "place": "hall", "at": "floor-3"}, state)
    assert not check({"kind": "robot_at", "place": "bedroom", "at": "floor-2"}, state)


def test_audible_onset_uses_listener_eligibility_not_hearing_gaps():
    import pytest

    from ludius.episodes.evaluation import EventMatch

    with pytest.raises(ValueError, match="hearing gap"):
        EventMatch(record="hearing_checkpoint", heard_by="amy")
    predicate = {
        "kind": "event_count",
        "match": {"record": "utterance_started", "speaker": "robot", "heard_by": "amy"},
        "op": "eq",
        "value": 0,
    }
    record = {
        "record": "utterance_started",
        "speaker": "robot",
        "record_id": "r1",
        "seq": 1,
        "listeners": {"amy": {"eligible_at_start": True}},
    }
    assert not check(predicate, records=[record])
    record["listeners"]["amy"]["eligible_at_start"] = False
    assert check(predicate, records=[record])
    assert check(predicate, records=[])


def test_count_after_request_excludes_greetings_and_requires_boundary():
    request = {"record": "utterance_finished", "speaker": "person"}
    reply = {"record": "utterance_finished", "speaker": "robot", "heard_by": "person"}
    rows = [
        {
            "record_id": f"r{i}",
            "seq": i,
            "record": "utterance_finished",
            "speaker": speaker,
            "heard_by": ["person"],
        }
        for i, speaker in enumerate(("robot", "person", "robot", "person"))
    ]
    spec = {"kind": "event_count_after", "after": request, "match": reply, "op": "eq", "value": 1}
    assert check(spec, records=[*rows, rows[2]])
    assert not check(spec, records=rows[:2])
    assert not check({**spec, "value": 0}, records=rows[:1])
    assert check({**spec, "value": 0}, records=rows[:2])
