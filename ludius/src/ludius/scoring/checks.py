"""Pure checks over scene JSON and the simulator's committed log records."""

from __future__ import annotations

import operator

from ludius.episodes.evaluation import (
    RECORD_STATUS,
    All,
    Any,
    EventCount,
    EventCountAfter,
    EventsInOrder,
    HeldBy,
    Not,
    ObjectAt,
    ObjectInContainer,
    ObjectInRoom,
    RobotAt,
    RobotInRoom,
    RoomClean,
    RoomDevice,
)
from ludius.scoring.event_context import contextual_records

# Selectors a record answers with a list (everyone who heard, everyone who
# saw): the match names one of them.
MEMBERSHIP = frozenset({"heard_by", "witnessed_by"})


def match_fields(record: dict) -> dict:
    """A log record in the vocabulary an `EventMatch` is written in.

    The record's own fields and its event's are read side by side. Where a
    record type spells a selector its own way, the selector's name is added
    beside it.
    """
    fields = {**record, **record.get("event", {})}
    kind = record.get("record", "")
    if kind == "utterance_started":
        # Missing hearing evidence is a corrupt log, not an empty listener set.
        fields["heard_by"] = [
            actor for actor, hearing in record["listeners"].items() if hearing["eligible_at_start"]
        ]
    if kind in RECORD_STATUS:
        fields["status"] = RECORD_STATUS[kind]
    if kind.startswith("action_"):
        action = record["action"]
        fields["kind"] = action["kind"]
        if "room_id" in action:
            fields["room_id"] = action["room_id"]
        if action.get("id") is not None:
            fields["source_action_id"] = action["id"]
    if fields.get("kind") == "command_result":
        fields["status"] = "finished"
        fields["outcome"] = fields["output"]
    if "stimulus_kind" in fields:
        fields["kind"] = fields["stimulus_kind"]
    if "thing_id" in fields:
        fields["object_id"] = fields["thing_id"]
    return fields


def matches_record(match, record: dict) -> bool:
    selectors = match.model_dump(exclude_none=True)
    if record.get("record") == "reaction_effect" and "object_id" in selectors:
        # A reaction's effect names every thing it changed; the match asks
        # for one of them.
        object_id = selectors.pop("object_id")
        # A missing effect is corrupt evidence, not a valid nonmatching record.
        if object_id not in record["effect"].get("things", {}):
            return False
    fields = match_fields(record)
    return all(
        value in fields[key]
        if key in MEMBERSHIP and isinstance(fields.get(key), list)
        else fields.get(key) == value
        for key, value in selectors.items()
    )


def unique_records(records: list[dict]) -> list[dict]:
    by_id = {}
    for record in records:
        record_id = record["record_id"]
        if record_id in by_id and by_id[record_id] != record:
            raise ValueError(f"conflicting record id: {record_id}")
        by_id[record_id] = record
    return sorted(by_id.values(), key=lambda record: record["seq"])


def evaluate_check(check, state: dict, records: list[dict]) -> bool:
    if isinstance(check, All | Any):
        values = [evaluate_check(child, state, records) for child in check.checks]
        return all(values) if isinstance(check, All) else any(values)
    if isinstance(check, Not):
        return not evaluate_check(check.check, state, records)
    if isinstance(check, RobotAt):
        return state["robot"]["place"] == check.place and state["robot"]["at"] == check.at
    if isinstance(check, RobotInRoom):
        return state["robot"]["place"] == check.room_id
    if isinstance(check, RoomDevice):
        return state["rooms"][check.room_id][check.device] == check.value
    if isinstance(check, RoomClean):
        return not state["rooms"][check.room_id]["spills"]
    if isinstance(check, HeldBy):
        actor = state["robot"] if check.actor_id == "robot" else state["people"][check.actor_id]
        return check.object_id in actor["holding"].values()
    if isinstance(check, ObjectInContainer):
        return state["things"][check.object_id].get("inside") == check.container_id
    if isinstance(check, ObjectInRoom | ObjectAt):
        thing = state["things"][check.object_id]
        if isinstance(check, ObjectAt):
            return (thing["place"], thing["at"]) == (check.place, check.at)
        located_id = check.object_id
        while thing.get("inside") is not None:
            located_id = thing["inside"]
            thing = state["things"][located_id]
        room = thing["place"]
        if room is None:
            holders = [
                actor
                for actor in [state["robot"], *state["people"].values()]
                if located_id in actor["holding"].values()
            ]
            if len(holders) != 1:
                raise ValueError(f"{check.object_id}: expected exactly one holder")
            room = holders[0]["place"]
        return room == check.room_id
    records = contextual_records(unique_records(records))
    if isinstance(check, EventCount):
        if isinstance(check, EventCountAfter):
            boundary = next((r["seq"] for r in records if matches_record(check.after, r)), None)
            if boundary is None:
                return False
            records = [r for r in records if r["seq"] > boundary]
        count = sum(matches_record(check.match, row) for row in records)
        return getattr(operator, check.op)(count, check.value)
    if isinstance(check, EventsInOrder):
        remaining = iter(records)
        previous = -1
        for match in check.matches:
            found = next(
                (row for row in remaining if row["seq"] > previous and matches_record(match, row)),
                None,
            )
            if found is None:
                return False
            previous = found["seq"]
        return True
    raise TypeError(f"unsupported check: {check}")
