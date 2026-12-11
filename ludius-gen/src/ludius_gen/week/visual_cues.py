"""Map authored human cues to supported body and expression channels."""

import math

from ludius.house.body import CLOSEST_M, legible_within
from ludius.scene import GESTURES, MOODS

# The normalizer owns documented language aliases, not renderer geometry.
from ludius_gen.week.scene_normalize import _mood
from ludius_gen.week.staging import POSTURES


def bind_visual_cues(specs, house):
    for spec in specs:
        people = {p.person: p for p in spec.present}
        for cue in spec.scene_plan.get("evidence", []):
            kind, value = cue["kind"], cue["value"]
            if kind not in {"posture", "gesture", "state"}:
                continue
            person = people[cue["person"]]
            if value in POSTURES:
                if person.posture != value:
                    raise ValueError(f"{spec.id}: posture cue contradicts the authored body")
            elif value == "tired":
                # Author-approved cue: keep both face and body channels while
                # the retired gesture name remains outside the scene vocabulary.
                if person.gesture not in {None, "tiresome"}:
                    raise ValueError(f"{spec.id}: conflicting gestures for {person.person}")
                if person.mood not in {"neutral", "fatigue"}:
                    raise ValueError(f"{spec.id}: conflicting state and mood for {person.person}")
                person.gesture, person.mood = "tiresome", "fatigue"
            elif value in GESTURES:
                if person.gesture not in {None, value}:
                    raise ValueError(f"{spec.id}: conflicting gestures for {person.person}")
                person.gesture = value
            else:
                mood = _mood(value)
                if person.mood not in {"neutral", mood}:
                    raise ValueError(f"{spec.id}: conflicting state and mood for {person.person}")
                person.mood = mood
        used = set()
        for person in spec.present:
            if person.mood not in MOODS or person.gesture not in {*GESTURES, None}:
                raise ValueError(f"{spec.id}: unsupported expression or gesture")
            if person.gesture and person.posture != "standing":
                raise ValueError(f"{spec.id}: this body gesture requires standing")
            room = person.place or spec.room
            if person.posture in ("standing", "lying_on_floor"):
                continue
            if person.facing not in {None, "away"}:
                # A seat owns body orientation. Preserve an authored social
                # facing cue as gaze, recording the downstream mapping.
                if person.lookat not in {None, person.facing}:
                    raise ValueError(f"{spec.id}: seated facing and gaze request different people")
                spec.scene_plan.setdefault("visual_bindings", {})[person.person] = {
                    "authored_facing": person.facing,
                    "body_orientation": "measured_seat",
                    "lookat": person.facing,
                }
                person.lookat, person.facing = person.facing, None
            if not house.room(room).has_seat:
                raise ValueError(f"{room}: no seat for {person.posture}")
            if not house.layout:
                continue
            seats = house.layout["rooms"][room]["seats"]
            if person.posture == "lying":
                seats = [s for s in seats if "BedFactory" in s["source"]]
            seats = [s for s in seats if (room, s["name"]) not in used]
            if person.at is not None:
                seats = [s for s in seats if s["name"] == person.at]
            if not seats:
                raise ValueError(f"{room}: no free measured seat for {person.posture}")
            person.at = seats[0]["name"]
            used.add((room, person.at))
        if house.layout:
            room = house.layout["rooms"][spec.room]
            seated = [s for s in room["seats"] if (spec.room, s["name"]) in used]
            if seated:
                floors = [
                    f
                    for f in room["floors"]
                    if all(
                        CLOSEST_M <= math.dist(f["at"][:2], s["at"][:2]) <= legible_within(1920)
                        and sum((f["at"][i] - s["at"][i]) * s["facing"][i] for i in (0, 1)) > 0
                        for s in seated
                    )
                ]
                if not floors:
                    raise ValueError(
                        f"{spec.id}: no measured robot anchor facing the occupied seats"
                    )
                spec.robot_at = floors[0]["name"]
