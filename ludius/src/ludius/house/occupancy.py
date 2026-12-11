"""Measured floor bodies shared by placement, movement, and perception."""

from dataclasses import dataclass

from ludius.house.body import BODY_R_M, PERSON_HEIGHT_M, ROBOT_EYE_M, ROBOT_R_M, SIGHT_AIM_RISE
from ludius.house.floor_placements import FloorPlacements, Vec3


@dataclass(frozen=True)
class ActorGeometry:
    key: str
    at: Vec3
    head: Vec3
    bounds_min: Vec3
    bounds_max: Vec3


def floor_body(person, catalog: FloorPlacements | None):
    if catalog is None:
        raise ValueError("floor posture requires a baked floor placement catalogue")
    return catalog.require(
        person.floor_placement, avatar=person.avatar, room=person.place, start_anchor=person.at
    )


def actor_geometry(actor, scene, places, catalog):
    person = scene.robot if actor == "robot" else scene.people[actor]
    if person.place is None:
        raise ValueError(f"{actor} is outside the house")
    if actor != "robot" and person.posture == "lying_on_floor":
        pose = floor_body(person, catalog)
        center = tuple((a + b) / 2 for a, b in zip(pose.bounds_min, pose.bounds_max, strict=True))
        return ActorGeometry(pose.key, center, pose.head, pose.bounds_min, pose.bounds_max)
    anchor = places.room(person.place).anchor(person.at)
    x, y, z = anchor.at
    radius = ROBOT_R_M if actor == "robot" else BODY_R_M
    rise = ROBOT_EYE_M if actor == "robot" else SIGHT_AIM_RISE[anchor.kind]
    return ActorGeometry(
        f"{person.place}/{person.at}",
        anchor.at,
        (x, y, z + rise),
        (x - radius, y - radius, z),
        (x + radius, y + radius, z + PERSON_HEIGHT_M),
    )


def overlaps(a_lo, a_hi, b_lo, b_hi):
    return all(a < d and c < b for a, b, c, d in zip(a_lo, a_hi, b_lo, b_hi, strict=True))


def segment_hits(start, end, lo, hi, *, margin=0.0):
    """Slab intersection with a box expanded horizontally by body radius."""
    first, last = 0.0, 1.0
    for axis in range(3):
        low, high = lo[axis], hi[axis]
        if axis < 2:
            low -= margin
            high += margin
        delta = end[axis] - start[axis]
        if abs(delta) < 1e-12:
            if start[axis] < low or start[axis] > high:
                return False
            continue
        a, b = sorted(((low - start[axis]) / delta, (high - start[axis]) / delta))
        first, last = max(first, a), min(last, b)
        if first > last:
            return False
    return True


def floor_bodies(scene, catalog):
    return {
        name: floor_body(p, catalog)
        for name, p in scene.people.items()
        if p.posture == "lying_on_floor"
    }


def validate_floor_occupancy(scene, places, catalog, doors=None):
    bodies = floor_bodies(scene, catalog)
    if not bodies:
        return
    if catalog.house_key != scene.house_key:
        raise ValueError("floor placement belongs to a different house")
    if doors is not None and set(catalog.door_bounds) != {d.id for d in doors.leaves}:
        raise ValueError("floor placement door inventory differs from house")
    actors = {
        name: actor_geometry(name, scene, places, catalog)
        for name in ("robot", *scene.people)
        if name == "robot" or scene.people[name].place is not None
    }
    for name, body in bodies.items():
        for other, geometry in actors.items():
            if other != name and overlaps(
                body.bounds_min, body.bounds_max, geometry.bounds_min, geometry.bounds_max
            ):
                raise ValueError(f"floor body {name} overlaps {other}")
        for door_id, states in catalog.door_bounds.items():
            state = "closed" if door_id in scene.closed_doors else "open"
            lo, hi = states[state]
            if overlaps(body.bounds_min, body.bounds_max, lo, hi):
                raise ValueError(f"floor body {name} overlaps {state} door {door_id}")


def robot_motion_blocked(scene, start, end, catalog):
    for body in floor_bodies(scene, catalog).values():
        # The feet travel at floor height; expand the obstacle down by robot height.
        lo = (*body.bounds_min[:2], body.bounds_min[2] - PERSON_HEIGHT_M)
        if segment_hits(start, end, lo, body.bounds_max, margin=ROBOT_R_M):
            return True
    return False


def validate_robot_motion(scene, start, end, catalog):
    if robot_motion_blocked(scene, start, end, catalog):
        raise ValueError("robot motion crosses a floor body")


def validate_door_motion(scene, door_id, catalog):
    for name, body in floor_bodies(scene, catalog).items():
        lo, hi = catalog.door_bounds[door_id]["sweep"]
        if overlaps(body.bounds_min, body.bounds_max, lo, hi):
            raise ValueError(f"door {door_id} sweep crosses floor body {name}")
