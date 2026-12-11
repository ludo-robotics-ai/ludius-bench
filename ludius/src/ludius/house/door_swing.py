"""Floor spots an open door leaf stands over, read at load rather than baked.

`doors.json` holds the closed leaf but not the hinge it turns about, and the
two ends of a closed leaf swing it into opposite rooms. The editor's
`draft.json` authors the hinge (`door_hinge_position`), so the open leaf is
the closed box turned about it from `closed_z` to `open_z`. Reading it here
keeps the bake, and so every published house's measuring digest, unchanged.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from ludius.house.body import BODY_R_M
from ludius.house.doors import Door, Doors
from ludius.house.places import Places
from ludius.spots import spot_name

# How far an authored hinge may sit from its closed leaf's box.
HINGE_TOLERANCE_M = 0.05


def box_gap(center, half, yaw, x, y) -> float:
    """Flat distance from (x, y) to an oriented box, 0 inside it."""
    dx, dy = x - center[0], y - center[1]
    c, s = math.cos(yaw), math.sin(yaw)
    return math.hypot(
        max(abs(c * dx + s * dy) - half[0], 0), max(abs(-s * dx + c * dy) - half[1], 0)
    )


def open_box(door: Door, hinge) -> tuple[tuple[float, float], tuple[float, ...], float]:
    """The leaf's box turned about `hinge` from its closed to its open angle."""
    turn = door.open_z - door.closed_z
    c, s = math.cos(turn), math.sin(turn)
    rx, ry = door.center[0] - hinge[0], door.center[1] - hinge[1]
    return (hinge[0] + c * rx - s * ry, hinge[1] + s * rx + c * ry), door.half, door.yaw + turn


def swung_spots(door: Door, hinge, places: Places) -> tuple[str, ...]:
    """Floor spots of the door's rooms a body would overlap with the leaf open."""
    center, half, yaw = open_box(door, hinge)
    return tuple(
        spot_name(room, anchor.name)
        for room in door.rooms
        if room is not None
        for anchor in places.room(room).of_kind("floor")
        if box_gap(center, half, yaw, *anchor.at[:2]) < BODY_R_M
    )


def leaf_hinge(door: Door, hinge) -> tuple[float, float] | None:
    """`hinge` when it sits on one end of the leaf's long edge, else None."""
    along, across = (0, 1) if door.half[0] > door.half[1] else (1, 0)
    local = door.local((hinge[0], hinge[1], door.center[2]))
    on_end = abs(abs(local[along]) - door.half[along]) <= HINGE_TOLERANCE_M
    in_leaf = abs(local[across]) <= door.half[across] + HINGE_TOLERANCE_M
    return (hinge[0], hinge[1]) if on_end and in_leaf else None


def draft_hinges(draft: dict, doors: Doors) -> dict[str, tuple[float, float]]:
    """Each leaf's authored hinge, from the one draft door standing on that
    leaf, on one end of the leaf's long edge."""
    authored = [e for e in draft["entities"] if "door_hinge_position" in e]
    found = {}
    for door in doors.leaves:
        mine = [
            e
            for e in authored
            if box_gap(door.center, door.half, door.yaw, *e["position"][:2]) <= HINGE_TOLERANCE_M
        ]
        if len(mine) != 1:
            raise ValueError(f"{door.id}: {len(mine)} draft doors on the leaf, need 1")
        hinge = leaf_hinge(door, mine[0]["door_hinge_position"])
        if hinge is None:
            raise ValueError(f"{door.id}: its draft hinge is not on an end of the leaf")
        found[door.id] = hinge
    return found


def load_door_swings(house_dir: Path, doors: Doors, places: Places) -> dict[str, tuple[str, ...]]:
    """Per leaf, the floor spots it stands over while open."""
    if not doors.leaves:
        return {}
    draft = json.loads((house_dir / "draft.json").read_text())
    hinges = draft_hinges(draft, doors)
    return {d.id: swung_spots(d, hinges[d.id], places) for d in doors.leaves}
