"""Versioned physical leaves. Closed oriented boxes conservatively gate rays and bodies."""

from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, model_validator

from ludius.spots import split_spot, spot_name

DOORS_SCHEMA = 1
DOOR_REACH_M = 1.0
PERSON_BLOCKING_M = 0.75
GEOMETRY_EPS = 1e-9


def door_open_swing(open_z: float) -> float:
    return round(open_z / math.pi) * math.pi


def door_shut_swing(open_z: float) -> float:
    return math.pi / 2 + round((open_z - math.pi / 2) / math.pi) * math.pi


class Door(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    id: str
    rooms: tuple[str, str | None]
    approaches: dict[str, str]
    reachable: tuple[str, ...]
    center: tuple[float, float, float]
    half: tuple[float, float, float]
    yaw: float
    open_z: float
    closed_z: float

    @model_validator(mode="after")
    def valid(self):
        if (
            not self.id
            or len(set(self.rooms)) != 2
            or set(self.approaches) != {r for r in self.rooms if r is not None}
        ):
            raise ValueError("door needs an identity and approaches in two distinct rooms")
        if min(self.half) <= 0:
            raise ValueError("door box must have positive dimensions")
        if any(split_spot(s)[0] != r for r, s in self.approaches.items()):
            raise ValueError("approach must belong to its room")
        if not set(self.approaches.values()) <= set(self.reachable):
            raise ValueError("approaches must be reachable")
        return self

    def local(self, point):
        x, y, z = (a - b for a, b in zip(point, self.center, strict=True))
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return c * x + s * y, -s * x + c * y, z

    def distance(self, point):
        x, y, _ = self.local(point)
        return math.hypot(max(abs(x) - self.half[0], 0), max(abs(y) - self.half[1], 0))

    def person_blocks(self, room, at) -> bool:
        """Inclusive XY distance from the closed leaf, in a bordering interior room."""
        return (
            room is not None
            and room in self.rooms
            and self.distance(at) <= PERSON_BLOCKING_M + GEOMETRY_EPS
        )

    def blocks(self, start, end, margin=0.0):
        a, b = self.local(start), self.local(end)
        enter, leave = 0.0, 1.0
        for i in range(3):
            extent = self.half[i] + (margin if i < 2 else 0.0)
            delta = b[i] - a[i]
            if abs(delta) < 1e-12:
                if abs(a[i]) > extent:
                    return False
                continue
            lo, hi = sorted(((-extent - a[i]) / delta, (extent - a[i]) / delta))
            enter, leave = max(enter, lo), min(leave, hi)
            if enter > leave:
                return False
        return True


class Doors(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    schema_version: Literal[1] = DOORS_SCHEMA
    house_key: str
    leaves: tuple[Door, ...]

    @model_validator(mode="after")
    def unique(self):
        if len({d.id for d in self.leaves}) != len(self.leaves):
            raise ValueError("duplicate physical door id")
        return self

    def rename_spots(self, renames):
        """Carry approaches and adjacent zone names through a floor-spot partition."""
        leaves = []
        for door in self.leaves:
            approaches = {r: renames.get(s, s) for r, s in door.approaches.items()}
            rooms = {r: split_spot(s)[0] for r, s in approaches.items()}
            leaves.append(
                Door.model_validate(
                    {
                        **door.model_dump(),
                        "rooms": tuple(None if r is None else rooms[r] for r in door.rooms),
                        "approaches": {rooms[r]: s for r, s in approaches.items()},
                        "reachable": tuple(renames.get(s, s) for s in door.reachable),
                    }
                )
            )
        return self.model_copy(update={"leaves": tuple(leaves)})

    def blocking_anchors(self, places) -> dict[str, tuple[str, ...]]:
        """Measured standable person placements that block each physical doorway."""
        return {
            door.id: tuple(
                spot_name(room.name, anchor.name)
                for room in places.rooms
                for anchor in room.of_kind("floor")
                if door.person_blocks(room.name, anchor.at)
            )
            for door in self.leaves
        }

    def closed(self, ids):
        unknown = set(ids) - {d.id for d in self.leaves}
        if unknown:
            raise ValueError(f"unknown closed door IDs: {sorted(unknown)}")
        return tuple(d for d in self.leaves if d.id in ids)

    def resolve_knock(self, spot, at, toward) -> Door | None:
        """Find the nearest reachable door within 45 degrees of the robot's facing."""
        dx, dy = toward[0] - at[0], toward[1] - at[1]
        length = math.hypot(dx, dy)
        if length < 1e-6:
            return None
        candidates = []
        for door in self.leaves:
            if spot not in door.reachable or door.distance(at) > DOOR_REACH_M + GEOMETRY_EPS:
                continue
            x, y = door.center[0] - at[0], door.center[1] - at[1]
            if dx * x + dy * y >= length * math.hypot(x, y) / math.sqrt(2) - 1e-9:
                candidates.append(door)
        return min(candidates, key=lambda d: (d.distance(at), d.id)) if candidates else None

    def resolve(self, room_id, spot, at):
        candidates = [
            d
            for d in self.leaves
            if room_id in d.rooms
            and spot in d.reachable
            and d.distance(at) <= DOOR_REACH_M + GEOMETRY_EPS
        ]
        if not candidates:
            raise KeyError("no door to that room is within reach from here")
        if len(candidates) != 1:
            raise KeyError("ambiguous room: more than one door is within reach")
        return candidates[0]
