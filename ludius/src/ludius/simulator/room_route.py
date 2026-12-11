"""Entry and obstruction-frontier routing over measured floor topology."""

from __future__ import annotations

import math
from dataclasses import dataclass

from ludius.house import BODY_R_M, ENTRANCE, Edge, split_spot
from ludius.scene import Scene
from ludius.simulator.route import paths
from ludius.simulator.world import World

ENTRY_DEPTH_M = 0.5

# A doorstep is where the robot waits by a room's door, named after the room.
# The living room is the room the others' doors open onto, so it has none.
# Nor has the entrance: an editor house carves it out of the room the front
# door opens into (`house/entrance.py`), which can give it the approach of the
# next room's door.
DOORSTEP_SUFFIX = "-doorstep"
NO_DOORSTEP = frozenset({"living-room", ENTRANCE})


@dataclass(frozen=True)
class RoomRoute:
    chain: tuple[str, ...]
    outcome: str
    # Where the robot turns at the end; None keeps the way it walked.
    toward: tuple[float, float] | None = None


def doorsteps(world: World) -> dict[str, str]:
    """Each doorstep by name, and its room: every room a physical door
    separates from another room, but those in `NO_DOORSTEP`. A front door has
    no outside to wait on, so it makes none."""
    return {
        f"{room}{DOORSTEP_SUFFIX}": room
        for door in world.doors.leaves
        if None not in door.rooms
        for room in door.rooms
        if room not in NO_DOORSTEP
    }


def entries(world: World, room: str):
    """Crossing edges paired with existing anchors nearest a measured interior point."""
    spots = world.spots()
    own = {s: at for s, at in spots.items() if split_spot(s)[0] == room}
    inner = tuple(e for e in world.nav.edges if e.a in own and e.b in own)
    found = []
    for edge in world.nav.edges:
        if (edge.a in own) == (edge.b in own):
            continue
        inside, outside = (edge.a, edge.b) if edge.a in own else (edge.b, edge.a)
        a, b = spots[outside], spots[inside]
        doors = [
            d
            for d in world.doors.leaves
            if room in d.rooms
            and d.blocks(
                (a[0], a[1], a[2] + world.nav.eye_m), (b[0], b[1], b[2] + world.nav.eye_m), BODY_R_M
            )
        ]
        if doors:
            door = min(doors, key=lambda d: (d.distance(b), d.id))
            axis = 0 if door.half[0] < door.half[1] else 1
            normal = (
                (math.cos(door.yaw), math.sin(door.yaw))
                if axis == 0
                else (-math.sin(door.yaw), math.cos(door.yaw))
            )
            sign = 1 if door.local(b)[axis] >= 0 else -1
            desired = tuple(door.center[i] + sign * ENTRY_DEPTH_M * normal[i] for i in range(2))
        else:
            length = math.dist(a[:2], b[:2])
            if length == 0:
                raise ValueError("room boundary crossing has no measured direction")
            desired = tuple(
                (a[i] + b[i]) / 2 + ENTRY_DEPTH_M * (b[i] - a[i]) / length for i in range(2)
            )
        # This full-topology anchor is the blocked-frontier goal. Successful
        # entry selects again below from the currently usable interior graph.
        _, reachable = paths(inner, inside)
        frontier_goal = min(reachable, key=lambda s: (math.dist(spots[s][:2], desired), s))
        found.append((outside, inside, frontier_goal, edge, desired))
    if not found:
        raise ValueError(f"room {room!r} has no measured entrance")
    return found


def room_route(scene: Scene, world: World, room: str, here: str) -> RoomRoute:
    world.places.room(room)
    if split_spot(here)[0] == room:
        return RoomRoute((here,), "success")
    candidates = entries(world, room)
    usable = world.topology(scene).movement_edges(here)
    own = {s for s in world.spots() if split_spot(s)[0] == room}
    distances, chains = paths(tuple(e for e in usable if e.a not in own and e.b not in own), here)
    inner = tuple(e for e in usable if e.a in own and e.b in own)
    choices = []
    spots = world.spots()
    for outside, inside, _anchor, edge, desired in candidates:
        if edge not in usable or outside not in chains:
            continue
        depth, route = paths(inner, inside)
        anchor = min(route, key=lambda s: (math.dist(spots[s][:2], desired), s))
        choices.append(
            (
                distances[outside] + edge.d_m + depth[anchor],
                anchor,
                [*chains[outside], *route[anchor]],
            )
        )
    if choices:
        return RoomRoute(tuple(min(choices)[2]), "success")
    return frontier_route(
        world.nav.edges, usable, here, {a for _, _, a, _, _ in candidates}, f"room {room!r}"
    )


def frontier_route(
    full: tuple[Edge, ...], usable: tuple[Edge, ...], here: str, goals: set[str], destination: str
) -> RoomRoute:
    # Retain the full graph beyond a blocked frontier. A far side must lead
    # toward the room without returning through the already reachable piece.
    distances, chains = paths(usable, here)
    beyond = tuple(e for e in full if e.a not in chains and e.b not in chains)
    frontiers = []
    for edge in full:
        if (edge.a in chains) == (edge.b in chains):
            continue
        near, far = (edge.a, edge.b) if edge.a in chains else (edge.b, edge.a)
        rest, _ = paths(beyond, far)
        remaining = [rest[g] for g in goals if g in rest]
        if remaining:
            frontiers.append((distances[near] + edge.d_m + min(remaining), near))
    if not frontiers:
        raise ValueError(f"no route to {destination} in the measured topology")
    _, frontier = min(frontiers)
    return RoomRoute(tuple(chains[frontier]), "failed")


def doorstep_route(scene: Scene, world: World, room: str, here: str) -> RoomRoute:
    """Reach a measured door approach of `room` on the robot's own side of the
    door, turned to that door: inside when it stands in the room, outside
    otherwise. The walk never passes through a door of `room`; an open side
    of the room is floor like any other (in some houses the living room
    reaches the entrance only across an open kitchen)."""
    inside = split_spot(here)[0] == room
    spots = world.spots()
    lift = world.nav.eye_m

    def ours(spot: str) -> bool:
        return (split_spot(spot)[0] == room) == inside

    def through_door(e) -> bool:
        if (split_spot(e.a)[0] == room) == (split_spot(e.b)[0] == room):
            return False
        a, b = spots[e.a], spots[e.b]
        return any(
            d.blocks((a[0], a[1], a[2] + lift), (b[0], b[1], b[2] + lift), BODY_R_M) for d in doors
        )

    doors = [d for d in world.doors.leaves if room in d.rooms and None not in d.rooms]
    goals = {s for d in doors for s in d.reachable if ours(s)}
    full = tuple(e for e in world.nav.edges if not through_door(e))
    usable = tuple(e for e in world.topology(scene).movement_edges(here) if not through_door(e))
    distances, chains = paths(usable, here)
    approaches = {s for d in doors for s in d.approaches.values() if ours(s)}
    reachable = goals.intersection(chains)
    if not reachable:
        return frontier_route(full, usable, here, goals, f"the doorstep of {room!r}")
    target = min(reachable, key=lambda s: (s not in approaches, distances[s], s))
    at = spots[target]
    door = min((d for d in doors if target in d.reachable), key=lambda d: (d.distance(at), d.id))
    return RoomRoute(tuple(chains[target]), "success", door.center[:2])
