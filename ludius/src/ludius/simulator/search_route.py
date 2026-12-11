"""Selected-room coverage over measured viewpoints and shared movement routes."""

import math
from dataclasses import dataclass

from ludius.house import SIGHT_AIM_RISE, Nav, patrol_cover, split_spot, spot_name
from ludius.scene import Scene
from ludius.simulator.locate import object_room
from ludius.simulator.matcher import Resolution
from ludius.simulator.room_route import frontier_route, room_route
from ludius.simulator.route import first_sight_on, identify_within, nearest_sight_on, paths, patrol
from ludius.simulator.world import World


@dataclass(frozen=True)
class SearchRoute:
    chain: tuple[str, ...]
    outcome: str
    resolution: Resolution | None
    entered: int | None
    coverage: tuple[tuple[int, tuple[str, ...]], ...]
    toward: tuple[float, float] | None = None


def _views(
    nav: Nav,
    spots: dict[str, tuple[float, float, float]],
    targets: dict[str, tuple[float, float, float]],
    radii: dict[str, float] | None = None,
) -> dict[str, set[str]]:
    return {
        spot: {
            t
            for t, at in targets.items()
            if math.dist(xyz[:2], at[:2]) <= min(nav.sight_m, (radii or {}).get(t, nav.sight_m))
            and nav.sees(spot, t)
        }
        for spot, xyz in spots.items()
    }


def _sight_frontier(
    scene: Scene,
    world: World,
    here: str,
    residual: set[str],
    base: dict[str, set[str]],
    current: dict[str, set[str]],
    targets: dict[str, tuple[float, float, float]],
) -> list[str]:
    """Reach the measured near side of a sight-only closed-door obstruction."""
    spots = world.spots()
    distances, chains = paths(world.topology(scene).movement_edges(here), here)
    choices = []
    for spot in sorted(chains):
        for target in sorted((base[spot] - current[spot]) & residual):
            at = spots[spot]
            eye = (at[0], at[1], at[2] + world.nav.eye_m)
            at = targets[target]
            target_room, target_anchor = split_spot(target)
            kind = world.places.room(target_room).anchor(target_anchor).kind
            aim = (at[0], at[1], at[2] + SIGHT_AIM_RISE[kind])
            for door in world.doors.closed(scene.closed_doors):
                if not door.blocks(eye, aim):
                    continue
                axis = 0 if door.half[0] < door.half[1] else 1
                side = door.local(eye)[axis]
                candidates = set(door.approaches.values()) | set(door.reachable)
                for door_anchor in candidates & chains.keys():
                    if door.local(spots[door_anchor])[axis] * side > 0:
                        choices.append((distances[door_anchor], door.id, door_anchor))
    if not choices:
        raise ValueError("uncovered targets have no measured blocking sight frontier")
    return chains[min(choices)[2]]


def search_route(
    scene: Scene,
    world: World,
    room: str,
    sentence: str,
    *,
    entered: bool = False,
    covered: frozenset[str] = frozenset(),
) -> SearchRoute:
    here = spot_name(scene.robot.place, scene.robot.at)
    entry = room_route(scene, world, room, here) if not entered else None
    chain = list(entry.chain) if entry is not None else [here]
    if entry is not None and entry.outcome == "failed":
        return SearchRoute(tuple(chain), "failed", None, None, ())
    entry_index = len(chain) - 1
    spots = world.spots()
    targets = {
        spot_name(room, a.name): a.at
        for a in world.places.room(room).anchors
        if a.kind in ("floor", "surface")
    }
    # The bake's cover check already holds for these targets: they are a
    # room's share of the ones it covered, from the same spots and sight table.
    # Seeing a support from across the room does not identify a small object
    # resting on it. Coverage uses the same angular-size contract as detection.
    radii = {}
    for thing in scene.things.values():
        if thing.place == room and thing.at is not None:
            target = spot_name(room, thing.at)
            radius = identify_within(world.thing_kinds[thing.kind].width_m)
            radii[target] = min(radii.get(target, world.nav.sight_m), radius)
    base = _views(world.nav, spots, targets, radii)
    unseen = set(targets) - set().union(*base.values())
    for target in unseen:
        radii.pop(target, None)
    base = _views(world.nav, spots, targets, radii)
    nav = world.navigation(scene)
    views = _views(nav, spots, targets, radii)
    usable = world.topology(scene).movement_edges(here)
    _, reachable = paths(usable, chain[-1])
    outstanding = set(targets) - set(covered)
    milestones = []

    def credit(index):
        found = views[chain[index]] & outstanding
        if found:
            milestones.append((index, tuple(sorted(found))))
            outstanding.difference_update(found)

    credit(entry_index)
    # The room is covered from inside it, and from next door only what no spot
    # inside sees: a doorway is no wall to sight, and a search of the living
    # room whose cover stood in a bedroom would walk into a room nobody had let
    # the robot into. The inside cover is walked first and next door's last: one
    # patrol over both would go next door whenever a spot there was the nearest,
    # and a living-room search would tour the entrance before the side table it
    # was sent for.
    inside = {s for s in reachable if split_spot(s)[0] == room}
    from_inside = set().union(*(views[s] for s in inside)) & outstanding
    from_outside = set().union(*(views[s] for s in reachable)) & outstanding - from_inside
    for stand, seen in ((inside, from_inside), (reachable.keys() - inside, from_outside)):
        cover = patrol_cover(
            {s: spots[s] for s in stand},
            {t: targets[t] for t in seen},
            views,
            world.nav.sight_m,
        )
        # A cover spot whose targets were all seen on the way is not walked to.
        pending = {s for s in cover if views[s] & outstanding}
        for route in patrol(usable, chain[-1], pending):
            start = len(chain)
            chain.extend(route[1:])
            for index in range(start, len(chain)):
                credit(index)
            pending.intersection_update({s for s in pending if views[s] & outstanding})

    outcome = "not_found"
    if outstanding:
        goals = {s for s in spots if s not in reachable and base[s] & outstanding}
        if goals:
            remainder = frontier_route(
                world.nav.edges,
                usable,
                chain[-1],
                goals,
                f"uncovered targets in room {room!r}",
            ).chain
        else:
            remainder = _sight_frontier(scene, world, chain[-1], outstanding, base, views, targets)
        start = len(chain)
        chain.extend(remainder[1:])
        for index in range(start, len(chain)):
            credit(index)
        outcome = "failed"

    # The initial plan carries a robot-held object to the future entry pose.
    # A replan starts at the current pose; an object carried outside the room
    # no longer belongs to that room's search catalogue.
    entry_room, entry_anchor = split_spot(chain[entry_index])
    resolution_scene = scene.model_copy(
        update={"robot": scene.robot.model_copy(update={"place": entry_room, "at": entry_anchor})}
    )
    # A person is sought by name wherever they are, and found only standing in
    # the room: the scope lists the whole cast, because a name it lacks binds
    # to the nearest thing instead.
    resolution = world.resolve(sentence, resolution_scene, room=room, everyone=True)
    elsewhere = {name for name, person in scene.people.items() if person.place != room}
    hit = None
    toward = None
    walked = chain[entry_index:]
    matched = [
        world.whereabouts(name, resolution_scene)
        for name in sorted(resolution.ids)
        if name not in elsewhere and (name not in scene.things or scene.things[name].inside is None)
    ]
    for located in matched:
        sight = first_sight_on(nav, spots, walked, located.key, located.at, located.width_m)
        if sight is not None and (hit is None or sight[0] + entry_index < hit):
            hit = sight[0] + entry_index
            toward = located.at[:2]
    if hit is None:
        # Matched and in sight, yet never within the identify distance: a can
        # beside a cover priced for a cup. It is there, so it is found, from the
        # spot that came nearest to any of the matches.
        seen = [
            (sight[0], sight[1], located.at[:2])
            for located in matched
            if (sight := nearest_sight_on(nav, spots, walked, located.key, located.at))
        ]
        if seen:
            _, index, toward = min(seen)
            hit = index + entry_index
    if hit is not None:
        chain = chain[: hit + 1]
        milestones = [(index, ids) for index, ids in milestones if index <= hit]
        outcome = "success"
    elif not matched:
        # Coverage the robot could not finish hides nothing when the room holds
        # no match: "the way is blocked" sent a robot after cleaning supplies
        # the kitchen never had (Emily/Mina week #82).
        outcome = "not_found"
    return SearchRoute(tuple(chain), outcome, resolution, entry_index, tuple(milestones), toward)


def object_state(scene: Scene, world: World, room: str) -> dict[str, tuple[str | None, ...]]:
    """Search re-observes after changes to objects belonging to its room."""
    result = {}
    for name, thing in scene.things.items():
        if object_room(name, scene, world.objects) != room:
            continue
        if thing.place is not None:
            result[name] = (thing.kind, thing.place, thing.at)
        elif thing.inside is not None:
            result[name] = (thing.kind, "inside", thing.inside, room)
        elif name in scene.robot.holding.values():
            result[name] = (thing.kind, "robot", scene.robot.place, scene.robot.at)
        else:
            holder, person = next(
                (n, p) for n, p in scene.people.items() if name in p.holding.values()
            )
            result[name] = (thing.kind, holder, person.place, person.at)
    return result
