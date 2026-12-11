"""Symmetric room hearing through measured openings, independent of sight."""

from dataclasses import dataclass
from itertools import combinations
from math import dist

from ludius.house import split_spot, spot_name
from ludius.scene import Scene
from ludius.simulator.route import graph_paths
from ludius.simulator.world import World

BETWEEN_ROOMS_HEARING_M = 3.0


@dataclass(frozen=True)
class HearingResult:
    audible: bool
    reason: str | None = None


def observes_robot_command(world: World, scene: Scene, command: str, observer: str) -> bool:
    """Speech is heard; every other command is seen, at any distance the line of
    sight spans. A distance cap is wrong: at 3 m, a person 4.0 m across an
    open living room would not see the robot take the globe she was using."""
    if command == "say":
        return hearing_between(world, scene, "robot", observer).audible
    robot, person = scene.robot, scene.people[observer]
    # RobotInScene.place is required; only people can leave the house.
    if person.place is None:
        return False
    a = world.places.room(robot.place).anchor(robot.at)
    b = world.places.room(person.place).anchor(person.at)
    source, target = spot_name(robot.place, a.name), spot_name(person.place, b.name)
    if person.floor_placement:
        target = person.floor_placement
    elif source not in world.nav.sights or target not in world.nav.sight_targets:
        return False
    return world.sees(scene, source, target)


def hearing_between(world: World, scene: Scene, speaker: str, listener: str) -> HearingResult:
    if speaker == listener:
        raise ValueError("hearing needs two different actors")
    first, second = (
        scene.robot if actor == "robot" else scene.people[actor] for actor in (speaker, listener)
    )
    closed = world.doors.closed(scene.closed_doors)
    if first.place is None or second.place is None:
        return HearingResult(False, "out_of_range")
    a = world.places.room(first.place).anchor(first.at)
    b = world.places.room(second.place).anchor(second.at)
    if first.place == second.place:
        return HearingResult(True)
    # Keep cross-room queries tied to current doors and endpoint anchors.
    # Measured: 1,000 calls over 1,716 baked nav edges, 1.35 ms p99. Same-room queries never build this graph.
    # Deliberately uncached: current measured cost does not justify cache state
    # for hypothetical larger casts. Endpoints also vary by speaker/listener.
    spots = world.spots()
    edges = []
    for edge in world.nav.edges:
        if split_spot(edge.a)[0] == split_spot(edge.b)[0]:
            continue
        start, end = spots[edge.a], spots[edge.b]
        raised_start = (*start[:2], start[2] + world.nav.eye_m)
        raised_end = (*end[:2], end[2] + world.nav.eye_m)
        if any(d.blocks(raised_start, raised_end) for d in closed):
            continue
        edges.append(edge)
    points = {key: spots[key] for e in edges for key in (e.a, e.b)}
    source, target = spot_name(first.place, a.name), spot_name(second.place, b.name)
    points.update({source: a.at, target: b.at})
    # Within a room sound ignores furniture. Only room crossings use baked edges.
    graph = {key: [] for key in points}
    for edge in edges:
        graph[edge.a].append((edge.b, edge.d_m))
        graph[edge.b].append((edge.a, edge.d_m))
    for left, right in combinations(points, 2):
        if split_spot(left)[0] == split_spot(right)[0]:
            length = dist(points[left][:2], points[right][:2])
            graph[left].append((right, length))
            graph[right].append((left, length))
    distances, _ = graph_paths(graph, source)
    if target not in distances:
        return HearingResult(False, "occluded")
    if distances[target] > BETWEEN_ROOMS_HEARING_M:
        return HearingResult(False, "out_of_range")
    return HearingResult(True)
