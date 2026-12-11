"""Walking over what the bake wrote: the path, the patrol, first sight.

Pure functions over `nav.json`'s spots and edges, wired to nothing. The
commands that walk read these; nothing here knows a scene, a command or a
clock.

Positions come in as the same `{spot: (x, y, z)}` mapping the nav functions
take, so the caller decides which anchors are in play and this module never
loads a file.
"""

from __future__ import annotations

import heapq
import math
from collections.abc import Iterator

from ludius.house import Edge, Nav

# When a thing counts as identifiable: its widest extent spans about
# twenty-seven pixels of a 1920-wide panorama, which is 5.0 degrees. The plan
# for the commands chose sixteen pixels and recorded it as the one guess a
# measurement would replace; the measurement was the
# first live searches on the debug page — a 'plant' declared found through a
# doorway at twelve metres was seventeen pixels, and not visibly a plant.
# `SEARCH_SIGHT_M` in nav.py is this formula at a 0.10 m cup's width, rounded
# down — not at the narrowest pickable width, which a can-sized thing can be
# walked past without the cover guaranteeing sight of it.
IDENTIFY_DEG = 5.0


def identify_within(width_m: float) -> float:
    """How close the robot must be to tell a thing of this width apart."""
    return width_m / math.tan(math.radians(IDENTIFY_DEG))


def _neighbours(edges: tuple[Edge, ...]) -> dict[str, list[tuple[str, float]]]:
    near: dict[str, list[tuple[str, float]]] = {}
    for e in edges:
        near.setdefault(e.a, []).append((e.b, e.d_m))
        near.setdefault(e.b, []).append((e.a, e.d_m))
    return near


def paths(
    edges: tuple[Edge, ...],
    start: str,
    toward: tuple[dict[str, tuple[float, float, float]], str] | None = None,
) -> tuple[dict[str, float], dict[str, list[str]]]:
    """Walked distance and chain of spots from `start` to every spot it
    reaches over the bake's edges; `graph_paths` over them."""
    return graph_paths(_neighbours(edges), start, toward)


def graph_paths(
    near: dict[str, list[tuple[str, float]]],
    start: str,
    toward: tuple[dict[str, tuple[float, float, float]], str] | None = None,
) -> tuple[dict[str, float], dict[str, list[str]]]:
    """Distance and chain from `start` to every node it reaches in an
    undirected graph given as `{node: [(neighbour, length)]}`, by Dijkstra;
    the one graph search in the tree.

    With `toward=(spots, goal)` it is A*: straight-line distance is the
    heuristic, every edge is at least that long, so the first arrival at the
    goal is the shortest, and the search stops there — the answer then holds
    the goal and whatever was expanded on the way, not the whole graph. Ties
    in distance break on the spot's name, so one start gives one answer on
    every machine, with or without the heuristic. Distances are stored
    unrounded: rounding them here once made a popped distance read as stale,
    the spot was never expanded, and half the house came back unreachable.
    """
    if toward is None:
        goal = None

        def crow(_name: str) -> float:
            return 0.0

    else:
        spots, goal = toward

        def crow(name: str) -> float:
            return math.dist(spots[name][:2], spots[goal][:2])

    frontier: list[tuple[float, float, str]] = [(crow(start), 0.0, start)]
    walked: dict[str, float] = {start: 0.0}
    chains: dict[str, list[str]] = {start: [start]}
    while frontier:
        _, so_far, here = heapq.heappop(frontier)
        if here == goal:
            break
        if so_far > walked[here]:
            continue
        for other, step in near.get(here, ()):
            through = so_far + step
            if through < walked.get(other, math.inf):
                walked[other] = through
                chains[other] = [*chains[here], other]
                heapq.heappush(frontier, (through + crow(other), through, other))
    return walked, chains


def shortest_path(
    spots: dict[str, tuple[float, float, float]],
    edges: tuple[Edge, ...],
    start: str,
    goal: str,
) -> tuple[list[str], float]:
    """The chain of spots from start to goal, and how long it is, to the
    bake's four decimals.

    Unreachable is a crash naming the goal: the bake's connectivity check
    makes it impossible on a baked house, so hitting it means the caller's
    spots are not that house's.
    """
    for name in (start, goal):
        if name not in spots:
            raise KeyError(f"{name!r} is not a spot; have {len(spots)} of them")
    walked, chains = paths(edges, start, toward=(spots, goal))
    if goal not in chains:
        raise ValueError(
            f"no walk from {start!r} reaches {goal!r} — the bake's connectivity check "
            "makes this impossible on a baked house, so these spots are not one house's"
        )
    return chains[goal], round(walked[goal], 4)


def patrol(edges: tuple[Edge, ...], start: str, pending: set[str]) -> Iterator[list[str]]:
    """Legs of a nearest-unvisited-first walk over `pending`: one chain of
    spots at a time, each leg starting where the last one ended.

    The set is the caller's and is read afresh before every leg. The goal a
    leg reaches leaves it here; whatever else the leg took care of — spots it
    passed through, spots that no longer see anything worth seeing — the
    caller takes out between legs, and the walk ends when the set is empty.
    The set is baked or planned; the order cannot be, because it depends on
    where the robot happens to be standing. Nearest is by walked distance to
    the bake's four decimals, ties on the spot's name, so one start gives one
    walk on every machine. One single-source pass per leg, not one search per
    candidate: a cover is seventy-odd spots on the shipped house, and the
    quadratic version paid a full search times that, every leg.
    """
    here = start
    while pending:
        walked, chains = paths(edges, here)
        unreachable = sorted(pending - walked.keys())
        if unreachable:
            raise ValueError(
                f"no walk from {here!r} reaches {unreachable} — the bake's connectivity "
                "check makes this impossible on a baked house"
            )
        goal = min(pending, key=lambda name: (round(walked[name], 4), name))
        pending.remove(goal)
        yield chains[goal]
        here = goal


def first_sight_on(
    nav: Nav,
    spots: dict[str, tuple[float, float, float]],
    chain: list[str],
    target_key: str,
    target_at: tuple[float, float, float],
    width_m: float,
) -> tuple[int, str] | None:
    """The first spot along the chain that sees the target, or None.

    Sight is the baked table (`nav.sees`, real mesh rays); distance is the
    identify rule, applied here because the table has no radius — a clear
    line to the far wall is not a promise to tell a cup apart there. Checked
    at the spots and not between them: hops are half a metre, the identify
    distance is at least a metre, and the whole design accepts half-a-hop
    granularity — a robot's position is a named spot.
    """
    within = identify_within(width_m)
    for index, name in enumerate(chain):
        x, y, _z = spots[name]
        if math.hypot(target_at[0] - x, target_at[1] - y) > within:
            continue
        if nav.sees(name, target_key):
            return index, name
    return None


def nearest_sight_on(
    nav: Nav,
    spots: dict[str, tuple[float, float, float]],
    chain: list[str],
    target_key: str,
    target_at: tuple[float, float, float],
) -> tuple[float, int, str] | None:
    """How near, and the chain spot that sees the target from there; None if none sees it.

    What a search falls back on for a thing no chain spot came within the
    identify distance of. The cover is priced at a cup (`SEARCH_SIGHT_M`), so a
    drink can in plain sight is walked past by `first_sight_on`; a thing that is
    there and seen is found, from where the walk was nearest to it. The earlier
    spot wins a tie, so the walk is never longer than it has to be.
    """
    seen = [
        (math.hypot(target_at[0] - spots[name][0], target_at[1] - spots[name][1]), index, name)
        for index, name in enumerate(chain)
        if nav.sees(name, target_key)
    ]
    return min(seen) if seen else None
