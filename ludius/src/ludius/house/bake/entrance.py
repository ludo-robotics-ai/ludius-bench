"""Name the existing, measured floor area immediately inside the entry mesh."""

from __future__ import annotations

import math

from ludius.house.places import Places, Room
from ludius.spots import ENTRANCE, spot_name

ENTRANCE_RADIUS_M = 2.25


def partition_entrance(places: Places, at: tuple[float, float, float]):
    """Partition floor anchors without moving any geometry. Return renamed spots.

    The entrance is an open zone within the room containing the front door.
    Its footprint is the convex hull of measured floor spots within 2.25 m.
    Sight rays and navigation remain valid at the identical coordinates.
    """
    if ENTRANCE in places.names():
        raise ValueError("entrance already exists; remeasure from the original floor geometry")
    host = min(
        places.rooms, key=lambda r: min(math.dist(a.at[:2], at[:2]) for a in r.of_kind("floor"))
    )
    selected = [
        a for a in host.of_kind("floor") if math.dist(a.at[:2], at[:2]) <= ENTRANCE_RADIUS_M
    ]
    if len(selected) < 3:
        raise ValueError("front entrance has fewer than three measured standing positions")
    points = sorted(set(a.at[:2] for a in selected))

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for chain, seq in ((lower, points), (upper, reversed(points))):
        for p in seq:
            while len(chain) > 1 and cross(chain[-2], chain[-1], p) <= 0:
                chain.pop()
            chain.append(p)
    hull = lower[:-1] + upper[:-1]
    area = (
        abs(sum(p[0] * q[1] - p[1] * q[0] for p, q in zip(hull, hull[1:] + hull[:1], strict=True)))
        / 2
    )
    if not 0 < area < host.floor_area_m2:
        raise ValueError("entrance footprint cannot be separated from its host room")
    chosen = {a.name for a in selected}
    kept = [a for a in host.of_kind("floor") if a.name not in chosen]
    if not kept:
        raise ValueError("entrance would consume all standing positions in its host room")
    renames = {}

    def numbered(anchors, room):
        result = []
        for i, a in enumerate(anchors):
            name = f"floor-{i}"
            renames[spot_name(host.name, a.name)] = spot_name(room, name)
            result.append(a.model_copy(update={"name": name}))
        return result

    retained = numbered(kept, host.name) + [a for a in host.anchors if a.kind != "floor"]
    entrance = Room(name=ENTRANCE, floor_area_m2=area, anchors=tuple(numbered(selected, ENTRANCE)))
    rooms = [
        r
        if r.name != host.name
        else Room(name=r.name, floor_area_m2=r.floor_area_m2 - area, anchors=tuple(retained))
        for r in places.rooms
    ]
    return Places(
        house_key=places.house_key, rooms=tuple(sorted([*rooms, entrance], key=lambda r: r.name))
    ), renames


def rename_navigation(value, renames):
    """Rename row/column labels and edge endpoints; packed sight bits stay intact."""
    if isinstance(value, str):
        return renames.get(value, value)
    if isinstance(value, list):
        return [rename_navigation(v, renames) for v in value]
    if isinstance(value, dict):
        return {renames.get(k, k): rename_navigation(v, renames) for k, v in value.items()}
    return value
