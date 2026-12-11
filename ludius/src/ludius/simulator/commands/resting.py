"""Where a thing comes to rest on a surface: what stands on what, the
footprints of things already resting, and the yaw a placed thing can take
without overlapping them. `Place` and `PutInside` read it."""

from __future__ import annotations

import math

from ludius.house import Anchor, Objects, Places
from ludius.scene import Scene
from ludius.scene.model import spot_yaw
from ludius.things.kinds import ThingKind

# How far a piece's bottom may sit from a top to stand on it.
RESTS_ON_M = 0.03


def standing_on(objects: Objects, ids, spots_of: dict) -> list[str]:
    """The furniture with surface spots that a named piece stands on, so that
    "on top of the cabinet" can name the cabinet's top when the words matched
    something standing on it."""
    cards = {card.id: card for card in objects.cards}
    under = set()
    for name in ids:
        piece = cards.get(name)
        if piece is None:
            continue
        cx = (piece.box_lo[0] + piece.box_hi[0]) / 2
        cy = (piece.box_lo[1] + piece.box_hi[1]) / 2
        for base_id in spots_of:
            base = cards.get(base_id)
            if (
                base is not None
                and base.room == piece.room
                and base.box_lo[0] <= cx <= base.box_hi[0]
                and base.box_lo[1] <= cy <= base.box_hi[1]
                and abs(base.box_hi[2] - piece.box_lo[2]) <= RESTS_ON_M
            ):
                under.add(base_id)
    return sorted(under)


# A footprint on the floor plan, `(cx, cy, hx, hy, yaw)`, and a resting thing
# as that and the height it takes, `(bottom, top)`.
Rect = tuple[float, float, float, float, float]
Resting = tuple[Rect, tuple[float, float]]

# The turns, from the spot's own yaw, a place may rest a thing at. A footprint
# is a rectangle, so half a turn covers every orientation.
REST_TURNS = tuple(k * math.pi / 12 for k in range(12))


def overlap(a: Rect, b: Rect) -> bool:
    """Two rectangles on the floor plan, `(cx, cy, hx, hy, yaw)` each, overlap:
    no side of either one separates them."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    for yaw in (a[4], b[4]):
        ux, uy = math.cos(yaw), math.sin(yaw)
        for px, py in ((ux, uy), (-uy, ux)):
            reach = sum(
                abs(math.cos(r[4]) * px + math.sin(r[4]) * py) * r[2]
                + abs(math.cos(r[4]) * py - math.sin(r[4]) * px) * r[3]
                for r in (a, b)
            )
            if abs(dx * px + dy * py) >= reach:
                return False
    return True


def resting_rects(scene: Scene, places: Places, kinds: dict[str, ThingKind]) -> list[Resting]:
    """Every thing resting on a spot as `resting_yaw` tests it: its footprint
    turned the way it rests, and the height it takes above that spot."""
    found = []
    for t in scene.things.values():
        if t.place is None:
            continue
        x, y, z = places.room(t.place).anchor(t.at).at
        kind = kinds[t.kind]
        yaw = t.yaw if t.yaw is not None else spot_yaw(t.place, t.at)
        found.append(
            ((x, y, kind.footprint_m[0] / 2, kind.footprint_m[1] / 2, yaw), (z, z + kind.height_m))
        )
    return found


def resting_yaw(
    room: str, anchor: Anchor, kind: ThingKind, objects: Objects, beside: list[Resting]
) -> float | None:
    """The first yaw, from the spot's own, at which the held kind's footprint
    clears every baked fixed piece but its support and every thing resting
    `beside` it (`resting_rects`), or None when none does.

    The footprint is the mesh's x by y turned to that yaw, tested against each
    piece's box and each resting thing's turned footprint on the separating
    axes of both rectangles. The things count because spots the bake moved
    clear of a piece on their top sit closer than the widest thing.
    """
    x, y, z = anchor.at
    hx, hy = kind.footprint_m[0] / 2, kind.footprint_m[1] / 2
    pieces = [
        (
            (
                (lo[0] + hi[0]) / 2,
                (lo[1] + hi[1]) / 2,
                (hi[0] - lo[0]) / 2,
                (hi[1] - lo[1]) / 2,
                0.0,
            ),
            (lo[2], hi[2]),
        )
        for card in objects.cards
        if card.id != anchor.source
        for lo, hi in [(card.box_lo, card.box_hi)]
    ]
    rects = [r for r, (bottom, top) in [*pieces, *beside] if bottom < z + kind.height_m and top > z]
    for turn in REST_TURNS:
        yaw = (spot_yaw(room, anchor.name) + turn) % math.tau
        if not any(overlap((x, y, hx, hy, yaw), r) for r in rects):
            return yaw
    return None
