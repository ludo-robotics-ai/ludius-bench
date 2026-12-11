"""Where a body fits: floor spots to stand on, seats to sit on, and the
walk grid."""

from __future__ import annotations

import math

from ludius.house.bake.mesh import _local_box, on_floor
from ludius.house.body import BODY_R_M
from ludius.house.nav import NavGrid
from ludius.house.places import Anchor

# Two anchors are two places to stand, so they are at least a body apart. Fixed
# rather than derived from `BODY_R_M`: an anchor's name is what an episode pins
# a person or a thing to, and the spacing is what numbers them, so the spacing
# holds still when the body is re-measured — at 0.5 m the 0.22 m body added
# spots to the shipped fullhouse without renaming one; at 0.44 m every room
# renumbered and the shipped scenarios' pinned anchors moved.
ANCHOR_GAP_M = 0.5
# Fixed, not derived — so the invariant it came from is checked here instead: a
# body that grew past half the gap would put two standing bodies inside each
# other, and that fails on import rather than in a render.
if ANCHOR_GAP_M < 2 * BODY_R_M:
    raise RuntimeError(f"ANCHOR_GAP_M {ANCHOR_GAP_M} m does not fit two {BODY_R_M} m bodies")

# How finely a room is sampled when looking for a spot to stand, in metres.
GRID_M = 0.25

# Where up the body to measure. Ankles and crown included, because a coffee table
# blocks the shins and a wall cabinet blocks the head, and neither shows at hip
# height.
BODY_SAMPLE_Z = (0.10, 0.45, 0.90, 1.35, 1.70)
# How far out clearance is measured. It has to exceed the body's own radius or
# every unobstructed cell ties at the radius and "most open" degrades into "first
# in scan order" — which is what `anchors[0]` would then be, while claiming to be
# the roomiest spot in the room.
CLEARANCE_CAP_M = 1.0
# A surface this close to the floor is ground, not obstacle: you stand on it.
# What it exists for is doorway thresholds, which are faces of the wall object.
GROUND_SKIN_M = 0.05

# Which factories make something to sit on. A closed list, like every other
# vocabulary here: an unrecognised factory is furniture that blocks and offers
# nothing, which is the honest reading and not a fallback.
SEAT_FACTORIES = (
    "SofaFactory",
    "ChairFactory",
    "BedFactory",
    "StoolFactory",
    "ArmChairFactory",
    "BarChairFactory",
    "OfficeChairFactory",
)
# Above this fraction of a seat's own height is its back or its arms, not a
# cushion. From the probe: the shipped sofa's cushion is at 0.55 of 1.20 m.
SEAT_TOP_FRACTION = 0.6


def clearance(obstacles_, x: float, y: float, floor_z: float) -> float:
    """How far the nearest obstacle is from a body standing here, up to the cap.

    A distance, not an inside-or-outside decision. Infinigen's furniture is
    geometry nodes with open bottoms and stacked shells, and both of the usual
    tests are wrong on it somewhere — the sofa reads as solid *underneath* by ray
    parity and hollow *inside* by normal sign. A distance cannot be fooled by an
    open shell because it never asks which side it is on.
    """
    from mathutils import Vector

    worst = CLEARANCE_CAP_M
    for _obj, tree, (lo, hi) in obstacles_:
        if hi.x < x - CLEARANCE_CAP_M or lo.x > x + CLEARANCE_CAP_M:
            continue
        if hi.y < y - CLEARANCE_CAP_M or lo.y > y + CLEARANCE_CAP_M:
            continue
        # The same margin as x and y, and against the samples rather than the
        # body's full height. Without it an obstacle just outside the body's own
        # span is skipped although a sample point is well inside the cap — a low
        # shelf under the ankles, a fixture hanging 6 cm above the crown.
        if hi.z < floor_z + BODY_SAMPLE_Z[0] - CLEARANCE_CAP_M:
            continue
        if lo.z > floor_z + BODY_SAMPLE_Z[-1] + CLEARANCE_CAP_M:
            continue
        for dz in BODY_SAMPLE_Z:
            hit = tree.find_nearest(Vector((x, y, floor_z + dz)), worst)
            if hit is not None and hit[0] is not None:
                # Ground is not an obstacle. In a doorway the nearest surface to
                # the ankle sample is the threshold underfoot — part of the wall
                # object, at floor height — and counting it walled off every
                # doorway in the shipped house. Same family as `.exterior`'s
                # floor slab, which `mesh.OBSTACLE_SUFFIXES` excludes wholesale;
                # a threshold is only a face of an object that is otherwise a
                # real obstacle, so it is skipped by height instead.
                if hit[0].z <= floor_z + GROUND_SKIN_M:
                    continue
                worst = min(worst, hit[3])
                if worst == 0.0:
                    return 0.0
    return worst


def floor_anchors(tris, floor_z: float, obstacles_) -> list[Anchor]:
    """Somewhere to stand, one per open patch, most open first."""
    xs = [p.x for t in tris for p in t]
    ys = [p.y for t in tris for p in t]
    free = []
    # Bounds out of the loops: `max(ys)` in the inner condition rescans every
    # floor vertex once per cell, which is the room's vertex count times its
    # cell count for a number that cannot change.
    x_max, y_max = max(xs), max(ys)
    x = min(xs)
    while x <= x_max:
        y = min(ys)
        while y <= y_max:
            if on_floor(tris, x, y):
                clear = clearance(obstacles_, x, y, floor_z)
                if clear >= BODY_R_M:
                    free.append((clear, x, y))
            y += GRID_M
        x += GRID_M

    # Most open first, then by position so a tie is broken the same way twice.
    free.sort(key=lambda c: (-c[0], c[1], c[2]))
    taken: list[Anchor] = []
    for clear, x, y in free:
        if any((x - a.at[0]) ** 2 + (y - a.at[1]) ** 2 < ANCHOR_GAP_M**2 for a in taken):
            continue
        taken.append(
            Anchor(
                name=f"floor-{len(taken)}",
                kind="floor",
                at=(round(x, 4), round(y, 4), round(floor_z, 4)),
                clear_m=round(clear, 4),
            )
        )
    return taken


def seat_anchors(tris, floor_z: float, seats) -> list[Anchor]:
    """Somewhere to sit, one per seat whose cushion this room contains.

    Numbered in the order the furniture is scanned, which is by object name.
    **`seat-0` is not the best seat**: nothing ranks them, and `clear_m` is 0.0
    for all of them because a seat is the obstacle you are sitting on. Whatever
    reads these later has to choose on something other than the number.

    Sampled in the seat's **own frame**, not along world x and y. Infinigen does
    not place furniture square to the room — the shipped sofa happens to sit at
    exactly -90 degrees, so world-axis sampling worked on it by luck — and a
    sofa at 30 degrees would have had its cushion looked for beside itself.

    Each carries the direction its sitter faces and the object it is a seat
    on: a seat decides its sitter's orientation, and the renderer settles the
    body against the actual cushion, so both are bake-time knowledge.
    """
    from mathutils import Vector

    found: list[Anchor] = []
    for obj, tree, _box in seats:
        lo, hi = _local_box(obj)
        top = obj.matrix_world @ Vector(((lo.x + hi.x) / 2, (lo.y + hi.y) / 2, hi.z))
        floor = obj.matrix_world @ Vector(((lo.x + hi.x) / 2, (lo.y + hi.y) / 2, lo.z))
        if not on_floor(tris, top.x, top.y):
            continue
        height = top.z - floor.z
        if height <= 0:
            continue

        centers = [(-0.06, 0.0)]
        if obj.get("lutopia_seat_count", 1) == 2:
            centers = (
                [(-0.22, 0.0), (0.22, 0.0)]
                if hi.x - lo.x > hi.y - lo.y
                else [(0.0, -0.22), (0.0, 0.22)]
            )
        for cx, cy in centers:
            best = None
            xs = (cx - 0.04, cx, cx + 0.04) if len(centers) > 1 else (-0.12, -0.06, 0.0)
            ys = (cy - 0.04, cy, cy + 0.04) if len(centers) > 1 else (-0.08, 0.0, 0.08)
            for fx in xs:
                for fy in ys:
                    here = Vector(
                        (
                            (lo.x + hi.x) / 2 + fx * (hi.x - lo.x),
                            (lo.y + hi.y) / 2 + fy * (hi.y - lo.y),
                            hi.z,
                        )
                    )
                    start = obj.matrix_world @ here
                    hit = tree.ray_cast(
                        Vector((start.x, start.y, start.z + 0.5)), Vector((0, 0, -1))
                    )
                    if hit is None or hit[0] is None:
                        continue
                    # Anything this high is the back or an arm, not a cushion.
                    if hit[0].z >= floor.z + SEAT_TOP_FRACTION * height:
                        continue
                    if best is None or hit[0].z > best[2]:
                        best = (hit[0].x, hit[0].y, hit[0].z)
            if best is None:
                # Not a warning: this object offers no seat anchor, the same way an
                # unrecognised factory offers none. Said out loud because the list
                # of seat factories is a guess about names, and a silent nothing is
                # how a wrong guess stays wrong.
                print(
                    f"  {obj.name}: no surface below {SEAT_TOP_FRACTION:.0%} of its height",
                    flush=True,
                )
                continue
            if any(math.dist(best, a.at) < 0.6 for a in found if a.source == obj.name):
                continue
            forward = seat_facing(tree, Vector(best), top.z)
            if forward is None:
                print(
                    f"  {obj.name}: nothing at backrest height — a stool imposes no facing",
                    flush=True,
                )
                continue
            found.append(
                Anchor(
                    name=f"seat-{len(found)}",
                    kind="seat",
                    at=tuple(round(v, 4) for v in best),
                    clear_m=0.0,
                    facing=(round(forward.x, 4), round(forward.y, 4)),
                    source=obj.name,
                )
            )
    return found


def rasterise(floors, solid, proven: list[tuple[float, float]]) -> NavGrid:
    """The house as walkable cells.

    `floors` is every room's triangles and floor height; `solid` is what a
    body keeps clear of — doors are not in it; `proven` is every point where a
    body is already known to fit, the floor anchors. The walk bit is sampled
    at each cell's centre, and an anchor is rarely at one: without the proven
    points, an anchor beside a wall sits in a cell whose centre fails the
    clearance test, every edge out of it dies, and the graph shatters —
    eighteen pieces on the shipped house. A measured fit beats a sampled miss,
    so those cells are walkable by proof. Sight is not sampled here at all: it
    is measured with real mesh rays in `sightlines`, because a height field
    read by straight-down rays is blind to vertical faces — walls — and called
    a person identifiable through one.
    """
    xs = [p.x for tris, _z in floors for t in tris for p in t]
    ys = [p.y for tris, _z in floors for t in tris for p in t]
    x0 = math.floor(min(xs) / GRID_M) * GRID_M - GRID_M
    y0 = math.floor(min(ys) / GRID_M) * GRID_M - GRID_M
    nx = math.ceil((max(xs) - x0) / GRID_M) + 1
    ny = math.ceil((max(ys) - y0) / GRID_M) + 1

    walk = [["0"] * nx for _ in range(ny)]
    for iy in range(ny):
        cy = y0 + (iy + 0.5) * GRID_M
        for ix in range(nx):
            cx = x0 + (ix + 0.5) * GRID_M
            for tris, floor_z in floors:
                if on_floor(tris, cx, cy) and clearance(solid, cx, cy, floor_z) >= BODY_R_M:
                    walk[iy][ix] = "1"
                    break
    for px, py in proven:
        ix = math.floor((px - x0) / GRID_M)
        iy = math.floor((py - y0) / GRID_M)
        walk[iy][ix] = "1"

    return NavGrid(
        x0=round(x0, 4),
        y0=round(y0, 4),
        step=GRID_M,
        nx=nx,
        ny=ny,
        walk=tuple("".join(row) for row in walk),
    )


def seat_facing(tree, cushion, seat_top_z: float):
    """Away from the backrest: opposite the nearest thing at backrest height.

    Rays from just above the cushion, horizontally, against the seat's own
    geometry. The nearest hit is the back (for a one-cushion seat the back is
    nearer than the arms); a seat with nothing at that height in any direction
    is a stool, and a stool imposes no orientation, so it offers no anchor for
    now rather than a guessed one.

    The first cut took the *most open* direction instead, and with several
    directions fully open the tie broke on scan order — the probe measured the
    shipped sofa facing east when its backrest is to the north.
    """
    from mathutils import Vector

    origin = Vector((cushion.x, cushion.y, (cushion.z + seat_top_z) / 2 + 0.15))
    back, nearest = None, math.inf
    for step in range(16):
        angle = step * math.tau / 16
        d = Vector((math.cos(angle), math.sin(angle), 0.0))
        hit = tree.ray_cast(origin, d)
        if hit is not None and hit[0] is not None and hit[3] < nearest:
            back, nearest = d, hit[3]
    return None if back is None else -back
