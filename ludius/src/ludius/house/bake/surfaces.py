"""Where a thing rests: spots on the tops of tables, counters and shelves."""

from __future__ import annotations

import math
from collections.abc import Callable

from ludius.house.bake.mesh import _local_box, on_floor
from ludius.house.body import SIGHT_AIM_RISE
from ludius.house.places import Anchor

# Which factories make something whose top a thing rests on. Closed, like the
# seats. **The rule is the topmost geometry**: a kitchen cabinet whose cupboard
# rises above its counter offers the cupboard top, not the counter — mechanical
# and wrong-looking there, and revisited when a thing actually needs to sit on
# a counter under a cupboard, not before.
SURFACE_FACTORIES = (
    "SimpleDeskFactory",
    "SideTableFactory",
    "TVStandFactory",
    "KitchenCabinetFactory",
    "SingleCabinetFactory",
    "CellShelfFactory",
    "LargeShelfFactory",
    "SimpleBookcaseFactory",
    "TableDiningFactory",
    "CoffeeTableFactory",
    "KitchenIslandFactory",
)

# A downward ray hit within this of the object's own top is the top, not a
# lower shelf of the same piece.
SURFACE_BAND_M = 0.05
# How finely a top is sampled, in the object's own frame, and how far a resting
# spot stays inside the top's edge — half a plate would overhang otherwise.
SURFACE_STEP_M = 0.10
SURFACE_EDGE_M = 0.10
# Two resting spots are two places for two things: the widest pickable object
# is the 0.46 m pan, so half of that each way.
SURFACE_GAP_M = 0.46
# A spot moved clear of a piece on its top (`clear_of_pieces`) keeps a plate's
# width from the room's other spots instead: the room it moves into is what
# the pieces left, and the place command tests a thing against the things
# already resting beside it.
MOVED_GAP_M = 2 * SURFACE_EDGE_M


def top_samples(surfaces) -> dict[str, list[tuple[float, float, float, float]]]:
    """Every sample on each surface piece's top, by piece: `(open_m, x, y, z)`.

    Sampled in the piece's **own frame** for the reason seats are — furniture is
    not placed square to the room. A downward ray per sample, and only hits
    within `SURFACE_BAND_M` of the piece's own top count: the topmost geometry
    is the surface, a lower shelf of the same bookcase is not. `open_m` is the
    distance to the top's own edge.
    """
    from mathutils import Vector

    found: dict[str, list[tuple[float, float, float, float]]] = {}
    for obj, tree, (_lo_w, hi_w) in surfaces:
        lo, hi = _local_box(obj)
        rows = found[obj.name] = []
        u = lo.x + SURFACE_EDGE_M
        while u <= hi.x - SURFACE_EDGE_M:
            v = lo.y + SURFACE_EDGE_M
            while v <= hi.y - SURFACE_EDGE_M:
                start = obj.matrix_world @ Vector((u, v, hi.z))
                hit = tree.ray_cast(Vector((start.x, start.y, start.z + 0.5)), Vector((0, 0, -1)))
                if hit is not None and hit[0] is not None and hit[0].z >= hi_w.z - SURFACE_BAND_M:
                    open_m = min(u - lo.x, hi.x - u, v - lo.y, hi.y - v)
                    rows.append((round(open_m, 4), hit[0].x, hit[0].y, hit[0].z))
                v += SURFACE_STEP_M
            u += SURFACE_STEP_M
    return found


def surface_spots(tris, surfaces, samples) -> list[tuple[float, tuple[float, float, float], str]]:
    """Somewhere for a thing to rest: candidate spots on the tops this room holds.

    Drawn from `top_samples`. Ordered like floor anchors — most open first — and
    **not yet named**: a candidate no stand spot can see is dropped in
    `read_places` before numbering, so the names that survive are dense and mean
    the same spot on every machine.
    """
    from mathutils import Vector

    candidates: list[tuple[float, float, float, float, str]] = []
    for obj, _tree, _box in surfaces:
        lo, hi = _local_box(obj)
        centre = obj.matrix_world @ Vector(((lo.x + hi.x) / 2, (lo.y + hi.y) / 2, hi.z))
        if on_floor(tris, centre.x, centre.y):
            candidates += [(*row, obj.name) for row in samples[obj.name]]

    candidates.sort(key=lambda c: (-c[0], c[1], c[2]))
    taken: list[tuple[float, tuple[float, float, float], str]] = []
    for open_m, x, y, z, source in candidates:
        if any((x - at[0]) ** 2 + (y - at[1]) ** 2 < SURFACE_GAP_M**2 for _o, at, _s in taken):
            continue
        taken.append((open_m, (round(x, 4), round(y, 4), round(z, 4)), source))
    return taken


def _gap_m(x: float, y: float, lo, hi) -> float:
    """Distance across the floor plan from a point to a box, 0 inside it."""
    return math.hypot(max(lo[0] - x, 0.0, x - hi[0]), max(lo[1] - y, 0.0, y - hi[1]))


def clear_of_pieces(
    room: str,
    kept: list[Anchor],
    samples: dict[str, list[tuple[float, float, float, float]]],
    pieces: list[tuple[str, tuple[float, float, float], tuple[float, float, float]]],
    seen: Callable[[tuple[float, float, float], str], bool],
) -> list[Anchor]:
    """Move each named resting spot that a piece on its top stands over to a
    clear sample of the same top.

    A top is sampled on its own mesh, which a sink set into a counter, a
    microwave or a vase standing on it is not part of. On the Margaret and
    Arthur kitchen counter two of the three spots sat on the sink, so the
    counter took one cup and a second came back `no_room` with half its top
    free (ex-08-04, 2026-11-12). A piece is on a top where its box reaches
    into the cup's height above it (`SIGHT_AIM_RISE`), and in the way of a spot
    it comes within `SURFACE_EDGE_M` of, the margin the top's own edge gets.

    Such a spot moves to the most open sample of its own top that every piece
    on it clears by that margin, that stays `MOVED_GAP_M` from the room's spots
    placed so far (those nothing stands over, then each spot moved or left
    before it, in name order) and that some stand spot sees; with none it
    stays where it is, and a spot moved earlier may then sit closer to it than
    `MOVED_GAP_M` (`place` still tests what rests beside it). Its name, top
    and `clear_m` do not change, so the names stay dense and ordered and a
    criterion naming `surface-2` still names a spot on the same top. Spots
    nothing stands over are not touched.
    """
    rise = SIGHT_AIM_RISE["surface"]

    def piece_gap(source: str, x: float, y: float, z: float) -> tuple[float, list[str]]:
        on_top = [
            (name, lo, hi)
            for name, lo, hi in pieces
            if name != source and lo[2] < z + rise and hi[2] > z
        ]
        gaps = [(_gap_m(x, y, lo, hi), name) for name, lo, hi in on_top]
        return min((g for g, _n in gaps), default=math.inf), sorted(
            n for g, n in gaps if g < SURFACE_EDGE_M
        )

    under = {a.name: piece_gap(a.source, *a.at)[1] for a in kept}
    final = [a for a in kept if not under[a.name]]
    moved: dict[str, Anchor] = {}
    for a in kept:
        if not under[a.name]:
            continue
        options = sorted(
            (
                (min(open_m, piece_gap(a.source, x, y, z)[0]), x, y, z)
                for open_m, x, y, z in samples[a.source]
            ),
            key=lambda o: (-o[0], o[1], o[2]),
        )
        spot = next(
            (
                at
                for clear, x, y, z in options
                if clear >= SURFACE_EDGE_M
                and all(math.hypot(x - b.at[0], y - b.at[1]) >= MOVED_GAP_M for b in final)
                for at in [(round(x, 4), round(y, 4), round(z, 4))]
                if seen(at, a.source)
            ),
            None,
        )
        if spot is None:
            print(
                f"  {room}: {a.name} stays under {', '.join(under[a.name])} — no clear "
                f"sample on {a.source}",
                flush=True,
            )
            final.append(a)
            continue
        moved[a.name] = a.model_copy(update={"at": spot})
        final.append(moved[a.name])
        print(
            f"  {room}: {a.name} moved {math.dist(a.at[:2], spot[:2]):.2f} m on {a.source}, "
            f"clear of {', '.join(under[a.name])}",
            flush=True,
        )
    return [moved.get(a.name, a) for a in kept]
