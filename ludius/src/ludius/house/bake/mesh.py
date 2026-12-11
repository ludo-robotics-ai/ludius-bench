"""The blend as the measure reads it: floors, walls and furniture as trees
and boxes.

Shared by the measure (`house.py`), `fixtures.py`, `interaction.py` and
`tools/bake_floor_placements.py`. The floor-placement recipe
(`simulator/render/recipe.py`) hashes this file for that last one."""

from __future__ import annotations

import re
import sys
from collections import Counter

import bpy

# What every placed piece's object name carries, whichever generator placed
# it: Infinigen names a spawned asset `<Factory>(seed).spawn_asset(n)` and the
# editor keeps those names. The bake finds furniture by it.
FURNITURE_MARK = "spawn_asset"

DOOR_FACTORIES = (
    "PanelDoorFactory",
    "GlassPanelDoorFactory",
    "LouverDoorFactory",
    "WindowedDoorFactory",
)

# Infinigen names a room mesh `<kind>_<n>/<m>` and its parts `<that>.floor`,
# `.wall`, `.ceiling`. The floor is what a place is measured from.
FLOOR_SUFFIX = ".floor"
# Infinigen names a room mesh `<kind>_<n>/<m>`; the kind is what an episode
# writes when a house has one of it. `<n>` is the room's own index, kept so two
# rooms of the same kind can be told apart (bedroom-1, bedroom-2) — see
# read_places. `<m>` is the story and is unused here.
ROOM_NAME = re.compile(r"^(?P<kind>.+)_(?P<idx>\d+)/\d+$")

# Open leaves do not block the base walk graph; closed leaves gate it at runtime.

# What blocks a body. `.wall` yes; `.exterior` **no** — it is the outside of the
# house and carries the underside of the floor slab as a horizontal face at z=0,
# which is 0.24 m below the lowest body sample (`anchors.BODY_SAMPLE_Z`), so
# including it calls every cell in every room blocked. `.floor` is what the
# body stands on and `.ceiling` is over its head. Measured, not guessed: see
# the probes this came from.
OBSTACLE_SUFFIXES = (".wall",)


def _tree_and_box(obj):
    """The object's evaluated geometry in world space: a tree, and its extent.

    Both off the same mesh, in one pass. `obj.bound_box` would do for the extent
    — measured across all 69 obstacles in the shipped house, it matches the
    evaluated geometry to the millimetre — but it is the base mesh's box, and
    this furniture is geometry nodes. Taking the extent from the mesh the tree
    was built from costs nothing here and removes the question of whether a
    modifier ever puts geometry outside it, which would silently drop an
    obstacle at the broad-phase gate in `anchors.clearance`.
    """
    # Imported here rather than at the top: in the pip `bpy` wheel, `bmesh` only
    # loads once `bpy` has been, and an import block sorted alphabetically puts
    # it the wrong way round.
    import bmesh
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree

    dg = bpy.context.evaluated_depsgraph_get()
    bm = bmesh.new()
    bm.from_object(obj, dg)
    bm.transform(obj.matrix_world)
    tree = BVHTree.FromBMesh(bm)
    # The faces' vertices only, the geometry the tree holds: Infinigen's
    # spawned assets carry a few loose vertices out along their own axes, and
    # those stretched a 6 cm pepper grinder's box to 0.74 x 0.74 x 0.85 m.
    faced = [v.co.copy() for v in bm.verts if v.link_faces]
    bm.free()
    if not faced:
        sys.exit(f"ERROR: {obj.name} evaluates to no faces, so it cannot be measured against")
    lo = Vector((min(c.x for c in faced), min(c.y for c in faced), min(c.z for c in faced)))
    hi = Vector((max(c.x for c in faced), max(c.y for c in faced), max(c.z for c in faced)))
    return tree, (lo, hi)


def obstacles() -> list[tuple[object, object, tuple]]:
    """Everything a body has to keep away from, sorted so a bake is repeatable.

    The object comes along because a seat has to be measured in its own frame,
    and only the object knows what that frame is.
    """
    found = [
        o
        for o in bpy.data.objects
        if o.type == "MESH"
        and (FURNITURE_MARK in o.name or any(o.name.endswith(x) for x in OBSTACLE_SUFFIXES))
    ]
    found.sort(key=lambda o: o.name)
    return [(o, *_tree_and_box(o)) for o in found]


def floor_of(obj) -> tuple[list, float, float]:
    """The room's floor as triangles, the height of it, and its real area.

    Not a bounding box. Infinigen's rooms are not rectangles — the seed-0 living
    room fills 64.8 of its box's 102.2 square metres — so a box overstates the
    area by half and its centre can land in a notch that is not floor at all.
    """
    import bmesh

    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.transform(obj.matrix_world)
    bmesh.ops.triangulate(bm, faces=bm.faces)
    up = [f for f in bm.faces if f.normal.z > 0.9]
    if not up:
        bm.free()
        sys.exit(f"ERROR: {obj.name} has no upward-facing geometry, so it has no floor")
    area = sum(f.calc_area() for f in up)
    top_z = max(v.co.z for f in up for v in f.verts)
    tris = [tuple(v.co.xy for v in f.verts) for f in up]
    bm.free()
    return tris, top_z, area


def on_floor(tris, x: float, y: float) -> bool:
    for a, b, c in tris:
        d1 = (b.x - a.x) * (y - a.y) - (b.y - a.y) * (x - a.x)
        d2 = (c.x - b.x) * (y - b.y) - (c.y - b.y) * (x - b.x)
        d3 = (a.x - c.x) * (y - c.y) - (a.y - c.y) * (x - c.x)
        if (d1 >= 0 and d2 >= 0 and d3 >= 0) or (d1 <= 0 and d2 <= 0 and d3 <= 0):
            return True
    return False


def _local_box(obj):
    """The object's own-frame bounding box, as (lo, hi) Vectors.

    `bound_box` is the object's own corners, before its transform — exactly the
    frame a rotated piece's faces mean something in. Shared by the seat, the
    surface and the wall-probe sampling, which all reason in that frame for the
    same cause: Infinigen does not place furniture square to the room.
    """
    from mathutils import Vector

    corners = [Vector(c) for c in obj.bound_box]
    lo = Vector((min(c.x for c in corners), min(c.y for c in corners), min(c.z for c in corners)))
    hi = Vector((max(c.x for c in corners), max(c.y for c in corners), max(c.z for c in corners)))
    return lo, hi


def named_floor_objects(objects):
    """Name every floor with the same stable duplicate-room numbering."""
    floor_objs: list[tuple[str, str, object]] = []
    for obj in sorted(objects, key=lambda o: o.name):
        if not obj.name.endswith(FLOOR_SUFFIX) or obj.type != "MESH":
            continue
        matched = ROOM_NAME.match(obj.name[: -len(FLOOR_SUFFIX)])
        if matched is None:
            sys.exit(
                f"ERROR: {obj.name} is not named <kind>_<n>/<m>{FLOOR_SUFFIX}, so its room "
                "cannot be named"
            )
        floor_objs.append((matched.group("kind"), obj.name, obj))

    if not floor_objs:
        sys.exit(f"ERROR: no object ending in {FLOOR_SUFFIX}")

    # A kind the house has once keeps its bare name — `living-room` stays
    # `living-room`, and every scenario that writes it keeps working. A kind it
    # has more than once is numbered `<kind>-1`, `<kind>-2` so the rooms are told
    # apart, ordered by their mesh names so the numbering is stable across bakes
    # (an episode can write `bedroom-2` and mean the same room next time). The
    # mesh's own `<n>/<m>` index is NOT unique on its own — two rooms of a kind
    # can share `<n>` — so the whole mesh name is the tiebreak, not the index.
    # This is the disambiguation the two-bedroom variant needs; a doubled kind
    # used to be refused here.
    counts = Counter(kind for kind, _mesh, _obj in floor_objs)
    ranks: dict[str, dict[str, int]] = {}
    for kind, total in counts.items():
        if total > 1:
            meshes = sorted(mesh for k, mesh, _o in floor_objs if k == kind)
            ranks[kind] = {mesh: rank for rank, mesh in enumerate(meshes, start=1)}

    return [
        (f"{kind}-{ranks[kind][mesh]}" if kind in ranks else kind, obj)
        for kind, mesh, obj in floor_objs
    ]
