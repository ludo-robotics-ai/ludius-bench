"""Lying a sleeper on a bed drawn turned down."""

from __future__ import annotations

import math
from dataclasses import dataclass

import bpy
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

from ludius.simulator.render import RenderError
from ludius.simulator.render.person.body import (
    evaluated_verts,
    face_towards,
    pose_standing,
    stand_at,
    top_of,
)

# The crown stops this far inside the head end of the bed's frame, clear of a
# headboard.
HEAD_GAP_M = 0.15
# Head-up tilts tried for a sleeper whose head a pillow lifts off the mattress;
# the one that leaves the body floating least over the bed is kept.
LIE_TILTS_DEG = tuple(i * 2.5 for i in range(9))
# The underside is read in slices this long down the body, every eighth vert.
LIE_SLICE_M = 0.1
LIE_SAMPLE_EVERY = 8


# Infinigen dresses a bed with children. One somebody sleeps in is drawn turned
# down: the covers, bunched a hand or more deep over the head half with the
# pillows on top of them, are put away and the pillows laid on the mattress, so
# the sleeper lies on the mattress with the head on a pillow. On top of the
# covers the body floated a third of a metre over the mattress, and at the
# mattress under them it was buried with its feet through the blanket.
COVERS = ("BlanketFactory", "ComforterFactory", "TowelFactory")
PILLOWS = "PillowFactory"


@dataclass(frozen=True)
class Bedding:
    """A bed as a sleeper lies on it, in world space: its frame, mattress and
    turned-down pillows as one BVH tree, the horizontal unit direction from the
    foot end to the head end, a point on the line down its middle, how far from
    that point along that direction the crown goes, a height over all of it to
    drop rays from, the covers a sleeper's bed hides, and each pillow with its
    matrix as made and as turned down."""

    tree: object
    head: Vector
    centre: Vector
    crown: float
    above: float
    covers: tuple
    pillows: tuple

    def turn_down(self, down: bool) -> None:
        """Draw the bed turned down for a sleeper, or as the house made it."""
        for cover in self.covers:
            cover.hide_render = down
        for pillow, made, turned in self.pillows:
            pillow.matrix_world = turned if down else made
        bpy.context.view_layer.update()


def _surface_tree(placed) -> BVHTree:
    """One tree over each object's evaluated mesh at the matrix given for it."""
    dg = bpy.context.evaluated_depsgraph_get()
    verts: list[Vector] = []
    polys: list[tuple[int, ...]] = []
    for obj, matrix in placed:
        ev = obj.evaluated_get(dg)
        me = ev.to_mesh()
        base = len(verts)
        verts.extend(matrix @ v.co for v in me.vertices)
        polys.extend(tuple(base + i for i in p.vertices) for p in me.polygons)
        ev.to_mesh_clear()
    return BVHTree.FromPolygons(verts, polys)


def bedding_of(bed) -> Bedding:
    """Measure `bed`, the frame object, turned down for a sleeper.

    Each pillow drops straight down onto the frame and mattress under its
    middle. The long one of the frame's own two horizontal axes runs foot to
    head, and the head end is the end whose last 15% stands higher under a ray
    dropped every 2 cm down the middle: the pillows. The frame's overall top is
    its headboard's, which is what a body laid at it floated at."""
    kids = [c for c in bed.children_recursive if c.type == "MESH"]
    covers = tuple(c for c in kids if c.name.startswith(COVERS))
    firm = [bed, *(c for c in kids if c not in covers and not c.name.startswith(PILLOWS))]
    firm_tree = _surface_tree([(o, o.matrix_world) for o in firm])
    above = max(v.z for o in (bed, *kids) for v in evaluated_verts(o)) + 0.5
    pillows = []
    for pillow in (c for c in kids if c.name.startswith(PILLOWS)):
        pts = evaluated_verts(pillow)
        mid = sum(pts, Vector()) / len(pts)
        z = top_of(firm_tree, mid.x, mid.y, above)
        if z is None:
            raise RenderError(f"{pillow.name} is over no part of {bed.name} to lay it on")
        lowered = Matrix.Translation((0.0, 0.0, z - min(p.z for p in pts))) @ pillow.matrix_world
        pillows.append((pillow, pillow.matrix_world.copy(), lowered))
    tree = _surface_tree(
        [(o, o.matrix_world) for o in firm] + [(pl, turned) for pl, _, turned in pillows]
    )
    frame = evaluated_verts(bed)
    spans = []
    for col in (0, 1):
        axis = Vector((*bed.matrix_world.col[col].xy, 0.0)).normalized()
        along = [v.dot(axis) for v in frame]
        spans.append((max(along) - min(along), axis, min(along), max(along)))
    _, u, u0, u1 = max(spans, key=lambda s: s[0])
    _, w, w0, w1 = min(spans, key=lambda s: s[0])
    middle = (w0 + w1) / 2
    profile = []
    for i in range(1, int((u1 - u0) / 0.02)):
        t = u0 + i * 0.02
        p = u * t + w * middle
        z = top_of(tree, p.x, p.y, above)
        if z is not None:
            profile.append(z)
    if len(profile) < 8:
        raise RenderError(f"{bed.name} has nothing under its middle line to lie on")
    end = max(1, len(profile) * 15 // 100)
    toward = 1.0 if sum(profile[-end:]) >= sum(profile[:end]) else -1.0
    return Bedding(
        tree=tree,
        head=u * toward,
        centre=u * ((u0 + u1) / 2) + w * middle,
        crown=(u1 - u0) / 2 - HEAD_GAP_M,
        above=above,
        covers=covers,
        pillows=tuple(pillows),
    )


def lie_on(rig, mesh, bed: Bedding) -> None:
    """Lie the body on its back on `bed`, crown toward the headboard.

    Stood up facing the foot end with its arms at its sides, then tipped back
    ninety degrees about the horizontal axis across the bed, pivoting at the
    feet: the head swings over toward the head end and the belly turns up. Slid
    along the bed until the crown is `HEAD_GAP_M` inside the frame's head end
    and centred across it. A pillow lifts the head off the mattress, so the
    head is raised by each of `LIE_TILTS_DEG` in turn, the body dropped until
    nothing of it is inside the bed, and the tilt whose underside floats least
    above it, slice by slice down the body, is kept. The bed is drawn turned
    down (`Bedding.turn_down`) by whoever stages the view. No settle/verify like
    `sit_at`: a sleeper under the frame reads by silhouette, not by contact.
    """
    up = Vector((0.0, 0.0, 1.0))
    side = bed.head.cross(up)
    stand_at(rig, mesh, bed.centre)
    pose_standing(rig, out=0.0)  # arms straight down, so they lie along the body
    face_towards(rig, -bed.head)
    pivot = rig.location.copy()
    supine = (
        Matrix.Translation(pivot)
        @ Matrix.Rotation(math.radians(90.0), 4, up.cross(bed.head).normalized())
        @ Matrix.Translation(-pivot)
        @ rig.matrix_world
    )
    best = None
    for tilt in LIE_TILTS_DEG:
        rig.matrix_world = (
            Matrix.Translation(pivot)
            @ Matrix.Rotation(math.radians(tilt), 4, side)
            @ Matrix.Translation(-pivot)
            @ supine
        )
        bpy.context.view_layer.update()
        verts = evaluated_verts(mesh)[::LIE_SAMPLE_EVERY]
        across = [v.dot(side) for v in verts]
        slide = bed.head * (
            bed.centre.dot(bed.head) + bed.crown - max(v.dot(bed.head) for v in verts)
        ) + side * (bed.centre.dot(side) - (min(across) + max(across)) / 2)
        slide.z = 0.0
        under = []
        for v in verts:
            p = v + slide
            z = top_of(bed.tree, p.x, p.y, bed.above)
            if z is not None:
                under.append((p, z))
        if not under:
            raise RenderError(f"{rig.name} lies over no part of the bed")
        drop = max(z - p.z for p, z in under)
        gaps: dict[int, float] = {}
        for p, z in under:
            key = math.floor(p.dot(bed.head) / LIE_SLICE_M)
            gaps[key] = min(gaps.get(key, math.inf), p.z + drop - z)
        float_m = sum(gaps.values()) / len(gaps)
        if best is None or float_m < best[0]:
            best = (float_m, rig.matrix_world.copy(), slide + up * drop)
    _, matrix, shift = best
    rig.matrix_world = Matrix.Translation(shift) @ matrix
    bpy.context.view_layer.update()
