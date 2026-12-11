"""Bake conservative full-body placement evidence from an existing house."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from ludius.house.bake import editor
from ludius.house.bake.mesh import DOOR_FACTORIES, floor_of, named_floor_objects
from ludius.house.body import ROBOT_EYE_M, SIGHT_AIM_RISE
from ludius.house.doors import door_open_swing, door_shut_swing
from ludius.house.floor_placements import (
    FloorPlacement,
    FloorPlacements,
    digest_file,
    person_head_endpoint,
)
from ludius.house.places import Places
from ludius.people.avatars import avatar_fbx
from ludius.simulator.render import floor_pose, recipe
from ludius.simulator.render.person.body import import_avatar

# 1 cm support/obstacle margin; 1 mm numerical floor-contact tolerance.
MARGIN_M = 0.01
CONTACT_M = 0.001
SUPPORT_AREA_EPS_M2 = 1e-12


def _clip(polygon, axis, bound, greater):
    result = []
    for a, b in zip(polygon, polygon[1:] + polygon[:1], strict=True):
        ina = a[axis] >= bound if greater else a[axis] <= bound
        inb = b[axis] >= bound if greater else b[axis] <= bound
        if ina:
            result.append(a)
        if ina != inb:
            t = (bound - a[axis]) / (b[axis] - a[axis])
            result.append(tuple(x + t * (y - x) for x, y in zip(a, b, strict=True)))
    return result


def triangle_hits_box(triangle, lo, hi):
    polygon = list(triangle)
    for axis in range(3):
        polygon = _clip(polygon, axis, lo[axis], True)
        polygon = _clip(polygon, axis, hi[axis], False)
    return bool(polygon)


def _signed_area(polygon):
    return (
        sum(
            a[0] * b[1] - b[0] * a[1]
            for a, b in zip(polygon, polygon[1:] + polygon[:1], strict=True)
        )
        / 2
    )


def _clip_edge(polygon, start, end, side):
    def distance(point):
        return side * (
            (end[0] - start[0]) * (point[1] - start[1])
            - (end[1] - start[1]) * (point[0] - start[0])
        )

    result = []
    for a, b in zip(polygon, polygon[1:] + polygon[:1], strict=True):
        da, db = distance(a), distance(b)
        if da >= 0:
            result.append(a)
        if (da >= 0) != (db >= 0):
            t = da / (da - db)
            result.append(tuple(x + t * (y - x) for x, y in zip(a, b, strict=True)))
    return result


def footprint_supported(triangles, lo, hi):
    """Subtract the triangle union from the expanded full-body footprint."""
    lo = (lo[0] - MARGIN_M, lo[1] - MARGIN_M)
    hi = (hi[0] + MARGIN_M, hi[1] + MARGIN_M)
    uncovered = [[lo, (hi[0], lo[1]), hi, (lo[0], hi[1])]]
    for triangle in triangles:
        triangle = [tuple(p) for p in triangle]
        area = _signed_area(triangle)
        if area == 0:
            continue
        side = 1 if area > 0 else -1
        remaining = []
        for polygon in uncovered:
            # Each outside piece is removed from further clipping, so pieces
            # remain disjoint and duplicate floor triangles cannot add support.
            for start, end in zip(triangle, triangle[1:] + triangle[:1], strict=True):
                outside = _clip_edge(polygon, start, end, -side)
                if abs(_signed_area(outside)) > SUPPORT_AREA_EPS_M2:
                    remaining.append(outside)
                polygon = _clip_edge(polygon, start, end, side)
        uncovered = remaining
        if not uncovered:
            return True
    return False


def _bounds(vertices):
    return tuple(min(p[i] for p in vertices) for i in range(3)), tuple(
        max(p[i] for p in vertices) for i in range(3)
    )


def _inside(tree, point):
    direction = Vector((0.873, 0.391, 0.289)).normalized()
    origin = Vector(point)
    for hits in range(10000):
        hit = tree.ray_cast(origin, direction)
        if hit[0] is None:
            return hits % 2 == 1
        origin = hit[0] + direction * 1e-5
    raise ValueError("containment ray exceeded intersection budget")


def collision(vertices, triangles, obstacles):
    lo, hi = _bounds(vertices)
    low = tuple(v - MARGIN_M for v in lo)
    high = tuple(v + MARGIN_M for v in hi)
    body = BVHTree.FromPolygons(vertices, triangles, all_triangles=True)
    for name, points, faces, tree, bounds in obstacles:
        if any(bounds[1][i] < low[i] or bounds[0][i] > high[i] for i in range(3)):
            continue
        if body.overlap(tree):
            return name
        # Clip triangles against the conservative whole-body box. This catches
        # open sheets, obstacles fully inside the body, and edges between vertices.
        # Reverse point-containment is unnecessary: every contained obstacle
        # triangle intersects this box, even without crossing the body surface.
        if any(triangle_hits_box([points[i] for i in face], low, high) for face in faces):
            return name
        if _inside(tree, vertices[0]):
            return name
        if any(tree.find_nearest(p, MARGIN_M)[0] is not None for p in vertices):
            return name
    return None


def anchor_head_points(places: Places):
    # Robots occupy floor anchors only. Bare seat keys retain the seated human
    # target height; person-prefixed keys also label that human observer.
    points = {
        f"{r.name}/{a.name}": (
            a.at[0],
            a.at[1],
            a.at[2] + (ROBOT_EYE_M if a.kind == "floor" else SIGHT_AIM_RISE["seat"]),
        )
        for r in places.rooms
        for a in r.anchors
        if a.kind in ("floor", "seat")
    }
    points.update(
        {
            person_head_endpoint(f"{room.name}/{anchor.name}"): (
                anchor.at[0],
                anchor.at[1],
                anchor.at[2] + SIGHT_AIM_RISE[anchor.kind],
            )
            for room in places.rooms
            for anchor in room.anchors
            if anchor.kind in ("floor", "seat")
        }
    )
    return points


def bake(house: Path, places_path: Path, assets: Path, avatars: tuple[str, ...], output: Path):
    if output.exists():
        raise ValueError("output already exists; choose a fresh artifact path")
    source_paths = (
        house,
        places_path,
        *recipe.sources(),
        *(avatar_fbx(assets, avatar) for avatar in avatars),
    )
    initial_digests = tuple(digest_file(path) for path in source_paths)
    places = Places.model_validate_json(places_path.read_text())
    # An editor house names its rooms' floors in the draft beside the blend and
    # is opened the way its bake measured it (doors hung); an Infinigen house
    # names them in its object names.
    if (house.parent / "draft.json").is_file():
        draft = editor.load_draft(house.parent)
        editor.open_prepared(house, draft)
        slabs = editor.floors(draft)
        # The editor lays each room's wooden finish as `<room>:floorboards`,
        # 1 mm above the slab: floor to lie on, not furniture to hit.
        support = {obj.name for _, obj in slabs} | {f"{name}:floorboards" for name, _ in slabs}
    else:
        bpy.ops.wm.open_mainfile(filepath=str(house))
        # A list of every mesh named `*.floor` (FLOOR_SUFFIX): the meshes the
        # obstacle loop below skipped by that suffix before editor houses came.
        slabs = named_floor_objects(bpy.data.objects)
        support = {obj.name for _, obj in slabs}
    floors = {name: floor_of(obj) for name, obj in slabs}
    # The entrance an editor house's bake adds outside the front door has no
    # floor mesh of its own, so nobody is measured falling there.
    unfloored = sorted({r.name for r in places.rooms} - set(floors) - {"entrance"})
    if unfloored:
        raise ValueError(f"rooms with no floor mesh: {unfloored}")
    door_bounds = {}
    for obj in bpy.data.objects:
        if obj.type != "MESH" or not any(f in obj.name for f in DOOR_FACTORIES):
            continue
        original = obj.rotation_euler.z
        closed = (
            obj["lutopia_closed_angle"]
            if "lutopia_closed_angle" in obj
            else door_shut_swing(original)
        )
        measured = {}
        for state, angle in (("open", door_open_swing(original)), ("closed", closed)):
            obj.rotation_euler.z = angle
            bpy.context.view_layer.update()
            vertices, _ = floor_pose.evaluated_geometry(obj)
            measured[state] = _bounds(vertices)
        pivot = obj.matrix_world.translation
        radius = max(math.hypot(p.x - pivot.x, p.y - pivot.y) for p in vertices)
        measured["sweep"] = (
            (pivot.x - radius, pivot.y - radius, measured["closed"][0][2]),
            (pivot.x + radius, pivot.y + radius, measured["closed"][1][2]),
        )
        door_bounds[obj.name] = measured
        obj.rotation_euler.z = door_open_swing(original)
    bpy.context.view_layer.update()
    obstacles = []
    for obj in sorted(bpy.data.objects, key=lambda o: o.name):
        if obj.type != "MESH" or obj.hide_render:
            continue
        vertices, triangles = floor_pose.evaluated_geometry(obj)
        if not triangles:
            continue
        # Floor slabs are the support; the building shell's subfloor is below
        # contact and excluded by clipping individual triangles at candidate z.
        if obj.name in support:
            continue
        obstacles.append(
            (
                obj.name,
                vertices,
                triangles,
                BVHTree.FromPolygons(vertices, triangles, all_triangles=True),
                _bounds(vertices),
            )
        )
    accepted = []
    rejected = {}
    for avatar in avatars:
        rig, mesh = import_avatar(assets, avatar, avatar)
        for room in (r for r in places.rooms if r.name in floors):
            floor_triangles, floor_z, _ = floors[room.name]
            local_obstacles = []
            for name, points, faces, _, _bounds_ in obstacles:
                above = [f for f in faces if max(points[i].z for i in f) > floor_z + CONTACT_M]
                if above:
                    local_obstacles.append(
                        (
                            name,
                            points,
                            above,
                            BVHTree.FromPolygons(points, above, all_triangles=True),
                            _bounds_,
                        )
                    )
            for anchor in room.of_kind("floor"):
                for angle in range(0, 360, 45):
                    vertices, triangles = floor_pose.apply_floor_pose(
                        rig,
                        mesh,
                        anchor=anchor.at,
                        heading=(math.cos(math.radians(angle)), math.sin(math.radians(angle))),
                    )
                    lo, hi = _bounds(vertices)
                    reason = None
                    if abs(lo[2] - floor_z) > CONTACT_M:
                        reason = "floor-contact"
                    elif not footprint_supported(floor_triangles, lo, hi):
                        reason = "floor-support"
                    else:
                        reason = collision(vertices, triangles, local_obstacles)
                    if reason:
                        rejected[reason] = rejected.get(reason, 0) + 1
                        continue
                    bones = rig.pose.bones
                    head = tuple(
                        rig.matrix_world
                        @ ((bones["Bip01 LEye"].head + bones["Bip01 REye"].head) / 2)
                    )
                    body_points = tuple(
                        tuple(rig.matrix_world @ bones[name].head)
                        for name in (
                            "Bip01 Head",
                            "Bip01 Spine1",
                            "Bip01 Pelvis",
                            "Bip01 L Foot",
                            "Bip01 R Foot",
                        )
                    )
                    key = f"{room.name}/fall-{sum(p.room == room.name for p in accepted)}"
                    accepted.append(
                        FloorPlacement(
                            key=key,
                            room=room.name,
                            start_anchor=anchor.name,
                            avatar=avatar,
                            rig_matrix=tuple(tuple(row) for row in rig.matrix_world),
                            bounds_min=lo,
                            bounds_max=hi,
                            head=head,
                            body_points=body_points,
                            floor_z=floor_z,
                            contact_vertices=sum(abs(v.z - floor_z) <= CONTACT_M for v in vertices),
                            minimum_gap_m=lo[2] - floor_z,
                        )
                    )
                    print(f"accepted {key} {avatar} {anchor.name} {angle}", flush=True)
                    break
                # One candidate per room/avatar keeps the first experiment bounded.
                if any(p.room == room.name and p.avatar == avatar for p in accepted):
                    break
        bpy.data.objects.remove(mesh, do_unlink=True)
        bpy.data.objects.remove(rig, do_unlink=True)
    missing = [a for a in avatars if not any(p.avatar == a for p in accepted)]
    if missing:
        raise ValueError(f"no placement for requested avatar(s) {missing}; rejections={rejected}")
    points = anchor_head_points(places)
    points.update({p.key: p.head for p in accepted})

    def clear(a, b):
        ray = Vector(b) - Vector(a)
        distance = ray.length
        if distance < 1e-6:
            return True
        direction = ray.normalized()
        return all(
            tree.ray_cast(Vector(a), direction, distance - 1e-4)[0] is None
            for _, _, _, tree, _ in obstacles
        )

    visibility, body_samples = {}, {}
    for source, origin in points.items():
        for placement in accepted:
            visibility["|".join(sorted((source, placement.key)))] = clear(origin, placement.head)
            body_samples[source + "|" + placement.key] = sum(
                1 << i for i, p in enumerate(placement.body_points) if clear(origin, p)
            )
    if tuple(digest_file(path) for path in source_paths) != initial_digests:
        raise ValueError("source changed during floor bake; discard and bake again")
    result = FloorPlacements(
        house_key=places.house_key,
        house_digest=digest_file(house),
        places_digest=digest_file(places_path),
        pose_digest=recipe.digest(),
        avatar_digests={a: digest_file(avatar_fbx(assets, a)) for a in avatars},
        placements=tuple(accepted),
        points=points,
        visibility=visibility,
        body_samples=body_samples,
        door_bounds=door_bounds,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(result.model_dump_json(indent=2))
    print(f"wrote {output}: {len(accepted)} placements; rejections={rejected}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--house", type=Path, required=True)
    parser.add_argument("--places", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--avatar", action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("output already exists; choose a fresh artifact path")
    bake(args.house, args.places, args.assets, tuple(args.avatar), args.output)


if __name__ == "__main__":
    main()
