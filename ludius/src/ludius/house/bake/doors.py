"""Measure physical leaves from the open Blender scene, once at house bake."""

import math

import bpy

from ludius.house.bake.mesh import DOOR_FACTORIES
from ludius.house.body import BODY_R_M
from ludius.house.doors import (
    DOOR_REACH_M,
    GEOMETRY_EPS,
    Door,
    Doors,
    door_open_swing,
    door_shut_swing,
)
from ludius.spots import spot_name


def prepare_doors(*, authored_angles: bool):
    """Set the rendered open pose before any geometry bake; preserve hinge sides."""
    closed_angles = {}
    for obj in bpy.data.objects:
        if obj.type == "MESH" and any(f in obj.name for f in DOOR_FACTORIES):
            closed_angles[obj.name] = (
                obj["lutopia_closed_angle"]
                if authored_angles
                else door_shut_swing(obj.rotation_euler.z)
            )
            obj.rotation_euler.z = door_open_swing(obj.rotation_euler.z)
    bpy.context.view_layer.update()
    return closed_angles


def closed_box(obj, closed_z):
    open_z = obj.rotation_euler.z
    obj.rotation_euler.z = closed_z
    bpy.context.view_layer.update()
    matrix = obj.matrix_world.copy()
    evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = evaluated.to_mesh()
    used = {v for polygon in mesh.polygons for v in polygon.vertices}
    points = [matrix @ mesh.vertices[v].co for v in used]
    evaluated.to_mesh_clear()
    yaw = math.atan2(matrix[1][0], matrix[0][0])
    c, s = math.cos(yaw), math.sin(yaw)
    local = [(c * p.x + s * p.y, -s * p.x + c * p.y, p.z) for p in points]
    lo = [min(p[i] for p in local) for i in range(3)]
    hi = [max(p[i] for p in local) for i in range(3)]
    mid = [(a + b) / 2 for a, b in zip(lo, hi, strict=True)]
    center = (c * mid[0] - s * mid[1], s * mid[0] + c * mid[1], mid[2])
    half = tuple((b - a) / 2 for a, b in zip(lo, hi, strict=True))
    obj.rotation_euler.z = open_z
    bpy.context.view_layer.update()
    return center, half, yaw


def adjacent_room(door_id, center, normal, sign, named_floors, on_floor):
    ambiguous = False
    for distance in (0.5, 0.75, 1.0):
        x, y = (center[i] + sign * distance * normal[i] for i in range(2))
        found = {room for room, tris in named_floors.items() if on_floor(tris, x, y)}
        if len(found) == 1:
            return found.pop()
        ambiguous = ambiguous or len(found) > 1
    if ambiguous:
        raise ValueError(f"{door_id}: ambiguous adjacent floors on side {sign}")
    return None


def door_leaves() -> list:
    """Every door leaf mesh in the open scene, by name."""
    return [
        obj
        for obj in sorted(bpy.data.objects, key=lambda o: o.name)
        if obj.type == "MESH" and any(f in obj.name for f in DOOR_FACTORIES)
    ]


def measure_doors(places, named_floors, on_floor, rays, closed_angles, leaves):
    """One `Door` per leaf object in `leaves`; an empty `leaves` is a house
    whose doorways are all measured open."""
    measured = []
    for obj in sorted(leaves, key=lambda o: o.name):
        open_z = obj.rotation_euler.z
        closed_z = closed_angles[obj.name]
        center, half, yaw = closed_box(obj, closed_z)
        c, s = math.cos(yaw), math.sin(yaw)
        normal = (c, s) if half[0] < half[1] else (-s, c)
        rooms = [
            adjacent_room(obj.name, center, normal, sign, named_floors, on_floor)
            for sign in (-1, 1)
        ]
        if None in rooms and (obj.parent is None or obj.parent.name != "entrance"):
            raise ValueError(f"{obj.name}: interior leaf has an unmeasured adjacent floor")
        if rooms[0] is None:
            rooms.reverse()
        if len(set(rooms)) != 2:
            raise ValueError(f"{obj.name}: closed leaf does not border two rooms: {rooms}")
        reachable = []
        approaches = {}
        for room_id in (r for r in rooms if r is not None):
            candidates = []
            for anchor in places.room(room_id).of_kind("floor"):
                eye = (anchor.at[0], anchor.at[1], center[2])
                dx, dy = eye[0] - center[0], eye[1] - center[1]
                gap = math.hypot(
                    max(abs(c * dx + s * dy) - half[0], 0), max(abs(-s * dx + c * dy) - half[1], 0)
                )
                if BODY_R_M <= gap <= DOOR_REACH_M + GEOMETRY_EPS and rays.clear(eye, center):
                    name = spot_name(room_id, anchor.name)
                    reachable.append(name)
                    candidates.append((math.dist(eye, center), name))
            if not candidates:
                raise ValueError(f"{obj.name}: no clear approach in {room_id}")
            approaches[room_id] = min(candidates)[1]
        measured.append(
            Door(
                id=obj.name,
                rooms=tuple(rooms),
                approaches=approaches,
                reachable=tuple(reachable),
                center=center,
                half=half,
                yaw=yaw,
                open_z=open_z,
                closed_z=closed_z,
            )
        )
    return Doors(house_key=places.house_key, leaves=tuple(measured))
