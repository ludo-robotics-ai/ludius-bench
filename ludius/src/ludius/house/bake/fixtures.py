"""Measure exterior boundaries and verify the furnished house's door leaves."""

import json
import math
from collections import Counter

import bpy
from mathutils import Vector

from ludius.house.bake import editor
from ludius.house.bake.doors import door_leaves
from ludius.house.bake.entrance import ENTRANCE_RADIUS_M
from ludius.house.bake.mesh import _tree_and_box, floor_of, named_floor_objects, on_floor
from ludius.house.layout import digest
from ludius.house.spec import EditorHouseSpec
from ludius.spots import ENTRANCE, split_spot


def _floors():
    """An Infinigen house's floors, by room, from the names its objects carry."""
    return {name: floor_of(obj)[0] for name, obj in named_floor_objects(bpy.data.objects)}


def _scene(house):
    """Open the scene as the house's own source measures it, and name what the
    fixtures need of it: each room's floor triangles, and where the front door
    is. An editor house says both in its draft; an Infinigen house in its
    object names."""
    if isinstance(house.spec, EditorHouseSpec):
        draft = editor.load_draft(house.blend.parent)
        editor.open_prepared(house.blend, draft)
        floors = {name: floor_of(obj)[0] for name, obj in editor.floors(draft)}
        return floors, Vector(editor.entrance_point(draft))
    bpy.ops.wm.open_mainfile(filepath=str(house.blend))
    return _floors(), bpy.data.objects["entrance"].matrix_world.translation


def _exterior_edges(floors, name):
    edges = Counter()
    oriented = {}
    for tri in floors[name]:
        points = [(round(v.x, 4), round(v.y, 4)) for v in tri]
        for a, b in zip(points, points[1:] + points[:1], strict=True):
            edge = tuple(sorted((a, b)))
            edges[edge] += 1
            oriented[edge] = (a, b)
    boundary = [oriented[e] for e, count in edges.items() if count == 1]
    # Floor meshes subdivide even straight exterior edges into sub-metre
    # segments. Merge collinear neighbours before asking whether a window fits.
    changed = True
    while changed:
        changed = False
        for i, (a, b) in enumerate(boundary):
            for j, (c, d) in enumerate(boundary):
                if i == j or b != c:
                    continue
                cross = (b[0] - a[0]) * (d[1] - b[1]) - (b[1] - a[1]) * (d[0] - b[0])
                if abs(cross) <= 1e-4:
                    boundary = [e for k, e in enumerate(boundary) if k not in (i, j)] + [(a, d)]
                    changed = True
                    break
            if changed:
                break
    exterior = []
    for a, b in boundary:
        length = math.dist(a, b)
        if length < 1.0:
            continue
        mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        normal = (-(b[1] - a[1]) / length, (b[0] - a[0]) / length)
        samples = [
            (mid[0] + sign * normal[0] * 0.4, mid[1] + sign * normal[1] * 0.4) for sign in (-1, 1)
        ]
        if any(not any(on_floor(tris, *p) for tris in floors.values()) for p in samples):
            exterior.append({"a": a, "b": b, "length_m": length})
    return exterior


def _room_exterior_edges(floors, name, house, entry):
    if name != ENTRANCE:
        return _exterior_edges(floors, name)
    stand = house.places.room(ENTRANCE).stand
    host = next(n for n, tris in floors.items() if on_floor(tris, *stand[:2]))
    candidates = []
    for edge in _exterior_edges(floors, host):
        a, b = Vector(edge["a"]), Vector(edge["b"])
        direction = (b - a).normalized()
        projected = (entry.xy - a).dot(direction)
        nearest = a + direction * min(max(projected, 0), edge["length_m"])
        if (nearest - entry.xy).length > 0.5:
            continue
        for offset in (-1.25, 1.25):
            t = projected + offset
            if 0.7 <= t <= edge["length_m"] - 0.7:
                center = a + direction * t
                candidates.append(
                    {
                        "a": tuple(center - direction * 0.65),
                        "b": tuple(center + direction * 0.65),
                        "length_m": 1.3,
                    }
                )
    return candidates


def measure_fixtures(house):
    floors, entry = _scene(house)
    objects = house.objects
    nav = house.nav
    rooms = {
        r.name: {
            "doors": [],
            "windows": [c.id for c in objects.cards if c.room == r.name and c.kind == "window"],
        }
        for r in house.places.rooms
    }
    edges = [e for e in nav.edges if split_spot(e.a)[0] != split_spot(e.b)[0]]

    def position(spot):
        room, anchor = split_spot(spot)
        return Vector(house.places.room(room).anchor(anchor).at) + Vector((0, 0, 0.9))

    def blocks(tree, a, b):
        delta = b - a
        hit = tree.ray_cast(a, delta.normalized(), delta.length)
        return hit[0] is not None

    bindings = []
    measured_angles = {leaf.id: (leaf.open_z, leaf.closed_z) for leaf in house.doors.leaves}

    def room_at(point):
        found = [name for name, tris in floors.items() if on_floor(tris, point.x, point.y)]
        if found and (point.xy - entry.xy).length <= ENTRANCE_RADIUS_M:
            return ENTRANCE
        return found[0] if found else None

    for obj in door_leaves():
        original_angle = obj.rotation_euler.z
        authored_closed_angle = obj.get("lutopia_closed_angle")
        measured = measured_angles.get(obj.name)
        open_angle = original_angle if authored_closed_angle is not None else None
        # Interaction variants store this authoring aid on the Blender object.
        # A published fullhouse predates that property, but its independently
        # measured doors.json contains both rotations. Accept either source so
        # fixture evidence can be added without rebaking geometry.
        if authored_closed_angle is not None:
            closed_angle = authored_closed_angle
        elif measured is not None:
            open_angle, closed_angle = measured
        else:
            raise ValueError(f"{obj.name}: no door angles are available for fixture audit")
        obj.rotation_euler.z = open_angle
        bpy.context.view_layer.update()
        open_tree, _ = _tree_and_box(obj)
        obj.rotation_euler.z = closed_angle
        bpy.context.view_layer.update()
        closed_tree, (lo, hi) = _tree_and_box(obj)
        crossed = [
            e
            for e in edges
            if blocks(closed_tree, position(e.a), position(e.b))
            and not blocks(open_tree, position(e.a), position(e.b))
        ]
        related = sorted({split_spot(p)[0] for e in crossed for p in (e.a, e.b)})
        local = [Vector(p) for p in obj.bound_box]
        thin = min(range(2), key=lambda i: max(v[i] for v in local) - min(v[i] for v in local))
        axis = Vector((1, 0, 0) if thin == 0 else (0, 1, 0))
        normal = (obj.matrix_world.to_3x3() @ axis).normalized()
        center = (lo + hi) / 2
        center.z = lo.z + min(0.9, (hi.z - lo.z) / 2)
        a, b = center - normal, center + normal
        clear_open = not blocks(open_tree, a, b)
        blocked_closed = blocks(closed_tree, a, b)
        measured_rooms = sorted({r for p in (a, b) if (r := room_at(p)) is not None})
        if not related and clear_open and blocked_closed:
            related = measured_rooms
        obj.rotation_euler.z = original_angle
        bpy.context.view_layer.update()
        record = {
            "source": obj.name,
            "rooms": related,
            "open_angle": open_angle,
            "closed_angle": closed_angle,
            "open_verified": bool(related) and (bool(crossed) or clear_open),
            "closed_verified": bool(related) and (bool(crossed) or blocked_closed),
            "evidence": "Closed leaf blocks a doorway ray which is clear with the open leaf",
            "probe": {
                "from": tuple(a),
                "to": tuple(b),
                "open_clear": clear_open,
                "closed_blocked": blocked_closed,
            },
            "crossing_edges": [[e.a, e.b] for e in crossed],
        }
        bindings.append(record)
        for room in related:
            rooms[room]["doors"].append(record)
    for name, room in rooms.items():
        exterior = _room_exterior_edges(floors, name, house, entry)
        room["exterior_edges"] = exterior
        room["window_feasible"] = bool(exterior)
        room["window_exception"] = (
            "All measured floor boundaries face another interior room; no exterior segment >=1m"
            if not exterior
            else ""
        )
    if isinstance(house.spec, EditorHouseSpec):
        draft = editor.load_draft(house.blend.parent)
        declared = {tuple(sorted(d["rooms"])) for d in draft["floor_plan"]["doors"]}
        measured = {tuple(sorted(d["rooms"])) for d in bindings}
        passages = {}
        for edge in edges:
            pair = tuple(sorted((split_spot(edge.a)[0], split_spot(edge.b)[0])))
            if ENTRANCE in pair or pair in declared or pair in measured:
                continue
            passages.setdefault(pair, []).append([edge.a, edge.b])
        for pair, crossings in passages.items():
            record = {
                "rooms": list(pair),
                "source": "measured walk-grid edges across an editor boundary with no authored door",
                "walkable_verified": True,
                "crossing_edges": crossings,
            }
            for name in pair:
                rooms[name].setdefault("open_connections", []).append(record)
    doc = {
        "schema_version": 1,
        "house_key": house.spec.key,
        "blend_sha256": digest(house.blend),
        "rooms": rooms,
        "door_bindings": bindings,
    }
    (house.blend.parent / "fixtures.json").write_text(json.dumps(doc, indent=2) + "\n")
    print(
        json.dumps(
            {
                name: {
                    "doors": len(r["doors"]),
                    "windows": len(r["windows"]),
                    "window_feasible": r["window_feasible"],
                }
                for name, r in rooms.items()
            }
        ),
        flush=True,
    )
