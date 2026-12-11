"""Offline preparation of an interaction house from an existing Infinigen bake.

The derived variant has its own key. Original geometry and previously generated
weeks remain untouched. Added furniture uses the source house's real assets.
"""

import math
from collections import deque

import bpy
from mathutils import Matrix, Vector

from ludius.house.bake.fixtures import _floors, _room_exterior_edges
from ludius.house.bake.mesh import _tree_and_box, on_floor
from ludius.house.places import Places, Room
from ludius.house.spec import HouseSpec
from ludius.house.store import HouseStore
from ludius.spots import ENTRANCE
from ludius.things.catalogue import infinigen_assets


def _clone_mesh(source, name):
    mesh = bpy.data.meshes.new_from_object(
        source.evaluated_get(bpy.context.evaluated_depsgraph_get())
    )
    clone = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(clone)
    clone.matrix_world = source.matrix_world.copy()
    clone["lutopia_source_asset"] = source.name
    return clone


def _add_living_sofa(original):
    """Place a real sofa in measured free space, then let the bake measure seats."""
    cards = original.objects.cards
    existing = [c for c in cards if c.kind == "sofa" and c.room == "living-room"]
    if existing:
        for card in existing:
            bpy.data.objects[card.id]["lutopia_seat_count"] = 2
        # The bake still measures both cushions; the tag is not a readiness claim.
        return
    bank = HouseStore().load(HouseSpec(version=original.spec.version, seed=0, variant="fullhouse"))
    with bpy.data.libraries.load(str(bank.blend), link=False) as (available, loaded):
        loaded.objects = [
            n for n in available.objects if n.startswith("SofaFactory") and ".spawn_asset(" in n
        ]
    for obj in loaded.objects:
        bpy.context.scene.collection.objects.link(obj)
    bpy.context.view_layer.update()
    if not loaded.objects:
        raise ValueError("The bank house needs a SofaFactory asset")
    source = min(loaded.objects, key=lambda o: o.dimensions.x * o.dimensions.y)
    _, (lo, hi) = _tree_and_box(source)
    origin = Vector(((lo.x + hi.x) / 2, (lo.y + hi.y) / 2, lo.z))
    sofa = _clone_mesh(source, "SofaFactory(99001).spawn_asset(living-room)")
    floor = _floors()["living-room"]
    obstacles = [c for c in cards if c.box_hi[2] > lo.z + 0.2 and c.kind not in {"rug", "window"}]
    placed = False
    for anchor in original.places.room("living-room").of_kind("floor"):
        for angle in (0, math.pi / 2, math.pi, 3 * math.pi / 2):
            sofa.matrix_world = (
                Matrix.Translation(Vector(anchor.at))
                @ Matrix.Rotation(angle, 4, "Z")
                @ Matrix.Translation(-origin)
                @ source.matrix_world
            )
            bpy.context.view_layer.update()
            _, (a, b) = _tree_and_box(sofa)
            if not all(
                on_floor(floor, x, y)
                for x in (a.x - 0.15, b.x + 0.15)
                for y in (a.y - 0.15, b.y + 0.15)
            ):
                continue
            if any(
                a.x < c.box_hi[0] + 0.25
                and b.x > c.box_lo[0] - 0.25
                and a.y < c.box_hi[1] + 0.25
                and b.y > c.box_lo[1] - 0.25
                for c in obstacles
            ):
                continue
            if not _preserves_room_routes(original, a, b):
                continue
            placed = True
            break
        if placed:
            break
    if not placed:
        raise ValueError("No collision-free living-room position for the available sofa")
    sofa["lutopia_room"] = "living-room"
    sofa["lutopia_seat_count"] = 2
    print(f"Added {source.name} in living-room at {anchor.at}; yaw offset={angle}", flush=True)
    for obj in loaded.objects:
        bpy.data.objects.remove(obj, do_unlink=True)


def _preserves_room_routes(house, lo, hi):
    """Reserve the sofa footprint plus body clearance on the measured walk grid."""

    grid = house.nav.grid
    allowed = set()
    for y, row in enumerate(grid.walk):
        for x, cell in enumerate(row):
            px, py = grid.x0 + (x + 0.5) * grid.step, grid.y0 + (y + 0.5) * grid.step
            if cell == "1" and not (
                lo.x - 0.35 <= px <= hi.x + 0.35 and lo.y - 0.35 <= py <= hi.y + 0.35
            ):
                allowed.add((x, y))
    start = grid.cell(*house.places.room(ENTRANCE).stand[:2])
    if start not in allowed:
        return False
    reached = {start}
    queue = deque([start])
    while queue:
        x, y = queue.popleft()
        for node in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
            if node in allowed and node not in reached:
                reached.add(node)
                queue.append(node)
    return all(
        any(grid.cell(*a.at[:2]) in reached for a in room.of_kind("floor"))
        for room in house.places.rooms
    )


def prepare_geometry(spec, out_dir):
    target = out_dir / "scene.blend"
    if target.is_file():
        return
    if spec.variant == "twobed-interaction-v2":
        original = HouseStore().load(
            HouseSpec(version=spec.version, seed=spec.seed, variant="twobed-interaction-v1")
        )
        bpy.ops.wm.open_mainfile(filepath=str(original.blend))
        _add_living_sofa(original)
        bpy.context.scene["lutopia_source_house"] = original.spec.key
        bpy.ops.wm.save_as_mainfile(filepath=str(target))
        return
    base = HouseSpec(version=spec.version, seed=spec.seed, variant="twobed")
    original = HouseStore().load(base)
    bpy.ops.wm.open_mainfile(filepath=str(original.blend))
    bank = HouseStore().load(HouseSpec(version=spec.version, seed=0, variant="fullhouse"))
    with bpy.data.libraries.load(str(bank.blend), link=False) as (available, loaded):
        loaded.objects = [
            n
            for n in available.objects
            if n.startswith("SideTableFactory") and ".spawn_asset(" in n
        ]
    for obj in loaded.objects:
        bpy.context.scene.collection.objects.link(obj)
    bpy.context.view_layer.update()
    tables = sorted(
        (o for o in loaded.objects if o.type == "MESH"),
        key=lambda o: (o.dimensions.x * o.dimensions.y, o.name),
    )
    if not tables:
        raise ValueError("The source bake needs a SideTableFactory asset")
    source = tables[0]
    _, (lo, hi) = _tree_and_box(source)
    origin = Vector(((lo.x + hi.x) / 2, (lo.y + hi.y) / 2, lo.z))
    doors = [
        o.matrix_world.translation.copy()
        for o in bpy.data.objects
        if "DoorFactory" in o.name and o.type == "MESH"
    ]
    cards = original.objects.cards
    floors = _floors()
    for room in original.places.rooms:
        if room.of_kind("surface"):
            continue
        options = [
            a
            for a in room.of_kind("floor")
            if all(math.dist(a.at[:2], d[:2]) >= 1.0 for d in doors)
        ]
        if not options:
            raise ValueError(f"{room.name}: no safe furniture position away from door leaves")
        # Entrance is a logical partition of a physical floor mesh.
        floor = next(tris for tris in floors.values() if on_floor(tris, *room.stand[:2]))
        added = _clone_mesh(source, f"SideTableFactory(99000).spawn_asset({room.name})")
        for anchor in sorted(options, key=lambda a: (a.clear_m, a.name)):
            at = anchor.at
            added.matrix_world = Matrix.Translation(Vector(at) - origin) @ source.matrix_world
            bpy.context.view_layer.update()
            _, (a, b) = _tree_and_box(added)
            if not all(on_floor(floor, x, y) for x in (a.x, b.x) for y in (a.y, b.y)):
                continue
            if any(
                c.kind not in {"rug", "window"}
                and all(a[i] < c.box_hi[i] + 0.05 and b[i] > c.box_lo[i] - 0.05 for i in range(3))
                for c in cards
            ):
                continue
            if not _preserves_room_routes(original, a, b):
                continue
            break
        else:
            bpy.data.objects.remove(added, do_unlink=True)
            raise ValueError(f"{room.name}: no collision-free table position preserving routes")
        added["lutopia_room"] = room.name
        print(f"Added {source.name} in {room.name} at {at}", flush=True)
    for obj in loaded.objects:
        bpy.data.objects.remove(obj, do_unlink=True)
    for obj in bpy.data.objects:
        if obj.type == "MESH" and "DoorFactory" in obj.name and ".spawn_asset(" in obj.name:
            closed = math.pi / 2 + round((obj.rotation_euler.z - math.pi / 2) / math.pi) * math.pi
            obj["lutopia_closed_angle"] = closed
            obj.rotation_euler.z = closed + math.pi / 2
    bpy.context.view_layer.update()
    _add_missing_windows(original)

    # These become episode props. Leaving their old embedded copies in the
    # fixed house would make an unpickable duplicate of the requested object.
    moving = infinigen_assets()
    for obj in list(bpy.data.objects):
        if obj.name.split("(", 1)[0] in moving:
            bpy.data.objects.remove(obj, do_unlink=True)
    bpy.context.scene["lutopia_source_house"] = base.key
    bpy.ops.wm.save_as_mainfile(filepath=str(target))


def assign_added_surfaces(places):
    grouped = {r.name: [] for r in places.rooms}
    for room in places.rooms:
        for anchor in room.anchors:
            source = bpy.data.objects.get(anchor.source) if anchor.source else None
            owner = source.get("lutopia_room") if source else None
            grouped[owner or room.name].append(anchor)
    rooms = []
    for room in places.rooms:
        anchors = []
        for kind in ("floor", "seat", "surface"):
            same = sorted(
                (a for a in grouped[room.name] if a.kind == kind), key=lambda a: -a.clear_m
            )
            anchors.extend(a.model_copy(update={"name": f"{kind}-{i}"}) for i, a in enumerate(same))
        rooms.append(Room(name=room.name, floor_area_m2=room.floor_area_m2, anchors=tuple(anchors)))
    return Places(house_key=places.house_key, rooms=tuple(rooms))


def _add_missing_windows(original):
    floors = _floors()
    cards = original.objects.cards
    sources = sorted(
        (
            o
            for o in bpy.data.objects
            if o.type == "MESH" and o.name.startswith("WindowFactory") and ".spawn_asset(" in o.name
        ),
        key=lambda o: o.name,
    )
    if not sources:
        raise ValueError("A source WindowFactory asset is required")
    for name in original.places.names():
        if any(c.kind == "window" and c.room == name for c in cards):
            continue
        entry = bpy.data.objects["entrance"].matrix_world.translation
        edges = _room_exterior_edges(floors, name, original, entry)
        if not edges:
            continue
        edge = max(edges, key=lambda e: e["length_m"])
        a, b = edge["a"], edge["b"]
        center = Vector(
            ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, original.places.room(name).stand[2] + 1.35)
        )
        angle = math.atan2(b[1] - a[1], b[0] - a[0])
        window = _clone_mesh(sources[0], f"WindowFactory(99000).spawn_asset({name})")
        window.matrix_world = Matrix.Identity(4)
        coords = [v.co for v in window.data.vertices]
        extents = [max(v[i] for v in coords) - min(v[i] for v in coords) for i in range(3)]
        if extents[1] > extents[0]:
            window.data.transform(Matrix.Rotation(-math.pi / 2, 4, "Z"))
        coords = [v.co.copy() for v in window.data.vertices]
        lo = Vector(tuple(min(v[i] for v in coords) for i in range(3)))
        hi = Vector(tuple(max(v[i] for v in coords) for i in range(3)))
        window.data.transform(Matrix.Translation(-(lo + hi) / 2))
        width = min(1.2, edge["length_m"] - 0.4)
        window.data.transform(Matrix.Diagonal((width / (hi.x - lo.x), 1.0, 1.0 / (hi.z - lo.z), 1)))
        window.matrix_world = Matrix.Translation(center) @ Matrix.Rotation(angle, 4, "Z")
        window["lutopia_room"] = name
        bpy.ops.mesh.primitive_cube_add(size=1, location=center)
        cutter = bpy.context.object
        cutter.name = "window-aperture"
        cutter.dimensions = (width - 0.1, 1.0, 0.9)
        cutter.rotation_euler.z = angle
        bpy.context.view_layer.update()
        normal = Vector((-math.sin(angle), math.cos(angle), 0))
        start = center - normal * 0.5
        cut = 0
        for wall in sorted(
            (o for o in bpy.data.objects if o.type == "MESH" and o.name.endswith(".wall")),
            key=lambda o: o.name,
        ):
            tree, _ = _tree_and_box(wall)
            if tree.ray_cast(start, normal, 1.0)[0] is None:
                continue
            modifier = wall.modifiers.new("interaction-window", "BOOLEAN")
            modifier.operation, modifier.solver, modifier.object = "DIFFERENCE", "EXACT", cutter
            with bpy.context.temp_override(
                object=wall, active_object=wall, selected_objects=[wall]
            ):
                bpy.ops.object.modifier_apply(modifier=modifier.name)
            tree, _ = _tree_and_box(wall)
            if tree.ray_cast(start, normal, 1.0)[0] is not None:
                raise ValueError(f"{name}: window aperture still blocked by {wall.name}")
            cut += 1
        bpy.data.objects.remove(cutter, do_unlink=True)
        if not cut:
            raise ValueError(f"{name}: no exterior wall at proposed window")
        print(f"Added real window and cut its wall opening in {name}", flush=True)
