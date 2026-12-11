"""Editor houses: what the house editor exported, read the way the bake reads Infinigen.

The editor (`tools/house_editor.md`) publishes `scene.blend` and `draft.json`
side by side. The blend names things its own way — a room's floor mesh spans
the draft room's bounds, every full-height wall piece is `Full wall`, furniture keeps
Infinigen's `<Factory>(seed).spawn_asset(n)` names — and the draft carries what
the blend does not: the room list, the doorways, and which of them is the
front door. This module answers the bake's questions from those two files, and
makes the blend the renderer's once, on first bake. Nothing here runs at
benchmark time.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import bpy
from mathutils import Matrix, Vector

from ludius.house.bake.mesh import DOOR_FACTORIES
from ludius.house.devices import RoomDevices

# The house editor's draft format, written into every published house: a file
# format's name, kept as published.
DRAFT_SCHEMA = "lutopia.house-draft.v1"
# What `render_house_draft.py` names a full-height wall piece; its cutaway
# twins are `Cutaway wall` and hidden from render, and hidden is how they are
# told apart here too.
WALL_PREFIX = "Full wall"
# The editor lights its scene with one sun object. The renderer relights by
# the hour through a sky texture instead, so the sun goes when the sky comes.
SUN_OBJECT = "Sun"


def load_draft(house_dir: Path) -> dict:
    path = house_dir / "draft.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} is missing — the editor publishes it beside scene.blend; fetch the house again"
        )
    draft = json.loads(path.read_text())
    if draft.get("schema") != DRAFT_SCHEMA:
        raise ValueError(
            f"{path} is schema {draft.get('schema')!r}; this code reads {DRAFT_SCHEMA}"
        )
    return draft


def room_names(draft: dict) -> tuple[str, ...]:
    names = [room["name"] for room in draft["floor_plan"]["rooms"]]
    if len(set(names)) != len(names):
        raise ValueError(f"the draft names a room twice: {names}")
    return tuple(names)


def entrance_point(draft: dict) -> tuple[float, float, float]:
    """Where the front door is: the one doorway that touches a single room."""
    outer = [door for door in draft["floor_plan"]["doors"] if len(door["rooms"]) == 1]
    if len(outer) != 1:
        raise ValueError(
            f"expected exactly one doorway opening to the outside, found {len(outer)}: {outer}"
        )
    x, y = outer[0]["at"]
    return (float(x), float(y), float(draft["floor_plan"]["floor_z"]))


# How far a floor mesh's extent may sit from its draft room's bounds and still
# be that room's floor: rounding in the export, nothing more.
FLOOR_MATCH_M = 1e-3


def floors(draft: dict) -> list[tuple[str, object]]:
    """Each room's floor mesh: the one mesh whose extent is the room's bounds.

    Matched on geometry, not the room's name: a draft may rename a room after
    the export (Theo's `bedroom-1` became `theo-room`) while the blend keeps
    the name it was exported with.
    """
    extents = []
    for obj in bpy.data.objects:
        if obj.type == "MESH":
            corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
            extents.append(
                (
                    obj,
                    [min(c[i] for c in corners) for i in range(3)]
                    + [max(c[i] for c in corners) for i in range(3)],
                )
            )
    named = []
    rooms = draft["floor_plan"]["rooms"]
    for name, room in zip(room_names(draft), rooms, strict=True):
        bounds = [*room["bounds"][0], *room["bounds"][1]]
        found = [
            obj
            for obj, extent in extents
            if all(abs(a - b) <= FLOOR_MATCH_M for a, b in zip(extent, bounds, strict=True))
        ]
        if len(found) != 1:
            raise ValueError(
                f"{name}: {len(found)} scene meshes span its bounds "
                f"{room['bounds']} ({[o.name for o in found]}), not exactly one floor"
            )
        named.append((name, found[0]))
    return named


def walls() -> list:
    found = [
        o
        for o in bpy.data.objects
        if o.type == "MESH" and o.name.startswith(WALL_PREFIX) and not o.hide_render
    ]
    if not found:
        raise ValueError(f"the scene has no rendered {WALL_PREFIX!r} mesh; nothing blocks a body")
    return found


def is_door(obj) -> bool:
    return any(factory in obj.name for factory in DOOR_FACTORIES)


def furniture() -> list:
    """Every rendered mesh of every placed piece, except door leaves.

    The editor stamps `lutopia_entity_id` on each mesh it places, and that —
    not the Infinigen name — is what makes a mesh furniture here: a wardrobe
    arrives as `cabinet_frame` and two doors, a state-capable television as
    `<entity>:off` and `<entity>:on`. What the editor hides from render is not
    in the room (the unlit television variant, a sink's boolean cutter), so it
    is not an obstacle either.

    A door leaf is not furniture here any more than in an Infinigen house: the
    bake hangs it (`_fit_door_leaves`) and measures it as a door, an obstacle
    that swings.
    """
    placed = [
        o
        for o in bpy.data.objects
        if o.type == "MESH"
        and o.get("lutopia_entity_id") is not None
        and not o.hide_render
        and not is_door(o)
    ]
    if not placed:
        raise ValueError(
            "the scene has no rendered mesh with a lutopia_entity_id; nothing is furniture"
        )
    return placed


# The human word for a placed piece whose meshes carry no factory name and
# whose asset reference names none either — the editor's own composite assets,
# by their `furnishing_role`. Closed, like `KIND_WORDS`; an unknown role crashes
# the bake and is added here.
ROLE_WORDS: dict[str, str] = {"curtained_window": "window"}


def word_of(draft: dict, kind_words: dict[str, str], factory_name):
    """The matcher's word for one placed mesh, from the first of three names
    that exists: the Infinigen factory in the mesh's own name (a bed's pillow
    is a pillow, not a bed), the factory the draft's asset reference records
    for its entity (a wardrobe's `cabinet_frame`), or the entity's furnishing
    role (a composite window asset). Each is a name the editor wrote; none is
    a guess, and a mesh with none of the three stops the bake."""
    ids = [entity["id"] for entity in draft["entities"]]
    if len(set(ids)) != len(ids):
        raise ValueError(
            f"the draft names an entity twice: {sorted(i for i in set(ids) if ids.count(i) > 1)}"
        )
    entities = {entity["id"]: entity for entity in draft["entities"]}
    references = draft["asset_references"]

    def word(obj) -> str:
        matched = factory_name.match(obj.name)
        entity_id = obj.get("lutopia_entity_id")
        if entity_id is None:
            raise ValueError(
                f"{obj.name} carries no lutopia_entity_id; the editor did not place it"
            )
        if entity_id not in entities:
            raise ValueError(
                f"{obj.name}: lutopia_entity_id {entity_id!r} names no entity in the draft — "
                "the blend and draft.json are not from one export"
            )
        entity = entities[entity_id]
        factory = None
        if matched is not None:
            factory = matched.group("factory")
        else:
            asset_id = entity.get("asset_id")
            if asset_id is None:
                raise ValueError(f"{obj.name} ({entity_id}): the draft's entity names no asset_id")
            referenced = references.get(asset_id, {}).get("factory")
            if referenced is not None:
                named = factory_name.match(referenced)
                if named is None:
                    raise ValueError(
                        f"{obj.name} ({entity['id']}): the draft's asset reference names "
                        f"factory {referenced!r}, which does not start with <SomethingFactory>"
                    )
                factory = named.group("factory")
        if factory is not None:
            if factory not in kind_words:
                raise ValueError(
                    f"{obj.name} ({entity['id']}) is a {factory} and KIND_WORDS has no word "
                    "for it — a piece without a word could never be asked for. Add the word."
                )
            return kind_words[factory]
        role = entity.get("furnishing_role")
        if role not in ROLE_WORDS:
            raise ValueError(
                f"{obj.name} ({entity['id']}) names no factory and its role {role!r} has no "
                "word in ROLE_WORDS. Add the word."
            )
        return ROLE_WORDS[role]

    return word


# Which `furnishing_role` places which switchable device. The editor's home
# defaults name a window with curtains `curtained_window` and a television
# `television`; a role not listed here places nothing switchable.
DEVICE_ROLES = {"curtained_window": "curtains", "television": "television"}


def room_devices(draft: dict) -> dict[str, RoomDevices]:
    """Per room, the switchable pieces the draft placed there, as the entity
    ids the blend's variant meshes carry (`lutopia_visual_id`)."""
    found: dict[str, dict[str, list[str]]] = {}
    for entity in draft["entities"]:
        device = DEVICE_ROLES.get(entity.get("furnishing_role"))
        if device is None:
            continue
        found.setdefault(entity["room"], {"curtains": [], "television": []})[device].append(
            entity["id"]
        )
    return {
        room: RoomDevices(
            curtains=tuple(sorted(ids["curtains"])), television=tuple(sorted(ids["television"]))
        )
        for room, ids in found.items()
    }


def _background_node(tree):
    outputs = [n for n in tree.nodes if n.type == "OUTPUT_WORLD"]
    if len(outputs) != 1:
        raise ValueError(f"expected exactly one World Output node, found {len(outputs)}")
    links = [ln for ln in tree.links if ln.to_node == outputs[0] and ln.to_socket.name == "Surface"]
    if len(links) != 1 or links[0].from_node.type != "BACKGROUND":
        raise ValueError("World Output Surface is not fed by exactly one Background node")
    return links[0].from_node


def _install_sky() -> bool:
    """A sky texture behind the background, as Infinigen leaves one. Returns
    whether anything changed."""
    world = bpy.context.scene.world
    if world is None or not world.use_nodes:
        raise ValueError("the editor scene has no node-based world to hang a sky on")
    tree = world.node_tree
    if any(n.type == "TEX_SKY" for n in tree.nodes):
        return False
    background = _background_node(tree)
    sky = tree.nodes.new("ShaderNodeTexSky")
    sky.sky_type = "NISHITA" if bpy.app.version < (5, 0, 0) else "SINGLE_SCATTERING"
    tree.links.new(sky.outputs["Color"], background.inputs["Color"])
    sun = bpy.data.objects.get(SUN_OBJECT)
    if sun is not None:
        # Two suns would double the daylight; the sky's is the one the clock moves.
        bpy.data.objects.remove(sun, do_unlink=True)
    return True


# The editor places an Infinigen door leaf in each interior doorway as a
# placeholder: scaled unevenly to the opening, its origin nowhere near a
# hinge. The house's author asked us to hang them ourselves, so the bake fits
# each leaf to its doorway: a uniform scale to the draft's width, this tall,
# the origin on the hinge edge at the doorway's lower end, shut along the
# wall and swung open into the second room the draft names. The bake's door
# measure then treats it like an Infinigen house's own leaf, closed angle
# authored. The marker names a fitted leaf so a second bake leaves it alone.
DOOR_HEIGHT_M = 2.1
FITTED_LEAF = "lutopia_fitted_leaf"
# How far a placeholder may sit from the doorway it stands in.
LEAF_MATCH_M = 1.0


def _leaf_bounds(obj) -> tuple[Vector, Vector]:
    """The leaf's own extent, over the vertices its faces use: an Infinigen
    leaf carries loose vertices well outside the panel, and `bound_box`
    counts them."""
    used = {index for polygon in obj.data.polygons for index in polygon.vertices}
    if not used:
        raise ValueError(f"{obj.name}: door leaf has no faces")
    lo = Vector((math.inf, math.inf, math.inf))
    hi = Vector((-math.inf, -math.inf, -math.inf))
    for index in used:
        lo = Vector(map(min, lo, obj.data.vertices[index].co))
        hi = Vector(map(max, hi, obj.data.vertices[index].co))
    return lo, hi


def _fit_door_leaves(draft: dict) -> bool:
    """Hang each interior doorway's leaf on a hinge, once."""
    changed = False
    floor_z = float(draft["floor_plan"]["floor_z"])
    # The front door has no leaf and is measured open; only interior doorways.
    interior = [door for door in draft["floor_plan"]["doors"] if len(door["rooms"]) == 2]
    if not interior:
        return False
    floor_of = dict(floors(draft))
    leaves = [o for o in bpy.data.objects if o.type == "MESH" and is_door(o)]
    for door in interior:
        at = Vector((float(door["at"][0]), float(door["at"][1]), floor_z))
        near = [o for o in leaves if (o.matrix_world.translation - at).length <= LEAF_MATCH_M]
        if not near:
            raise ValueError(
                f"doorway at {tuple(door['at'])} between {door['rooms']} has no door leaf "
                f"within {LEAF_MATCH_M} m"
            )
        leaf = min(near, key=lambda o: ((o.matrix_world.translation - at).length, o.name))
        # Out of the pool either way: a leaf hung on a second bake must not
        # stand in for a neighbouring doorway's missing one.
        leaves.remove(leaf)
        if leaf.get(FITTED_LEAF):
            continue
        unknown = [name for name in door["rooms"] if name not in floor_of]
        if unknown:
            raise ValueError(
                f"doorway at {tuple(door['at'])} names rooms {unknown} the draft does not list"
            )
        if door["axis"] not in (0, 1):
            raise ValueError(
                f"doorway at {tuple(door['at'])} has axis {door['axis']!r}, expected 0 or 1"
            )
        # The leaf's own frame: width along local y with the hinge at +y, the
        # handle at -y, thickness along x, standing on z=0. Put the hinge on the
        # origin, and turn the mesh so that a wall along y takes the same
        # closed and open swings as one along x — the bake's door convention.
        lo, hi = _leaf_bounds(leaf)
        width_units, height_units = hi.y - lo.y, hi.z - lo.z
        if width_units <= 0 or height_units <= 0:
            raise ValueError(f"{leaf.name}: door leaf has no width or height")
        shift = Matrix.Translation((-(lo.x + hi.x) / 2, -hi.y, -lo.z))
        turn = Matrix.Rotation(-math.pi / 2, 4, "Z") if door["axis"] == 0 else Matrix.Identity(4)
        leaf.data.transform(turn @ shift)
        scale = float(door["width"]) / width_units
        leaf.scale = (scale, scale, DOOR_HEIGHT_M / height_units)
        along = 0 if door["axis"] == 1 else 1  # the axis the doorway spans
        hinge = at.copy()
        hinge[along] -= float(door["width"]) / 2
        leaf.location = hinge
        leaf.parent = None
        into, out_of = (floor_of[name] for name in door["rooms"][::-1])
        closed = _swing(leaf, at, into, out_of, shut=True)
        opened = _swing(leaf, at, into, out_of, shut=False)
        leaf["lutopia_closed_angle"] = closed
        leaf.rotation_euler = (0.0, 0.0, opened)
        leaf.hide_render = False
        leaf[FITTED_LEAF] = True
        changed = True
    return changed


def _over_floor(floor, point: Vector) -> bool:
    """Whether a point stands over this room's floor mesh: a ray straight
    down from above it, in the mesh's own frame. The draft's room bounds
    overlap where rooms meet, so the mesh, not the rectangle, decides."""
    into = floor.matrix_world.inverted()
    origin = into @ Vector((point.x, point.y, point.z + 1.0))
    direction = (into.to_3x3() @ Vector((0.0, 0.0, -1.0))).normalized()
    hit, *_ = floor.ray_cast(origin, direction, distance=5.0)
    return hit


def _swing(leaf, doorway: Vector, into, out_of, *, shut: bool) -> float:
    """The z rotation at which the leaf lies across the doorway (shut) or
    stands open over the room it swings into and not over the one it leaves —
    the editor's floor meshes overlap under a doorway. Shut is one of the
    bake's shut swings, open one of its open swings; which of each, the
    geometry decides."""
    candidates = (math.pi / 2, 3 * math.pi / 2) if shut else (0.0, math.pi)

    lo, hi = _leaf_bounds(leaf)

    def far_end(angle: float) -> Vector:
        leaf.rotation_euler = (0.0, 0.0, angle)
        bpy.context.view_layer.update()
        # Over the faces' own box, not `bound_box`: an Infinigen leaf's loose
        # vertices would put the far end somewhere no panel is.
        # The panel's foot, not its top: what floor the far end stands over
        # is asked straight down from there.
        corners = [
            leaf.matrix_world @ Vector((x, y, lo.z)) for x in (lo.x, hi.x) for y in (lo.y, hi.y)
        ]
        return max(corners, key=lambda c: (c - leaf.matrix_world.translation).xy.length)

    def fits(angle: float) -> bool:
        end = far_end(angle)
        hinge = leaf.matrix_world.translation
        if shut:
            return (end - doorway).xy.length < (end - hinge).xy.length
        # Along the open leaf, not only at its tip: an editor floor can stop
        # short of a corner the tip reaches, so the leaf counts as inside the
        # room it swings into when any of its length stands over that floor
        # and none of it over the floor it leaves.
        along = [hinge.lerp(end, t) for t in (0.35, 0.65, 1.0)]
        return any(_over_floor(into, p) for p in along) and not any(
            _over_floor(out_of, p) for p in along
        )

    fitting = [angle for angle in candidates if fits(angle)]
    if len(fitting) != 1:
        raise ValueError(
            f"{leaf.name}: {'shut' if shut else 'open'} swing is not one angle "
            f"({[round(a, 2) for a in fitting]}) at doorway {tuple(doorway.xy)}"
        )
    return fitting[0]


# The editor exports a television's `on` variant as a second model — a
# different set, without the stand, sixteen centimetres low in the Emily
# house — so the bake derives `on` from `off` instead: the same meshes, with
# the screen material swapped. The marker names a derived variant so a second
# bake leaves it alone.
DERIVED_ON = "lutopia_derived_on"
# The screen material's name ends so; what comes before differs between
# exports (`<binding>:screen:off` in Emily's, `television:screen:off` in the
# other nine), so the material is found on the off meshes, not by name.
SCREEN_OFF, SCREEN_ON = ":screen:off", ":screen:on"


def _derive_television_on() -> bool:
    """Every television's `on` variant becomes its `off` variant with the
    screen lit. The editor's own `on` meshes are removed — after every `off`
    has been checked, so a refusal leaves the scene as it was opened."""
    changed = False
    televisions: dict[str, dict[str, list]] = {}
    for obj in bpy.data.objects:
        if str(obj.get("lutopia_visual_kind")) != "television":
            continue
        binding, state = obj.get("lutopia_visual_id"), obj.get("lutopia_visual_state")
        if binding is None or state is None:
            raise ValueError(
                f"{obj.name!r} is tagged as a television but lacks lutopia_visual_id or "
                "lutopia_visual_state"
            )
        televisions.setdefault(str(binding), {}).setdefault(str(state), []).append(obj)
    for binding, group in televisions.items():
        if group.get("on") and all(obj.get(DERIVED_ON) for obj in group["on"]):
            continue
        off = group.get("off")
        if not off:
            raise ValueError(f"television {binding!r} has no off variant to derive on from")
        dark_names = sorted(
            {
                m.name
                for source in off
                for m in source.data.materials
                if m is not None and m.name.endswith(SCREEN_OFF)
            }
        )
        if len(dark_names) != 1:
            raise ValueError(
                f"television {binding!r}'s off variant wears {dark_names or 'no'} "
                f"'{SCREEN_OFF}' material, wanted exactly one"
            )
        dark_name = dark_names[0]
        lit_name = dark_name[: -len(SCREEN_OFF)] + SCREEN_ON
        lit = bpy.data.materials.get(lit_name)
        if lit is None:
            raise ValueError(f"television {binding!r} has no {lit_name!r} material")
        for source in off:
            if not any(m is not None and m.name == dark_name for m in source.data.materials):
                raise ValueError(
                    f"television {binding!r}'s {source.name!r} wears no {dark_name!r} face"
                )
        for stale in group.get("on", ()):
            bpy.data.objects.remove(stale)
        for source in off:
            on = source.copy()
            on.data = source.data.copy()
            # `<binding>:off` becomes `<binding>:on`; a set of several meshes
            # keeps each one's own name, so none is uniquified out of reach.
            on.name = (
                source.name.replace(":off", ":on", 1) if ":off" in source.name else f"{binding}:on"
            )
            on["lutopia_visual_state"] = "on"
            on[DERIVED_ON] = True
            on.hide_render = True
            on.hide_viewport = False
            for index, material in enumerate(on.data.materials):
                if material is not None and material.name == dark_name:
                    on.data.materials[index] = lit
            for collection in source.users_collection:
                collection.objects.link(on)
        changed = True
    return changed


def open_prepared(blend: Path, draft: dict) -> bool:
    """Open the blend for measuring, made the renderer's first: a sky in the
    world, no sun object, every door leaf hung on its hinge, every
    television's `on` derived from its `off`. Saved back only when something
    had to change, so a second bake opens the same bytes. Returns whether it
    saved."""
    bpy.ops.wm.open_mainfile(filepath=str(blend))
    sky = _install_sky()
    doors = _fit_door_leaves(draft)
    televisions = _derive_television_on()
    if sky or doors or televisions:
        # Written as a copy beside the fetched file and renamed over it only
        # once the save succeeded, so a process dying mid-write leaves the
        # verified blend intact. `copy=True` keeps the open session pointed at
        # `blend`, and a fresh target means Blender writes no `.blend1`.
        # Named for this process: the scratch is machine-shared, and two bakes
        # of one house must not write through one staging file.
        staged = blend.with_name(f"{blend.name}.preparing-{os.getpid()}")
        staged.unlink(missing_ok=True)
        saved = bpy.ops.wm.save_as_mainfile(filepath=str(staged), copy=True, compress=True)
        if saved != {"FINISHED"}:
            # The operator can decline without raising; a declined save must
            # not be renamed over the verified blend.
            raise RuntimeError(f"saving the prepared blend to {staged} returned {saved}")
        staged.replace(blend)
    return sky or doors or televisions
