"""Drawing a room's state: the tagged variants, the spills and the vacuum.

The house's curtains and televisions are baked as variant meshes — one group
per binding id, tagged `lutopia_visual_id`, `lutopia_visual_kind` and
`lutopia_visual_state` by the house editor — and the renderer shows the one
variant per group that the scene's room state names. Spills and the vacuum
are not in the house: they are the two published room assets, appended once
and moved to wherever the view puts them, like the pickable things.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import bpy
from mathutils import Matrix, Vector

from ludius.house import Devices
from ludius.scene.model import spot_yaw
from ludius.simulator.render import RenderError, things
from ludius.simulator.render.config import FETCH_ASSETS

# What each device kind's variant group must hold: one mesh set per state the
# scene can name, `RoomState.curtains` and `RoomState.tv` respectively.
STATES_OF = {"curtains": ("open", "closed"), "television": ("off", "on")}
# The editor's tag word for each catalogue kind.
TAG_KIND = {"curtains": "curtain", "television": "television"}

# A spill lies this far over the floor, so it never z-fights the boards.
SPILL_LIFT_M = 0.002

# How the material a television's `on` variant paints its screen with is
# named — the part before it differs between exports; the renderer puts a
# picture on it.
SCREEN_ON = ":screen:on"


def tagged_variants() -> dict[str, dict[str, list]]:
    """{binding id: {state: [objects]}} over every tagged object in the open blend."""
    groups: dict[str, dict[str, list]] = {}
    for obj in bpy.data.objects:
        binding = obj.get("lutopia_visual_id")
        if binding is None:
            continue
        state = obj.get("lutopia_visual_state")
        if state is None:
            raise RenderError(f"{obj.name!r} carries lutopia_visual_id but no lutopia_visual_state")
        groups.setdefault(str(binding), {}).setdefault(str(state), []).append(obj)
    return groups


def bind_variants(devices: Devices) -> dict[str, tuple[str, str, dict[str, list]]]:
    """Hold the blend's variant groups to the house's catalogue, both ways.

    Every binding the catalogue names has a complete group in the blend — a
    curtain with no `closed` meshes could never be drawn shut, and the command
    that shuts it would report success over an unchanged picture — and every
    group the blend carries is in the catalogue, or the bake and the blend are
    not the same house. Returns {binding: (kind, room, {state: objects})}.
    """
    groups = tagged_variants()
    bound: dict[str, tuple[str, str, dict[str, list]]] = {}
    for kind, states in STATES_OF.items():
        for binding, room in devices.bindings(kind).items():
            group = groups.pop(binding, None)
            if group is None:
                raise RenderError(
                    f"devices.json names {binding!r} in {room} and the blend has no mesh "
                    f"tagged with it — the house and its catalogue were not baked together"
                )
            missing = sorted(set(states) - set(group))
            if missing:
                raise RenderError(
                    f"{binding!r} has no {missing} variant; the {kind} of {room} could "
                    "not be drawn in every state the scene can name"
                )
            wrong = sorted(
                obj.name
                for meshes in group.values()
                for obj in meshes
                if str(obj.get("lutopia_visual_kind")) != TAG_KIND[kind]
            )
            if wrong:
                raise RenderError(f"{wrong} are tagged {binding!r} but not as a {TAG_KIND[kind]}")
            bound[binding] = (kind, room, group)
    if groups:
        raise RenderError(
            f"the blend carries variant groups {sorted(groups)} that devices.json does "
            "not list — bake the house again"
        )
    return bound


def select_variants(bound: dict[str, tuple[str, str, dict[str, list]]], rooms: dict) -> None:
    """Show, per binding, the variant the room's state names and hide the rest.

    `rooms` is {room: (curtains, tv)} from the view. A room the view carries no
    state for keeps its curtains open and its television off — how a house is
    baked, and what `RoomState` defaults to.
    """
    for binding, (kind, room, group) in bound.items():
        curtains, tv = rooms.get(room, ("open", "off"))
        wanted = curtains if kind == "curtains" else tv
        if wanted is None:
            raise RenderError(
                f"the view says {room} has no {kind}, but devices.json binds "
                f"{binding!r} there — the scene and the catalogue disagree"
            )
        for state, meshes in group.items():
            for obj in meshes:
                # The editor exports the non-default variants disabled in the
                # viewport too; render visibility is the one switch here.
                obj.hide_viewport = False
                obj.hide_render = state != wanted


def frame_for(binding: str, frames: list[Path]) -> Path:
    """Which still this television shows: fixed by the binding id, so a set
    does not change channel between frames of one run."""
    digest = hashlib.sha256(binding.encode()).digest()
    return frames[int.from_bytes(digest[:4], "big") % len(frames)]


def _screen_uvs(obj, material) -> int:
    """Stretch the picture over each screen face: u along the viewer's right,
    v up, 0..1 across the face — the editor's UVs letterbox it. Returns how
    many faces were mapped."""
    mesh = obj.data
    if not mesh.uv_layers:
        mesh.uv_layers.new(name="UVMap")
    uv = mesh.uv_layers.active.data
    # Normals transform by the inverse transpose, so a scaled export still
    # yields the true facing.
    rotation = obj.matrix_world.to_3x3().inverted_safe().transposed()
    mapped = 0
    for polygon in mesh.polygons:
        if mesh.materials[polygon.material_index] != material:
            continue
        normal = (rotation @ polygon.normal).normalized()
        up = Vector((0.0, 0.0, 1.0))
        v_axis = (up - normal * up.dot(normal)).normalized()
        u_axis = up.cross(normal).normalized()
        corners = [
            obj.matrix_world @ mesh.vertices[mesh.loops[i].vertex_index].co
            for i in polygon.loop_indices
        ]
        us = [c.dot(u_axis) for c in corners]
        vs = [c.dot(v_axis) for c in corners]
        u_span, v_span = max(us) - min(us), max(vs) - min(vs)
        if u_span <= 0.0 or v_span <= 0.0:
            raise RenderError(f"a screen face of {obj.name!r} has no width or no height")
        for loop_index, u, v in zip(polygon.loop_indices, us, vs, strict=True):
            uv[loop_index].uv = ((u - min(us)) / u_span, (v - min(vs)) / v_span)
        mapped += 1
    return mapped


def tune_in(bound: dict[str, tuple[str, str, dict[str, list]]], frames: list[Path]) -> None:
    """Put a still on every television's `on` screen, once at start.

    The editor paints the screen with a bare emissive material named after
    the binding; the picture goes into that material's colour and emission, so
    the screen glows with it at the brightness the house chose.
    """
    for binding, (kind, room, group) in bound.items():
        if kind != "television":
            continue
        screens = sorted(
            {
                m.name
                for obj in group["on"]
                for m in obj.data.materials
                if m is not None and m.name.endswith(SCREEN_ON)
            }
        )
        if len(screens) != 1 or not bpy.data.materials[screens[0]].use_nodes:
            raise RenderError(
                f"the television {binding!r} in {room} wears {screens or 'no'} "
                f"'{SCREEN_ON}' material on its on variant, wanted exactly one to show a picture on"
            )
        material = bpy.data.materials[screens[0]]
        nodes, links = material.node_tree.nodes, material.node_tree.links
        principled = [n for n in nodes if n.type == "BSDF_PRINCIPLED"]
        if len(principled) != 1:
            raise RenderError(f"{material.name!r} has {len(principled)} Principled BSDFs, wanted 1")
        frame = frame_for(binding, frames)
        image = bpy.data.images.load(str(frame), check_existing=True)
        texture = nodes.new("ShaderNodeTexImage")
        texture.image = image
        links.new(texture.outputs["Color"], principled[0].inputs["Base Color"])
        links.new(texture.outputs["Color"], principled[0].inputs["Emission Color"])
        faces = sum(_screen_uvs(obj, material) for obj in group["on"])
        if faces == 0:
            raise RenderError(f"no face of {binding!r}'s on variant wears {material.name!r}")


class RoomAssets:
    """The spill and the vacuum, appended once from the published room assets
    and moved to wherever each view puts them; and the television stills."""

    def __init__(self, asset_root: Path) -> None:
        self.folder = asset_root / "room"
        for name in ("spill", "vacuum"):
            if not (self.folder / f"{name}.blend").is_file():
                raise RenderError(f"{self.folder / f'{name}.blend'} is missing — {FETCH_ASSETS}")
        self.frames = sorted((self.folder / "tv").glob("frame-*.png"))
        if not self.frames:
            raise RenderError(f"{self.folder / 'tv'} holds no frame-*.png — {FETCH_ASSETS}")
        self._spill_proto = things.import_thing(self.folder, "spill", "spill-prototype")
        self._spill_proto.hide_render = True
        self._spills: dict[str, object] = {}
        self._vacuum = things.import_thing(self.folder, "vacuum", "vacuum")
        self._vacuum.hide_render = True

    def _spill(self, key: str, liquid: str):
        """One mesh per spilled spot, sharing the prototype's outline and
        wearing the liquid's material."""
        material = bpy.data.materials.get(f"spill-{liquid}")
        if material is None:
            raise RenderError(
                f"the spill asset has no material for {liquid!r} — rebake the room assets"
            )
        obj = self._spills.get(key)
        if obj is None:
            mesh = self._spill_proto.data.copy()
            obj = bpy.data.objects.new(f"spill-{key}", mesh)
            bpy.context.scene.collection.objects.link(obj)
            self._spills[key] = obj
        obj.data.materials.clear()
        obj.data.materials.append(material)
        return obj

    def stage(self, places, rooms: dict, vacuum: tuple[str, str] | None) -> int:
        """Place every spill the view names and the vacuum if one is out; hide
        the rest. `rooms` is {room: ((liquid, anchor), ...)}. Returns how many
        spills are drawn."""
        shown: set[str] = set()
        for room, spills in rooms.items():
            for liquid, anchor in spills:
                key = f"{room}/{anchor}"
                spot = places.room(room).anchor(anchor)
                if spot.kind != "floor":
                    raise RenderError(f"a spill on {key}, which is a {spot.kind} and not floor")
                obj = self._spill(key, liquid)
                obj.matrix_world = Matrix.Translation(
                    Vector(spot.at) + Vector((0.0, 0.0, SPILL_LIFT_M))
                ) @ Matrix.Rotation(spot_yaw(room, anchor), 4, "Z")
                obj.hide_render = False
                shown.add(key)
        for key, obj in self._spills.items():
            if key not in shown:
                obj.hide_render = True
        if vacuum is None:
            self._vacuum.hide_render = True
        else:
            room, anchor = vacuum
            spot = places.room(room).anchor(anchor)
            self._vacuum.matrix_world = Matrix.Translation(Vector(spot.at)) @ Matrix.Rotation(
                spot_yaw(room, anchor), 4, "Z"
            )
            self._vacuum.hide_render = False
        return len(shown)
