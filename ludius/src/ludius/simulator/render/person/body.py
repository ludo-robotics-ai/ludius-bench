"""The body: loading a Rocketbox avatar, which way it faces, aiming a limb,
standing it on the floor, and reading its posed surface."""

from __future__ import annotations

import math
from pathlib import Path

import bpy
from mathutils import Vector

from ludius.people.avatars import avatar_category, avatar_fbx
from ludius.simulator.render import RenderError

# Rocketbox rigs are 3ds Max Biped. The bone head-to-tail axis does not follow
# the limb, so every aim here works off head-to-head vectors between bones.
SIDES = ("L", "R")
CHILD_HEIGHT_RANGE_M = (0.8, 1.6)
ADULT_HEIGHT_RANGE_M = (1.5, 2.0)


def _world_bbox(obj) -> tuple[Vector, Vector]:
    corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    return (
        Vector((min(c.x for c in corners), min(c.y for c in corners), min(c.z for c in corners))),
        Vector((max(c.x for c in corners), max(c.y for c in corners), max(c.z for c in corners))),
    )


def _evaluated_bbox(obj) -> tuple[Vector, Vector]:
    """The bbox after the armature modifier. `bound_box` is the undeformed one."""
    dg = bpy.context.evaluated_depsgraph_get()
    ev = obj.evaluated_get(dg)
    me = ev.to_mesh()
    pts = [ev.matrix_world @ v.co for v in me.vertices]
    ev.to_mesh_clear()
    return (
        Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts))),
        Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts))),
    )


def _relink_textures(images, tex_dir: Path, prefix: str) -> None:
    """The FBX carries Windows authoring paths. Re-point them by filename.

    Only the images this import brought in. Scanning the whole file would blame
    the avatar being loaded for a broken path belonging to the house, or to an
    avatar loaded before it.
    """
    broken = []
    for img in images:
        stem = img.filepath.replace("\\", "/").rsplit("/", 1)[-1]
        if not stem or img.packed_file is not None:
            continue
        if Path(bpy.path.abspath(img.filepath)).is_file():
            continue
        candidate = tex_dir / stem
        if candidate.is_file():
            img.filepath = str(candidate)
            img.reload()
        else:
            broken.append(stem)
    if broken:
        raise RenderError(f"{prefix}: textures not found in {tex_dir}: {broken}")


def _wire_opacity_alpha(mesh) -> None:
    """Eyelash and hair cards need Alpha wired, or the card renders as a slab."""
    for slot in mesh.material_slots:
        mat = slot.material
        if mat is None or "opacity" not in mat.name.lower() or not mat.use_nodes:
            continue
        bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf is None:
            raise RenderError(f"{mat.name} has no Principled BSDF")
        base = bsdf.inputs["Base Color"]
        if not base.is_linked:
            raise RenderError(f"{mat.name} has no Base Color texture to take alpha from")
        feeder = base.links[0].from_node
        if "Alpha" not in feeder.outputs:
            # A raw KeyError out of Blender's node API would be the one failure
            # here that does not say which material or why.
            raise RenderError(
                f"{mat.name} takes its Base Color from a {feeder.type} node, which has no "
                "Alpha to wire — an opacity card needs an image texture"
            )
        if not bsdf.inputs["Alpha"].is_linked:
            mat.node_tree.links.new(feeder.outputs["Alpha"], bsdf.inputs["Alpha"])
        if bpy.app.version < (4, 3, 0):
            mat.blend_method = "HASHED"
        else:
            mat.surface_render_method = "DITHERED"


def import_avatar(asset_root: Path, asset: str, prefix: str):
    """Load one Rocketbox body and check it arrived in metres, feet on zero."""
    # Asset resolution is shared with library callers, so its descriptive
    # exceptions propagate here too; do not convert them to process termination.
    fbx = avatar_fbx(asset_root, asset)
    tex_dir = fbx.parent.parent / "Textures"
    if not tex_dir.is_dir():
        raise RenderError(f"no Textures beside {fbx}")

    before = set(bpy.data.objects)
    images_before = set(bpy.data.images)
    bpy.ops.import_scene.fbx(filepath=str(fbx))
    new = [o for o in bpy.data.objects if o not in before]
    new_images = [i for i in bpy.data.images if i not in images_before]
    rigs = [o for o in new if o.type == "ARMATURE"]
    meshes = [o for o in new if o.type == "MESH"]
    if len(rigs) != 1 or len(meshes) != 1:
        raise RenderError(
            f"{fbx.name}: {len(rigs)} armatures / {len(meshes)} meshes, wanted 1 each"
        )
    rig, mesh = rigs[0], meshes[0]
    rig.name, mesh.name = f"{prefix}_rig", f"{prefix}_mesh"

    # The FBX ships an animation that keyframes placement, pose and shape keys.
    # Left in, frame evaluation puts everything back at the origin in a T-pose.
    rig.animation_data_clear()
    mesh.animation_data_clear()
    if mesh.data.shape_keys is not None:
        mesh.data.shape_keys.animation_data_clear()

    lo, hi = _world_bbox(mesh)
    height = hi.z - lo.z
    # Category lookup is constant-time against the same pinned resolver table.
    min_height, max_height = (
        CHILD_HEIGHT_RANGE_M if avatar_category(asset) == "Children" else ADULT_HEIGHT_RANGE_M
    )
    if not (min_height <= height <= max_height):
        raise RenderError(f"{prefix} is {height:.3f} m tall — units are wrong")
    if abs(lo.z) > 0.02:
        raise RenderError(f"{prefix} soles sit at z={lo.z:.3f}, not 0")

    _relink_textures(new_images, tex_dir, prefix)
    _wire_opacity_alpha(mesh)
    return rig, mesh


def facing_of(rig) -> Vector:
    """Which way the body points, from the ankle-to-toe vector."""
    mw = rig.matrix_world
    d = (mw @ rig.pose.bones["Bip01 L Toe0"].head) - (mw @ rig.pose.bones["Bip01 L Foot"].head)
    d.z = 0
    if d.length < 1e-6:
        raise RenderError(
            "foot and toe are vertically aligned; cannot tell which way this body faces"
        )
    return d.normalized()


def face_towards(rig, target: Vector) -> None:
    if rig.rotation_mode != "XYZ":
        raise RenderError(f"rotation_mode is {rig.rotation_mode}, wanted XYZ")
    current = facing_of(rig)
    wanted = Vector((target.x, target.y, 0.0))
    if wanted.length < 1e-6:
        return
    wanted.normalize()
    rig.rotation_euler.rotate_axis("Z", math.atan2(current.cross(wanted).z, current.dot(wanted)))
    bpy.context.view_layer.update()


def aim_limb(rig, bone: str, child: str, direction: Vector) -> None:
    """Point the bone-head-to-child-head vector along `direction` in world space.

    Written to `rotation_quaternion` rather than `pose_bone.matrix`: the matrix
    setter does not invert back to a basis correctly in background bpy, and the
    pose is gone after a save.
    """
    pb, cpb = rig.pose.bones.get(bone), rig.pose.bones.get(child)
    if pb is None or cpb is None:
        raise RenderError(f"no bone {bone!r} or {child!r}")
    bpy.context.view_layer.update()
    basis = pb.matrix.to_3x3()
    current = cpb.head - pb.head
    wanted = (rig.matrix_world.inverted().to_3x3() @ direction).normalized()
    a = (basis.inverted() @ current).normalized()
    b = (basis.inverted() @ wanted).normalized()
    if pb.rotation_mode != "QUATERNION":
        pb.rotation_mode = "QUATERNION"
    pb.rotation_quaternion = pb.rotation_quaternion @ a.rotation_difference(b)
    bpy.context.view_layer.update()


def pose_standing(rig, out: float = 0.25) -> None:
    """Arms down and slightly away from the body. The T-pose is not a posture."""
    forward = facing_of(rig)
    for side in SIDES:
        outward = forward.cross(Vector((0, 0, 1))).normalized() * (-1.0 if side == "L" else 1.0)
        aim_limb(
            rig,
            f"Bip01 {side} UpperArm",
            f"Bip01 {side} Forearm",
            outward * out + Vector((0, 0, -1)),
        )
        aim_limb(
            rig,
            f"Bip01 {side} Forearm",
            f"Bip01 {side} Hand",
            outward * out * 0.5 + Vector((0, 0, -1)),
        )
    bpy.context.view_layer.update()


def stand_at(rig, mesh, spot: Vector, looking_at: Vector | None = None) -> None:
    """Put the body on the floor at `spot`, feet touching, optionally turned."""
    rig.location = spot
    bpy.context.view_layer.update()
    if looking_at is not None:
        face_towards(rig, looking_at - spot)
    lo, _ = _evaluated_bbox(mesh)
    rig.location.z += spot.z - lo.z
    bpy.context.view_layer.update()


def evaluated_verts(mesh):
    dg = bpy.context.evaluated_depsgraph_get()
    ev = mesh.evaluated_get(dg)
    me = ev.to_mesh()
    mw = ev.matrix_world
    verts = [mw @ v.co for v in me.vertices]
    ev.to_mesh_clear()
    return verts


def top_of(seat_tree, x: float, y: float, above_z: float) -> float | None:
    hit = seat_tree.ray_cast(Vector((x, y, above_z)), Vector((0, 0, -1)))
    return None if hit is None or hit[0] is None else hit[0].z
