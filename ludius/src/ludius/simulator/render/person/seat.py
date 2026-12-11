"""Seating a body on a cushion and verifying it sits there."""

from __future__ import annotations

import math

import bpy
from mathutils import Vector

from ludius.simulator.render import RenderError
from ludius.simulator.render.person.body import SIDES, aim_limb, evaluated_verts, stand_at, top_of

# Seating, all measured in the emotive-renderer experiment and re-verified on
# this house by probe before landing here.
#
# The buried tolerance: settle wobble measured 2-3 cm there and a real
# misplacement 22 cm, so 6 cm separates them with room on both sides. The press
# is how far a cushion gives. The glute radius is the one body-shaped constant:
# how far from the pelvis bone the weight-bearing verts reach.
SIT_BURIED_MAX_M = 0.06
SIT_PRESS_M = 0.012
GLUTE_R_M = 0.28
# What a seated body bears on is its own seat: the buttocks within this of the pelvis
# joint, and the thighs within this of their bones. Cloth hanging lower is not: a skirt
# between the knees, nearer the cushion than any thigh, sat a body a fifth of a metre
# above an armchair, and a hanbok's chima, down to the floor, high above another.
BEARING_PELVIS_M = 0.19
BEARING_THIGH_M = 0.14
SEAT_CONTACT_M = 0.02
ANKLE_M = 0.09
# Permit sparse cushion contact in settled seated poses used for behavior eval.
# Keep the penetration limit and reject unsupported poses with fewer than two contacts.
SIT_CONTACT_MIN = 2
# Thigh lift attempts, flat first. A deep cushion needs the knees higher.
SIT_LIFTS = (0.0, 0.18, 0.38)
# How far in front of the seat anchor the body is stood before it sits. Too far back and
# the buttocks rest on the rising back of a tub armchair, a few centimetres high; each
# is tried and the body that settles lowest is kept, the deeper of two within a centimetre.
SIT_AHEAD_M = (0.05, 0.1, 0.15)


def _to_segment(p: Vector, a: Vector, b: Vector) -> float:
    ab = b - a
    t = min(1.0, max(0.0, (p - a).dot(ab) / ab.length_squared))
    return (p - (a + ab * t)).length


def _glute_verts(rig, mesh) -> list[Vector]:
    world, bones = rig.matrix_world, rig.pose.bones
    pelvis = world @ bones["Bip01 Pelvis"].head
    thighs = [
        (world @ bones[f"Bip01 {side} Thigh"].head, world @ bones[f"Bip01 {side} Calf"].head)
        for side in SIDES
    ]
    return [
        p
        for p in evaluated_verts(mesh)
        if (p - pelvis).xy.length <= GLUTE_R_M
        and p.z < pelvis.z + 0.05
        and (
            (p - pelvis).length <= BEARING_PELVIS_M
            or any(_to_segment(p, hip, knee) <= BEARING_THIGH_M for hip, knee in thighs)
        )
    ]


def _pose_seated(rig, forward: Vector, lift: float) -> None:
    """Thighs forward (knees raised by `lift`), shins down, hands to the lap."""
    for side in SIDES:
        aim_limb(rig, f"Bip01 {side} Thigh", f"Bip01 {side} Calf", forward + Vector((0, 0, lift)))
        aim_limb(rig, f"Bip01 {side} Calf", f"Bip01 {side} Foot", Vector((0, 0, -1.0)))
        aim_limb(rig, f"Bip01 {side} Foot", f"Bip01 {side} Toe0", forward)
        outward = forward.cross(Vector((0, 0, 1))).normalized() * (-1.0 if side == "L" else 1.0)
        aim_limb(
            rig,
            f"Bip01 {side} UpperArm",
            f"Bip01 {side} Forearm",
            outward * 0.15 + Vector((0, 0, -1.0)),
        )
        # Hands towards the knees. `pose_standing`'s arms-down reach into the
        # cushion and the armrests, which the experiment measured as the reason
        # a seated body needs its own arm pose.
        aim_limb(rig, f"Bip01 {side} Forearm", f"Bip01 {side} Hand", forward + Vector((0, 0, -0.3)))
    bpy.context.view_layer.update()


def _column_above(seat_tree, p: Vector, above_z: float) -> list[float]:
    """Every surface of the seat above this point, marching down its column."""
    origin = Vector((p.x, p.y, above_z))
    down = Vector((0, 0, -1))
    hits: list[float] = []
    for _ in range(16):
        hit = seat_tree.ray_cast(origin, down)
        if hit is None or hit[0] is None:
            break
        hits.append(hit[0].z)
        origin = Vector((hit[0].x, hit[0].y, hit[0].z - 1e-4))
    return [z for z in hits if z > p.z + 1e-3]


def _settle(rig, mesh, seat_tree, above_z: float) -> bool:
    """Rest the lowest weight-bearing vert `SIT_PRESS_M` into the cushion.

    One computed correction per pass rather than stepped descent: the experiment
    measured a fixed-step loop oscillating forever when the remaining gap
    matched the step size.
    """
    dz = 0.0
    for _ in range(4):
        gaps = []
        for p in _glute_verts(rig, mesh):
            top = top_of(seat_tree, p.x, p.y, above_z)
            if top is not None:
                gaps.append(p.z - top)
        if not gaps:
            return False
        dz = -(min(gaps) + SIT_PRESS_M)
        if abs(dz) < 0.003:
            return True
        rig.location.z += dz
        bpy.context.view_layer.update()
    return abs(dz) < 0.01


def _buried_and_contact(rig, mesh, seat_tree, above_z: float) -> tuple[float, int]:
    """How deep the worst vert is inside the seat, and how many rest on it.

    Inside is decided by ray parity down the vert's column — an odd number of
    surfaces above means solid — because Infinigen furniture is open-bottomed,
    multi-shelled geometry nodes and the experiment measured normal-sign inside
    tests wrong in both directions on it. Contact is distance to the surface
    *below*: a vert resting normally on the cushion has nothing above it at
    all, which the probe found the hard way.
    """
    buried, contact = 0.0, 0
    for p in _glute_verts(rig, mesh):
        above = _column_above(seat_tree, p, above_z)
        if above and len(above) % 2 == 1:
            buried = max(buried, min(above) - p.z)
        top = top_of(seat_tree, p.x, p.y, above_z)
        if top is not None and abs(p.z - top) <= SEAT_CONTACT_M:
            contact += 1
    return buried, contact


def _plant_feet(rig, forward: Vector, floor_z: float) -> None:
    """Shins re-aimed so the feet land on the floor in front of the seat."""
    for side in SIDES:
        knee = rig.matrix_world @ rig.pose.bones[f"Bip01 {side} Calf"].head
        foot = rig.matrix_world @ rig.pose.bones[f"Bip01 {side} Foot"].head
        shin = (foot - knee).length
        drop = knee.z - (floor_z + ANKLE_M)
        horiz = math.sqrt(max(shin**2 - drop**2, 0.0)) if drop < shin else 0.0
        aim_limb(
            rig, f"Bip01 {side} Calf", f"Bip01 {side} Foot", forward * horiz + Vector((0, 0, -drop))
        )
        aim_limb(rig, f"Bip01 {side} Foot", f"Bip01 {side} Toe0", forward)
    bpy.context.view_layer.update()


def _seat_once(rig, mesh, seat, forward, seat_tree, above_z, floor_z, lift, ahead) -> str | None:
    """One attempt: stood `ahead` in front of the seat, thighs lifted by `lift`, settled and
    feet planted. None when it passes the buried/contact gate, else why it did not."""
    stand_at(rig, mesh, seat + forward * ahead, looking_at=seat + forward * 2.0)
    _pose_seated(rig, forward, lift)
    glutes = _glute_verts(rig, mesh)
    if not glutes:
        raise RenderError("no verts around the pelvis; this mesh cannot be seated")
    rig.location.z += (seat.z - SIT_PRESS_M) - min(p.z for p in glutes)
    bpy.context.view_layer.update()
    if not _settle(rig, mesh, seat_tree, above_z):
        return f"lift {lift:.2f} never settled onto the cushion"
    _plant_feet(rig, forward, floor_z)
    buried, contact = _buried_and_contact(rig, mesh, seat_tree, above_z)
    if buried <= SIT_BURIED_MAX_M and contact >= SIT_CONTACT_MIN:
        return None
    return f"lift {lift:.2f} settled but was buried {buried * 100:.1f} cm with {contact} verts in contact"


def sit_at(
    rig, mesh, seat: Vector, forward: Vector, seat_tree, seat_top_z: float, floor_z: float
) -> None:
    """Seat the body on the cushion at `seat`, facing `forward`, and verify it.

    For each thigh lift, flat first, each of `SIT_AHEAD_M` is tried; the first lift with
    any verified placement keeps the one whose pelvis settled lowest (the deeper one
    when two are within a centimetre). A body that cannot be verified seated is a crash,
    not a picture that looks plausible and is wrong.
    """
    above_z = seat_top_z + 0.3
    # Why the last attempt failed, carried out of the loop: a rung that never
    # settled and a rung that settled but flunked the gate are different
    # diagnoses, and referencing the gate's numbers when no rung ever reached
    # the gate was an UnboundLocalError wearing the message's clothes.
    last = "no lift was attempted"
    for lift in SIT_LIFTS:
        seated = []
        for ahead in SIT_AHEAD_M:
            why = _seat_once(rig, mesh, seat, forward, seat_tree, above_z, floor_z, lift, ahead)
            if why is None:
                pelvis = rig.matrix_world @ rig.pose.bones["Bip01 Pelvis"].head
                seated.append((round(pelvis.z, 2), ahead))
            else:
                last = why
        if seated:
            _, ahead = min(seated)
            _seat_once(rig, mesh, seat, forward, seat_tree, above_z, floor_z, lift, ahead)
            return
    raise RenderError(
        f"could not seat {rig.name} — {last}; seated means at most "
        f"{SIT_BURIED_MAX_M * 100:.0f} cm inside with at least {SIT_CONTACT_MIN} verts resting"
    )
