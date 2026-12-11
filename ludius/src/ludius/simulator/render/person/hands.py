"""The hands: the finger curl, the arm that holds a thing, and where a held
thing anchors in the fist."""

from __future__ import annotations

import math

import bpy
from mathutils import Quaternion, Vector

from ludius.simulator.render import RenderError
from ludius.simulator.render.person.body import aim_limb

# Biped finger bones, three segments each. `Finger0` is the thumb; fingers
# curl about their local Z — the other axes hyperextend or wave sideways,
# which the holding-things prototype measured by render.
FINGERS = {
    "thumb": ("Finger0", "Finger01", "Finger02"),
    "index": ("Finger1", "Finger11", "Finger12"),
    "middle": ("Finger2", "Finger21", "Finger22"),
    "ring": ("Finger3", "Finger31", "Finger32"),
    "pinky": ("Finger4", "Finger41", "Finger42"),
}

# One grip for every kind, reviewed against all nineteen: fingers part enough
# for a can, thumb barely opposed. Degrees per segment, proximal first.
GRIP_CURL = {
    "thumb": (12.0, 18.0, 15.0),
    "index": (42.0, 48.0, 25.0),
    "middle": (42.0, 48.0, 25.0),
    "ring": (42.0, 48.0, 25.0),
    "pinky": (42.0, 48.0, 25.0),
}


def curl_fingers(rig, side: str, closed: bool) -> None:
    """Curl one hand into the grip, or open it flat again.

    Set absolutely, not composed: the stage re-poses bodies every view, and a
    hand that stays curled after its thing was handed away is a fist the scene
    never asked for.
    """
    for finger, segments in FINGERS.items():
        for segment, degrees in zip(segments, GRIP_CURL[finger], strict=True):
            pb = rig.pose.bones.get(f"Bip01 {side} {segment}")
            if pb is None:
                raise RenderError(f"no finger bone {side} {segment!r} on this rig")
            if pb.rotation_mode != "QUATERNION":
                pb.rotation_mode = "QUATERNION"
            pb.rotation_quaternion = Quaternion(
                Vector((0, 0, 1)), math.radians(degrees if closed else 0.0)
            )
    bpy.context.view_layer.update()


def hold_arm(rig, side: str, forward: Vector) -> None:
    """One arm into the reviewed holding pose: elbow bent, forearm up-forward
    and drifting across the body, fingers in the grip. Runs after the posture
    pose and overwrites that arm — a standing or seated body wears it the
    same, because the aims are world directions. The inward drift is what
    keeps the arm readable face-on: aimed dead ahead, the forearm foreshortens
    into the thing it holds and reads as missing from the robot's camera."""
    inward = Vector((0, 0, 1)).cross(forward).normalized() * (1.0 if side == "R" else -1.0)
    aim_limb(
        rig,
        f"Bip01 {side} UpperArm",
        f"Bip01 {side} Forearm",
        forward * 0.35 + Vector((0, 0, -0.95)),
    )
    aim_limb(
        rig,
        f"Bip01 {side} Forearm",
        f"Bip01 {side} Hand",
        forward * 0.7 + inward * 0.35 + Vector((0, 0, 0.3)),
    )
    curl_fingers(rig, side, closed=True)


def grip_frame(rig, side: str) -> tuple[Vector, Vector]:
    """Where a held thing anchors on the posed hand: the grip point between
    the middle finger's and the thumb's middle segments — the fist's centre,
    which is what every reviewed placement was tuned against — and the
    horizontal direction out of the palm. Read off the posed bones, so it
    follows the body anywhere."""
    mw = rig.matrix_world
    for name in (f"Bip01 {side} Finger21", f"Bip01 {side} Finger01", f"Bip01 {side} Hand"):
        if rig.pose.bones.get(name) is None:
            raise RenderError(f"no bone {name!r}; this rig cannot place a grip")
    middle_mid = mw @ rig.pose.bones[f"Bip01 {side} Finger21"].head
    thumb_mid = mw @ rig.pose.bones[f"Bip01 {side} Finger01"].head
    grip = middle_mid.lerp(thumb_mid, 0.5)
    hand = rig.pose.bones[f"Bip01 {side} Hand"]
    hand_mid = (mw @ hand.head).lerp(mw @ hand.tail, 0.5)
    out = grip - hand_mid
    out.z = 0.0
    if out.length < 1e-6:
        raise RenderError(
            f"the {side} palm points straight up or down; no out direction to place by"
        )
    return grip, out.normalized()


def reach_grip(rig, side: str, target: Vector) -> None:
    """Aim a bent arm so its posed grip reaches a world-space contact."""
    for _ in range(20):
        mw = rig.matrix_world
        shoulder = mw @ rig.pose.bones[f"Bip01 {side} UpperArm"].head
        elbow = mw @ rig.pose.bones[f"Bip01 {side} Forearm"].head
        wrist = mw @ rig.pose.bones[f"Bip01 {side} Hand"].head
        grip, _ = grip_frame(rig, side)
        if (grip - target).length < 0.003:
            return
        wanted = target - (grip - wrist)
        delta = wanted - shoulder
        distance = delta.length
        upper, lower = (elbow - shoulder).length, (wrist - elbow).length
        if not abs(upper - lower) < distance < upper + lower:
            raise ValueError(f"{side} grip target is outside the arm's reach")
        direction = delta.normalized()
        down = Vector((0, 0, -1))
        bend = down - direction * down.dot(direction)
        if bend.length < 1e-6:
            raise ValueError("Two-hand carry requires a nonvertical arm target")
        along = (upper * upper - lower * lower + distance * distance) / (2 * distance)
        across = math.sqrt(max(0.0, upper * upper - along * along))
        wanted_elbow = shoulder + direction * along + bend.normalized() * across
        aim_limb(rig, f"Bip01 {side} UpperArm", f"Bip01 {side} Forearm", wanted_elbow - shoulder)
        elbow = rig.matrix_world @ rig.pose.bones[f"Bip01 {side} Forearm"].head
        aim_limb(rig, f"Bip01 {side} Forearm", f"Bip01 {side} Hand", wanted - elbow)
    raise ValueError(f"{side} grip did not reach the two-hand contact")
