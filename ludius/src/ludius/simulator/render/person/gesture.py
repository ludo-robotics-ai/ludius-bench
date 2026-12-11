"""Body-language gestures over the standing pose: hand-authored recipes and
poses sampled from the Rocketbox animation library."""

from __future__ import annotations

import json
import math
from pathlib import Path

import bpy
from mathutils import Quaternion, Vector

from ludius.simulator.render import RenderError
from ludius.simulator.render.person.body import SIDES, aim_limb
from ludius.simulator.render.person.hands import curl_fingers

# --- body-language gestures, over the standing pose -------------------------
# A gesture is posed after `pose_standing`, the way `hold_arm` is: world-space
# aims, so it wears whichever way the body is turned. compose only lets a
# standing body carry one. Recipe weights were reviewed by render at the
# panorama crop the moods were.
#
# Which gestures pose the arms. The render refuses these on a hand that is
# carrying, because `hold_arm` runs after and would overwrite the arm — half a
# crossed-arms reads as a broken body, so it is a loud error, not a silent
# half-pose. `slumped` and `head_tilt` use the spine and head and wear a carry
# fine.
GESTURE_ARMS = frozenset({"arms_crossed", "cold_shiver", "hands_on_hips"})
# The gestures this module has a recipe for — its own list, the way
# `faces.MOOD_CHANNELS` is, not imported from the scene vocabulary. This module
# names nothing from `ludius.scene` on purpose; a gesture added to that
# vocabulary without a recipe here falls to the loud `else` in `apply_gesture`
# instead of being listed as posed.
GESTURES_POSED = ("arms_crossed", "cold_shiver", "hands_on_hips", "slumped", "head_tilt", "bow")
# A greeting bow: the upper body forward from the waist, the head a little further.
BOW_DEG, BOW_HEAD_DEG = 30.0, 10.0

# Gestures sampled from the Microsoft Rocketbox animation library (MIT) — one
# frame of a clip, its upper-body local bone rotations baked to a JSON (see
# gesture_poses/SOURCES.md). Same `Bip01` skeleton as the avatars, so the
# rotations apply with no retargeting. The set is the directory: a pose is
# available exactly when its file is, and vocabulary.Gesture must list the union
# of these and GESTURES_POSED (a test holds the two in sync). These move the
# arms, so they join GESTURE_ARMS and are refused on a carrying hand.
GESTURE_POSES_DIR = Path(__file__).parents[1] / "gesture_poses"
_POSE_CACHE: dict[str, dict[str, list[float]]] = {}


def _pose_files() -> dict[str, Path]:
    """Every sampled pose by name — the top-level auto-bakes, then any one-level
    subfolder (e.g. `mit_manual_capture/`) OVERRIDING a same-named auto-bake. A
    frame a human scrubbed to and saved supersedes the heuristic pick, without
    the auto-bake having to be deleted first."""
    files = {p.stem: p for p in sorted(GESTURE_POSES_DIR.glob("*.json"))}
    for p in sorted(GESTURE_POSES_DIR.glob("*/*.json")):
        files[p.stem] = p
    return files


POSE_GESTURES = frozenset(_pose_files())
GESTURE_ARMS = GESTURE_ARMS | POSE_GESTURES


def _load_pose(name: str) -> dict[str, list[float]]:
    """The baked local rotations for a sampled gesture, read once and kept."""
    if name not in _POSE_CACHE:
        _POSE_CACHE[name] = json.loads(_pose_files()[name].read_text())["bones"]
    return _POSE_CACHE[name]


def apply_pose(rig, pose: dict[str, list[float]]) -> None:
    """Lay a sampled pose over the standing body: write each bone's local
    rotation. Only the upper body is in a pose (the bake curates arms, hands,
    spine, neck, head), so the legs keep `pose_standing`'s stance. Bones the clip
    named but this rig lacks — a few Biped helper bones — are skipped."""
    for bone, quat in pose.items():
        pb = rig.pose.bones.get(bone)
        if pb is None:
            continue
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = Quaternion(quat)


def _rotate_bone_world(rig, bone: str, axis_world: Vector, degrees: float) -> None:
    """Roll a posed bone about a world axis — a tilt an aim cannot make, since a
    head has no child bone to point at. The axis is carried into the bone's own
    basis the way `aim_limb` carries its direction, so it composes onto the
    pose already there rather than replacing it."""
    pb = rig.pose.bones.get(bone)
    if pb is None:
        raise RenderError(f"no bone {bone!r}")
    bpy.context.view_layer.update()
    basis = pb.matrix.to_3x3()
    local = (rig.matrix_world.inverted().to_3x3() @ axis_world).normalized()
    axis = (basis.inverted() @ local).normalized()
    if pb.rotation_mode != "QUATERNION":
        pb.rotation_mode = "QUATERNION"
    pb.rotation_quaternion = pb.rotation_quaternion @ Quaternion(axis, math.radians(degrees))
    bpy.context.view_layer.update()


def _cross_arms(rig, forward: Vector, hug: bool) -> None:
    """Both forearms folded across the chest. Crossed arms stack — one forearm
    rides over the other — so the two sides are staggered in height and depth
    rather than colliding at the midline; pressed back toward the chest, not out
    in front, which otherwise reads as a shrug. `hug` instead climbs the hands
    to the opposite shoulders and opens them to wrap."""
    up = Vector((0, 0, 1))
    for side in SIDES:
        inward = up.cross(forward).normalized() * (1.0 if side == "R" else -1.0)
        if hug:
            # A cold self-embrace: both forearms come ACROSS and clearly in
            # FRONT of the chest, each hand to the opposite upper arm, hands
            # closed on it. The strong forward component on the forearm is what
            # keeps both hands in front — without it one arm's shortest swing
            # takes it behind the back instead of across the chest.
            aim_limb(
                rig,
                f"Bip01 {side} UpperArm",
                f"Bip01 {side} Forearm",
                forward * 0.30 + inward * 0.12 + Vector((0, 0, -0.90)),
            )
            aim_limb(
                rig,
                f"Bip01 {side} Forearm",
                f"Bip01 {side} Hand",
                forward * 0.45 + inward * 0.78 + Vector((0, 0, 0.30)),
            )
            curl_fingers(rig, side, closed=True)
        else:
            # A true cross: each hand travels PAST the midline to the opposite
            # upper arm, and the two forearms sit at different heights and
            # depths so one lies over the other instead of meeting hand-to-hand.
            # Left rides on top (higher, forward, reaching further); right tucks
            # under (lower, back). Lifted to mid-chest, not down at the belly,
            # which is what separates crossed arms from hands clasped in front.
            top = side == "L"
            aim_limb(
                rig,
                f"Bip01 {side} UpperArm",
                f"Bip01 {side} Forearm",
                forward * 0.30 + inward * 0.10 + Vector((0, 0, -0.92)),
            )
            aim_limb(
                rig,
                f"Bip01 {side} Forearm",
                f"Bip01 {side} Hand",
                inward * (1.05 if top else 0.95)
                + forward * (0.12 if top else -0.12)
                + Vector((0, 0, 0.22 if top else 0.04)),
            )
            curl_fingers(rig, side, closed=True)


def _hands_on_hips(rig, forward: Vector) -> None:
    """Elbows winged out to the sides and slightly back, hands to the waist."""
    up = Vector((0, 0, 1))
    for side in SIDES:
        outward = up.cross(forward).normalized() * (-1.0 if side == "R" else 1.0)
        aim_limb(
            rig,
            f"Bip01 {side} UpperArm",
            f"Bip01 {side} Forearm",
            outward * 0.75 + forward * -0.25 + Vector((0, 0, -0.55)),
        )
        aim_limb(
            rig,
            f"Bip01 {side} Forearm",
            f"Bip01 {side} Hand",
            forward * 0.35 - outward * 0.55 + Vector((0, 0, -0.75)),
        )
        curl_fingers(rig, side, closed=True)


def _slump(rig, forward: Vector) -> None:
    """Round the upper spine forward and drop the head — the whole body sags a
    little toward the floor in front of it. Arms hang from `pose_standing`."""
    aim_limb(rig, "Bip01 Spine1", "Bip01 Spine2", forward * 0.30 + Vector((0, 0, 0.95)))
    aim_limb(rig, "Bip01 Spine2", "Bip01 Neck", forward * 0.45 + Vector((0, 0, 0.89)))
    aim_limb(rig, "Bip01 Neck", "Bip01 Head", forward * 0.55 + Vector((0, 0, 0.55)))


def _bow(rig, forward: Vector) -> None:
    """Bend forward `BOW_DEG` at the waist, the head `BOW_HEAD_DEG` more; the arms hang
    from `pose_standing` and go down with the chest."""
    across = Vector((0.0, 0.0, 1.0)).cross(forward).normalized()
    _rotate_bone_world(rig, "Bip01 Spine", across, BOW_DEG)
    _rotate_bone_world(rig, "Bip01 Head", across, BOW_HEAD_DEG)


def apply_gesture(rig, gesture: str, forward: Vector) -> None:
    """Pose one body-language gesture over the standing pose. Runs after
    `pose_standing`; the caller refuses an arm gesture on a carrying hand.

    A sampled gesture (one with a baked pose file) is applied from its rotations;
    the rest are the hand-authored recipes. `forward` is unused by a sampled
    pose — its rotations are local to the body, so they wear whichever way it is
    turned without being re-aimed."""
    if gesture in POSE_GESTURES:
        apply_pose(rig, _load_pose(gesture))
        bpy.context.view_layer.update()
        return
    if gesture == "arms_crossed":
        _cross_arms(rig, forward, hug=False)
    elif gesture == "cold_shiver":
        _cross_arms(rig, forward, hug=True)
    elif gesture == "hands_on_hips":
        _hands_on_hips(rig, forward)
    elif gesture == "slumped":
        _slump(rig, forward)
    elif gesture == "head_tilt":
        _rotate_bone_world(rig, "Bip01 Head", forward, 18.0)
    elif gesture == "bow":
        _bow(rig, forward)
    else:
        raise RenderError(
            f"gesture {gesture!r} is not posed; have {list(GESTURES_POSED) + sorted(POSE_GESTURES)}"
        )
    bpy.context.view_layer.update()
