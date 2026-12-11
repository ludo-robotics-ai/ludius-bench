"""The sampled-gesture pose files, and their contract with the vocabulary.

Pure checks over the JSON the bake tool wrote — no Blender. Pose files live at the
top level (auto-bakes) and in one-level subfolders like `mit_manual_capture/`
(human-scrubbed captures, which override a same name); `gesture._pose_files`
resolves that. The rot to guard against: a `Gesture` the renderer cannot pose. A
staged capture with no vocabulary entry yet is fine — it is a candidate, not a
broken gesture — so the check is one-directional (every data-backed gesture has a
file), not equality.
"""

from __future__ import annotations

import json
import math
from typing import get_args

from ludius.scene.vocabulary import Gesture
from ludius.simulator.render.person import gesture


def test_every_data_backed_gesture_has_a_pose_file() -> None:
    members = set(get_args(Gesture))
    hand_authored = set(gesture.GESTURES_POSED)
    data_backed = members - hand_authored
    files = gesture.POSE_GESTURES
    missing = data_backed - files
    assert not missing, f"vocabulary names {missing} with no pose file to render them"
    # A hand-authored gesture must not also have a pose file — two recipes for one
    # name, and which wins would be a silent surprise.
    assert not (hand_authored & files), (
        f"hand-authored gestures shadowed by pose files: {hand_authored & files}"
    )


def test_every_sampled_gesture_arm_is_refused_on_a_carrying_hand() -> None:
    # A sampled pose moves the arms, so it must be in GESTURE_ARMS — otherwise a
    # carried thing and a raised arm would render as one broken limb.
    assert gesture.POSE_GESTURES <= gesture.GESTURE_ARMS


def test_a_pose_file_names_only_upper_body_bones_with_unit_quaternions() -> None:
    for name, path in sorted(gesture._pose_files().items()):
        bones = json.loads(path.read_text())["bones"]
        assert bones, f"{name}: no bones"
        for bone, quat in bones.items():
            assert bone.startswith("Bip01 "), f"{name}: {bone!r} is not a Bip01 bone"
            # Curated to the upper body: never the pelvis or a leg, which stay
            # the render's standing stance.
            assert not any(seg in bone for seg in ("Pelvis", "Thigh", "Calf", "Foot", "Toe")), (
                f"{name}: {bone!r} is a lower-body bone and would break the stance"
            )
            assert len(quat) == 4, f"{name}: {bone} quat is not w,x,y,z"
            assert math.isclose(math.sqrt(sum(c * c for c in quat)), 1.0, abs_tol=1e-3), (
                f"{name}: {bone} quat is not unit-length"
            )


def test_a_pose_records_its_provenance() -> None:
    # The bake is reproducible only if the file says which clip and frame it came
    # from — a pose with no source is a pose nobody can re-bake or audit.
    for name, path in sorted(gesture._pose_files().items()):
        pose = json.loads(path.read_text())
        assert pose.get("source", "").endswith(".fbx"), f"{name}: no source clip recorded"
        assert isinstance(pose.get("frame"), int), f"{name}: no frame recorded"
