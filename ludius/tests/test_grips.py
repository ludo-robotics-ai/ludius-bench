"""The grips loader, against tables whose defects are made by hand.

Hermetic like `test_things.py`: a scratch is a `tmp_path`, a publish is a JSON
file, and every refusal the loader promises is provoked here — a table read
without its checks is how a kind that cannot be held reaches its first pickup.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ludius.scene.vocabulary import HANDS
from ludius.things.grips import POSES, Grip, load_grips

IDENTITY = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.1],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
]


def row(kind: str, hand: str, pose: str, **overrides) -> dict:
    made = {
        "object": kind,
        "side": hand,
        "kind": "axis2.0",
        "approach_deg": 30.0,
        "spin_rad": 0.0,
        "palm_from_object": IDENTITY,
        "fingers": {f"{hand}_hand_thumb_0_joint": 0.1, f"{hand}_hand_index_0_joint": 0.4},
        "arm": {
            f"{hand}_shoulder_pitch_joint": 0.2,
            f"{hand}_shoulder_roll_joint": 0.1,
            f"{hand}_shoulder_yaw_joint": 0.0,
            f"{hand}_elbow_joint": 1.1,
            f"{hand}_wrist_roll_joint": 0.0,
            f"{hand}_wrist_pitch_joint": -0.1,
            f"{hand}_wrist_yaw_joint": 0.0,
        },
        "closure": {"thumb": 0.3, "index": 0.4},
        "contacts": 2,
        "pose": pose,
        "upright": True,
    }
    made.update(overrides)
    return made


def publish(scratch: Path, kinds: list[str], rows: list[dict]) -> Path:
    objects = scratch / "grasp" / "objects"
    objects.mkdir(parents=True)
    objects.joinpath("infinigen.json").write_text(
        json.dumps([{"name": k, "dims": [0.1, 0.1, 0.2]} for k in kinds])
    )
    (scratch / "grasp" / "grips.json").write_text(json.dumps(rows))
    return scratch


def full_table(kinds: list[str]) -> list[dict]:
    return [row(k, h, p) for k in kinds for h in HANDS for p in POSES]


def test_a_full_table_loads_keyed_by_kind_hand_and_pose(tmp_path):
    grips = load_grips(publish(tmp_path, ["cup", "pan"], full_table(["cup", "pan"])))
    assert set(grips) == {(k, h, p) for k in ("cup", "pan") for h in HANDS for p in POSES}
    held = grips[("cup", "left", "arm_down")]
    assert isinstance(held, Grip)
    assert held.palm_from_object[1][3] == 0.1
    assert held.fingers == (("left_hand_index_0_joint", 0.4), ("left_hand_thumb_0_joint", 0.1))
    assert len(held.arm) == 7
    assert dict(held.arm)["left_elbow_joint"] == 1.1
    assert dict(held.arm)["left_wrist_pitch_joint"] == -0.1


def test_a_kind_that_cannot_be_held_is_refused_at_load(tmp_path):
    rows = [r for r in full_table(["cup"]) if not (r["side"] == "left" and r["pose"] == "arm_down")]
    with pytest.raises(ValueError, match=r"no hold.*cup.*left.*arm_down"):
        load_grips(publish(tmp_path, ["cup"], rows))


def test_a_missing_table_names_the_fetch(tmp_path):
    (tmp_path / "grasp" / "objects").mkdir(parents=True)
    (tmp_path / "grasp" / "objects" / "infinigen.json").write_text(
        json.dumps([{"name": "cup", "dims": [0.1, 0.1, 0.2]}])
    )
    with pytest.raises(FileNotFoundError, match=r"tools/fetch\.py week"):
        load_grips(tmp_path)


def test_one_hold_written_twice_is_refused(tmp_path):
    rows = [*full_table(["cup"]), row("cup", "right", "arm_down")]
    with pytest.raises(ValueError, match="twice"):
        load_grips(publish(tmp_path, ["cup"], rows))


def test_a_hold_for_an_unpublished_kind_is_refused(tmp_path):
    rows = [*full_table(["cup"]), *(row("ghost", h, p) for h in HANDS for p in POSES)]
    with pytest.raises(ValueError, match="ghost"):
        load_grips(publish(tmp_path, ["cup"], rows))


def test_a_row_missing_fields_names_every_one_it_lost(tmp_path):
    rows = full_table(["cup"])
    del rows[0]["palm_from_object"]
    del rows[0]["arm"]
    with pytest.raises(ValueError, match=r"missing \['palm_from_object', 'arm'\]"):
        load_grips(publish(tmp_path, ["cup"], rows))


def test_fingers_that_are_not_a_mapping_are_refused(tmp_path):
    rows = full_table(["cup"])
    rows[0]["fingers"] = ["right_hand_thumb_0_joint"]
    with pytest.raises(ValueError, match="not a joint-name-to-radians mapping"):
        load_grips(publish(tmp_path, ["cup"], rows))


def test_fingers_on_the_other_arm_are_refused(tmp_path):
    rows = full_table(["cup"])
    rows[0]["fingers"] = {"left_hand_thumb_0_joint": 0.1}
    assert rows[0]["side"] == "right"
    with pytest.raises(ValueError, match="other arm"):
        load_grips(publish(tmp_path, ["cup"], rows))


def test_an_arm_on_the_other_side_is_refused(tmp_path):
    rows = full_table(["cup"])
    rows[0]["arm"] = {k.replace("right_", "left_"): v for k, v in rows[0]["arm"].items()}
    assert rows[0]["side"] == "right"
    with pytest.raises(ValueError, match="other arm"):
        load_grips(publish(tmp_path, ["cup"], rows))


def test_a_joint_named_as_both_finger_and_arm_is_refused(tmp_path):
    rows = full_table(["cup"])
    rows[0]["arm"] = {**rows[0]["arm"], "right_hand_thumb_0_joint": 0.3}
    with pytest.raises(ValueError, match="both finger and arm"):
        load_grips(publish(tmp_path, ["cup"], rows))


def test_a_flattened_transform_is_refused(tmp_path):
    rows = full_table(["cup"])
    rows[0]["palm_from_object"] = [v for r in IDENTITY for v in r]
    with pytest.raises(ValueError, match="list of rows"):
        load_grips(publish(tmp_path, ["cup"], rows))


def test_a_transform_without_its_affine_row_is_refused(tmp_path):
    broken = [list(r) for r in IDENTITY]
    broken[3] = [0.0, 0.1, 0.0, 1.0]
    rows = full_table(["cup"])
    rows[0]["palm_from_object"] = broken
    with pytest.raises(ValueError, match=r"bottom row"):
        load_grips(publish(tmp_path, ["cup"], rows))


def test_an_unknown_hand_or_pose_is_refused(tmp_path):
    rows = [*full_table(["cup"]), row("cup", "right", "handstand")]
    with pytest.raises(ValueError, match="does not know"):
        load_grips(publish(tmp_path, ["cup"], rows))
