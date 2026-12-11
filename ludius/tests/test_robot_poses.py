"""The everyday stance: both arms at the sides, worn beneath everything else.

At URDF zero the G1's forearms stick straight out in front, so a robot drawn
with no joints named walked the house presenting its palms to nobody. The
render's default is now the bake's own hanging arm on both sides; a scene that
names a joint outranks the stance, and a held thing's grip outranks the scene —
the same order `carried`'s two-writers check already assumes.
"""

from __future__ import annotations

from ludius.simulator.render.robot_poses import REST, arm, worn


def test_the_stance_is_the_bakes_hanging_arm_on_both_sides() -> None:
    # Pinned to `arm_down` rather than to numbers: the grip bake verified that
    # carry against every mesh, and a stance that drifted from it would draw a
    # free arm and a holding arm hanging differently in one picture.
    assert {**arm("right", "arm_down"), **arm("left", "arm_down")} == REST


def test_the_stance_names_both_arms_whole_and_nothing_else() -> None:
    # Seven joints a side — shoulder pitch/roll/yaw, elbow, wrist roll/pitch/yaw.
    # Nothing else: legs, waist and fingers stay the URDF's own, so the stance
    # cannot quietly become a full-body pose.
    for side in ("right", "left"):
        assert sum(1 for name in REST if name.startswith(f"{side}_")) == 7
    assert all(name.startswith(("right_", "left_")) for name in REST)


def test_the_arms_hang_beside_the_body_not_inside_it() -> None:
    # Abduction mirrors: the roll axis is +X on both arms, so "away from the
    # body" is opposite signs. Equal signs would fold one arm into the torso.
    right, left = REST["right_shoulder_roll_joint"], REST["left_shoulder_roll_joint"]
    assert right == -left
    assert right != 0.0


def test_unnamed_joints_wear_the_stance() -> None:
    assert worn((), {}) == REST


def test_a_scene_naming_a_joint_outranks_the_stance() -> None:
    joints = worn((("right_elbow_joint", 0.3),), {})
    assert joints["right_elbow_joint"] == 0.3
    assert joints["left_elbow_joint"] == REST["left_elbow_joint"]


def test_a_grips_carry_outranks_the_scene() -> None:
    # `carried` refuses a scene that poses a held arm's own joints, so the two
    # never actually collide — this pins the order that makes that check the
    # only writer that matters.
    joints = worn((("left_elbow_joint", 0.3),), {"left_elbow_joint": 0.2})
    assert joints["left_elbow_joint"] == 0.2
