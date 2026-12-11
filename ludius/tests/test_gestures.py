"""The eight gesture commands, on `test_walk`'s corridor.

A gesture is a running command that poses the arms (a bow, the waist) for its
span and nothing else: no scene field, no movement, `"success"` every time, and refused while a
hand holds anything.
"""

from __future__ import annotations

from datetime import timedelta

import numpy as np
import pytest
from test_walk import START, sim, world

from ludius import component
from ludius.scene import ThingInScene
from ludius.scene.vocabulary import ROBOT_GESTURES
from ludius.simulator.commands import COMMANDS, GESTURE_SECONDS, Gesture
from ludius.simulator.engine import BadCommand, ResourceHeld
from ludius.simulator.render.robot_poses import (
    ALONGSIDE,
    GESTURES,
    POSES,
    REST,
    ROLL_SIGN,
    arm,
    worn,
)
from ludius.urdf import Urdf

NAMES = ("wave_hands", "explain", "suggest", "cheer", "thank", "thumbs_up", "shrug", "bow")


def test_every_gesture_is_a_command_and_a_pose() -> None:
    assert {name for name, cls in COMMANDS.items() if issubclass(cls, Gesture)} == set(NAMES)
    assert set(GESTURES) == set(NAMES)
    assert set(ROBOT_GESTURES) == set(NAMES)
    for name in NAMES:
        assert name == COMMANDS[name].GESTURE


@pytest.mark.parametrize("name", NAMES)
def test_a_gesture_holds_its_pose_for_five_seconds_and_succeeds(tmp_path, name) -> None:
    s = sim(tmp_path, world(tmp_path, []))
    s.issue(name, {})
    running = s.scene.running[0]
    assert running.gesture == name
    assert s.scene.view().robot_gesture == name
    result = s.advance()
    assert (result.command, result.output) == (name, "success")
    assert (s.scene.at - START).total_seconds() == pytest.approx(GESTURE_SECONDS)
    # The arms come down with the command: nothing about it is in the scene.
    assert s.scene.running == () and s.scene.view().robot_gesture is None
    assert s.scene.robot.joints == ()
    assert (s.scene.robot.place, s.scene.robot.at, s.scene.robot.facing) == (
        "hall",
        "floor-0",
        "floor-1",
    )


def test_a_gesture_holds_the_legs_and_hands_and_frees_the_voice(tmp_path) -> None:
    s = sim(tmp_path, world(tmp_path, []))
    s.issue("cheer", {})
    with pytest.raises(ResourceHeld, match="legs"):
        s.issue("moveto", {"room": "hall"})
    with pytest.raises(ResourceHeld):
        s.issue("shrug", {})
    s.issue("say", {"text": "hooray"})


def test_a_gesture_is_refused_while_a_hand_holds_something(tmp_path) -> None:
    things = {"cup-0": ThingInScene(kind="cup", place=None, at=None)}
    s = sim(tmp_path, world(tmp_path, []), things=things, holding={"right": "cup-0"})
    with pytest.raises(BadCommand, match="put it down first"):
        s.issue("thumbs_up", {})
    assert s.scene.running == ()


def test_a_stopped_gesture_lowers_the_arms_at_once(tmp_path) -> None:
    s = sim(tmp_path, world(tmp_path, []))
    cid = s.issue("wave_hands", {})
    s.issue("stop", {"command_id": cid})
    assert s.advance().output == "success"  # the stop
    cut = s.advance()
    assert (cut.command_id, cut.output) == (cid, "failed")
    assert s.scene.view().robot_gesture is None
    assert (s.scene.at - START) < timedelta(seconds=GESTURE_SECONDS)


G1_URDF = component.ASSETS / "g1" / "urdf" / "g1_29dof_with_hand_rev_1_0.urdf"
# The body's base frame at yaw 0: +X forward, +Y left, +Z up.
FORWARD, LEFT, UP = np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0])


@pytest.fixture(scope="module")
def urdf() -> Urdf:
    # The G1 is fetched, not committed, so a machine without it — CI, a fresh
    # clone — skips the kinematic checks the way `baked` skips a house.
    if not G1_URDF.is_file():
        pytest.skip("the G1 URDF is not fetched on this machine (tools/fetch.py week)")
    return Urdf.load(G1_URDF)


def _unit(v):
    return v / np.linalg.norm(v)


def _thumb_tip_axis(urdf: Urdf, side: str):
    """The distal thumb segment's direction in the thumb_2 link's own frame,
    read with the thumb straight — the base-to-tip vector is not it, since the
    thumb's first joint stands off the palm."""
    straight = {**REST, **{f"{side}_hand_thumb_{i}_joint": 0.0 for i in range(3)}}
    links = urdf.fk(straight)
    along = _unit(
        links[f"{side}_hand_thumb_2_link"][:3, 3] - links[f"{side}_hand_thumb_1_link"][:3, 3]
    )
    return links[f"{side}_hand_thumb_2_link"][:3, :3].T @ along


def hand_directions(urdf: Urdf, joints: dict, side: str) -> tuple:
    """(finger, palm, thumb) unit vectors in the base frame, from the URDF's
    own kinematics: the finger along the index's first segment, the palm the
    way that segment moves when the index curls, the thumb along its last
    segment."""
    full = {**REST, **joints}
    flat = {**full, f"{side}_hand_index_0_joint": 0.0, f"{side}_hand_index_1_joint": 0.0}
    links = urdf.fk(flat)
    i0, i1 = links[f"{side}_hand_index_0_link"][:3, 3], links[f"{side}_hand_index_1_link"][:3, 3]
    finger = _unit(i1 - i0)
    curled = {**flat, f"{side}_hand_index_0_joint": 0.3 if side == "right" else -0.3}
    moved = urdf.fk(curled)[f"{side}_hand_index_1_link"][:3, 3] - i1
    palm = _unit(moved - finger * (moved @ finger))
    posed = urdf.fk(full)
    return finger, palm, posed[f"{side}_hand_thumb_2_link"][:3, :3] @ _thumb_tip_axis(urdf, side)


def test_at_rest_the_palms_face_the_body(urdf) -> None:
    _, palm, _ = hand_directions(urdf, {}, "right")
    assert palm @ LEFT > 0.95
    _, palm, _ = hand_directions(urdf, {}, "left")
    assert palm @ LEFT < -0.95


@pytest.mark.parametrize("side,inward", [("right", LEFT), ("left", -LEFT)])
def test_an_open_hands_thumb_lies_in_the_palm_pointing_to_the_midline(urdf, side, inward) -> None:
    finger, palm, thumb = hand_directions(urdf, GESTURES["wave_hands"], side)
    assert thumb @ inward > 0.8
    assert abs(thumb @ palm) < 0.2
    assert 0.3 < thumb @ finger < 0.7


def test_thank_holds_the_hands_four_centimetres_apart(urdf) -> None:
    links = urdf.fk({**REST, **GESTURES["thank"]})

    def at(name: str):
        return links[name][:3, 3]

    palms = np.linalg.norm(at("right_hand_palm_link") - at("left_hand_palm_link"))
    tips = np.linalg.norm(at("right_hand_index_1_link") - at("left_hand_index_1_link"))
    assert 0.03 < palms < 0.07 and 0.03 < tips < 0.07


@pytest.mark.parametrize(
    "name,side,palm_toward,finger_toward",
    [
        ("wave_hands", "right", FORWARD, UP),
        ("wave_hands", "left", FORWARD, UP),
        ("explain", "right", UP, FORWARD),
        ("explain", "left", UP, FORWARD),
        ("suggest", "right", UP, FORWARD),
        ("cheer", "right", FORWARD, UP),
        ("cheer", "left", FORWARD, UP),
        ("thank", "right", LEFT, UP),
        ("thank", "left", -LEFT, UP),
        ("shrug", "right", UP, _unit(FORWARD - LEFT)),
        ("shrug", "left", UP, _unit(FORWARD + LEFT)),
    ],
)
def test_each_open_hand_shows_what_the_gesture_means(
    urdf, name, side, palm_toward, finger_toward
) -> None:
    finger, palm, _ = hand_directions(urdf, GESTURES[name], side)
    assert palm @ palm_toward > 0.95, f"{name} {side} palm {palm}"
    assert finger @ finger_toward > 0.9, f"{name} {side} finger {finger}"


@pytest.mark.parametrize("side", ["right", "left"])
def test_thumbs_up_puts_the_thumb_on_top_of_a_forward_fist(urdf, side) -> None:
    finger, _, thumb = hand_directions(urdf, GESTURES["thumbs_up"], side)
    assert thumb @ UP > 0.95
    assert finger @ FORWARD > 0.8  # the fist is held a little up, thumb first
    assert GESTURES["thumbs_up"][f"{side}_hand_index_1_joint"] != 0.0


def test_bow_tips_the_head_forward_from_the_waist_and_leaves_the_arms_hanging(urdf) -> None:
    standing = urdf.fk(REST)["head_link"] @ np.array([0, 0, 0.6, 1.0])
    bowed = urdf.fk(worn((), {}, "bow"))["head_link"] @ np.array([0, 0, 0.6, 1.0])
    assert bowed[0] - standing[0] > 0.2  # forward, not back
    assert set(GESTURES["bow"]) == {"waist_pitch_joint"}


def test_the_hanging_arm_in_suggest_wears_the_stance() -> None:
    pose = GESTURES["suggest"]
    assert {k: v for k, v in pose.items() if k.startswith("left")} == {
        k: v for k, v in REST.items() if k.startswith("left")
    }


def test_every_pose_table_is_within_the_robots_limits(urdf) -> None:
    limits = urdf.limits
    tables = {
        **GESTURES,
        **{f"alongside {side}": pose for side, pose in ALONGSIDE.items()},
        **{f"{side} {pose}": arm(side, pose) for side in ROLL_SIGN for pose in POSES},
        "rest": REST,
    }
    for name, pose in tables.items():
        assert set(pose) <= set(limits), name
        for joint, value in pose.items():
            lower, upper = limits[joint]
            assert lower <= value <= upper, f"{name}: {joint}={value}"


def test_the_gestures_are_worn_over_the_stance() -> None:
    for name, pose in GESTURES.items():
        assert worn((), {}, name) == {**REST, **pose}
    assert worn((), {}) == REST


@pytest.mark.parametrize("side", ["right", "left"])
def test_the_free_arm_beside_a_two_handed_offer_is_open_palm_up(urdf, side) -> None:
    finger, palm, _ = hand_directions(urdf, ALONGSIDE[side], side)
    assert palm @ UP > 0.99
    assert finger @ FORWARD > 0.99
    links = urdf.fk({**REST, **ALONGSIDE[side]})
    hand_y = links[f"{side}_hand_palm_link"][1, 3]
    elbow_y = links[f"{side}_elbow_link"][1, 3]
    # Turned in towards the midline, and short of it.
    assert 0.0 < abs(hand_y) < abs(elbow_y) - 0.05
    assert np.sign(hand_y) == np.sign(elbow_y)
