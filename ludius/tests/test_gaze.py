"""Turning a gaze angle into ARKit eye channels — the pure halves of lookat."""

from __future__ import annotations

import bpy  # noqa: F401  # mathutils is only importable once bpy has loaded
import pytest
from mathutils import Vector

from ludius.house.body import PERSON_HEIGHT_M, SEATED_FACE_RISE_M
from ludius.house.places import Anchor, Places, Room
from ludius.scene import RenderView
from ludius.simulator.render.faces import EYE_MAX_DEG, gaze_channels


def test_a_straight_gaze_moves_nothing() -> None:
    assert gaze_channels(0.0, 0.0) == {}


def test_looking_left_turns_the_left_eye_out_and_the_right_eye_in() -> None:
    channels = gaze_channels(EYE_MAX_DEG / 2, 0.0)
    assert channels == {"eyeLookOutLeft": 0.5, "eyeLookInRight": 0.5}


def test_looking_right_mirrors_it() -> None:
    channels = gaze_channels(-EYE_MAX_DEG / 2, 0.0)
    assert channels == {"eyeLookOutRight": 0.5, "eyeLookInLeft": 0.5}


def test_up_and_down_move_both_eyes_together() -> None:
    assert gaze_channels(0.0, EYE_MAX_DEG) == {"eyeLookUpLeft": 1.0, "eyeLookUpRight": 1.0}
    down = gaze_channels(0.0, -EYE_MAX_DEG / 4)
    assert down == {"eyeLookDownLeft": 0.25, "eyeLookDownRight": 0.25}


def test_the_eyes_stop_at_their_sockets() -> None:
    # A target behind the head clamps to full deflection rather than asking a
    # shape key for more than one.
    channels = gaze_channels(170.0, -80.0)
    assert channels["eyeLookOutLeft"] == 1.0
    assert channels["eyeLookDownLeft"] == 1.0
    assert all(0.0 <= w <= 1.0 for w in channels.values())


def test_a_diagonal_gaze_is_both_at_once() -> None:
    channels = gaze_channels(EYE_MAX_DEG, EYE_MAX_DEG / 2)
    assert channels == pytest.approx(
        {
            "eyeLookOutLeft": 1.0,
            "eyeLookInRight": 1.0,
            "eyeLookUpLeft": 0.5,
            "eyeLookUpRight": 0.5,
        }
    )


# -- where the gaze lands, room by room ---------------------------------------------


def _view(**over) -> RenderView:
    base = dict(
        house_key="k",
        hour=8,
        robot_place="hall",
        robot_at="floor-0",
        robot_facing="floor-1",
        robot_body="unitree_g1_29dof",
        robot_joints=(),
        people=(
            (
                "emily",
                "Female_Adult_01",
                "hall",
                "floor-1",
                "standing",
                "neutral",
                "robot",
                None,
                None,
            ),
            ("tom", "Male_Adult_01", "den", "seat-0", "sitting", "neutral", None, None, None),
        ),
        things=(
            (
                "cup-0",
                "cup",
                "den",
                "surface-0",
            ),
        ),
    )
    return RenderView(**{**base, **over})


def _places() -> Places:
    return Places(
        house_key="k",
        rooms=(
            Room(
                name="hall",
                floor_area_m2=9.0,
                anchors=(
                    Anchor(name="floor-0", kind="floor", at=(0.0, 0.0, 0.0), clear_m=0.9),
                    Anchor(name="floor-1", kind="floor", at=(1.0, 0.0, 0.0), clear_m=0.9),
                ),
            ),
            Room(
                name="den",
                floor_area_m2=9.0,
                anchors=(
                    Anchor(
                        name="seat-0",
                        kind="seat",
                        at=(5.0, 0.0, 0.45),
                        clear_m=0.5,
                        facing=(0.0, 1.0),
                        source="SofaFactory(1).spawn_asset(1)",
                    ),
                    Anchor(
                        name="surface-0",
                        kind="surface",
                        at=(5.5, 0.5, 0.8),
                        clear_m=0.2,
                        source="SimpleDeskFactory(1).spawn_asset(1)",
                    ),
                ),
            ),
        ),
    )


def test_the_gaze_holds_only_inside_the_gazers_room() -> None:
    from ludius.simulator.render.equirect import gaze_point

    eye = Vector((0.5, 0.5, 1.6))
    view, places = _view(), _places()
    # Same room: the robot's camera is the target.
    assert gaze_point("robot", "hall", view, eye, places) == eye
    # Another room: eyes do not track through a wall — resting gaze.
    assert gaze_point("robot", "den", view, eye, places) is None
    assert gaze_point("tom", "hall", view, eye, places) is None
    assert gaze_point("cup-0", "hall", view, eye, places) is None
    assert gaze_point(None, "hall", view, eye, places) is None


def test_a_face_is_at_standing_or_seated_height() -> None:
    from ludius.simulator.render.equirect import gaze_point

    eye = Vector((0.5, 0.5, 1.6))
    view, places = _view(), _places()
    standing = gaze_point("emily", "hall", view, eye, places)
    assert standing is not None and standing.z == pytest.approx(PERSON_HEIGHT_M)
    seated = gaze_point("tom", "den", view, eye, places)
    assert seated is not None and seated.z == pytest.approx(0.45 + SEATED_FACE_RISE_M)
    thing = gaze_point("cup-0", "den", view, eye, places)
    assert thing is not None and thing.z == pytest.approx(0.8)


def test_a_wheelchair_face_is_the_seat_plus_a_seated_rise_over_the_floor() -> None:
    from ludius.people import wheelchair
    from ludius.simulator.render.equirect import gaze_point

    eye = Vector((0.5, 0.5, 1.6))
    rolled = (
        ("emily", "Female_Adult_01", "hall", "floor-1", "wheelchair", "neutral", None, None, None),
    )
    face = gaze_point("emily", "hall", _view(people=rolled), eye, _places())
    assert face is not None and face.z == pytest.approx(wheelchair.SEAT[2] + SEATED_FACE_RISE_M)


def test_a_target_who_left_the_house_is_a_resting_gaze() -> None:
    from ludius.simulator.render.equirect import gaze_point

    view = _view(
        people=(
            (
                "emily",
                "Female_Adult_01",
                "hall",
                "floor-1",
                "standing",
                "neutral",
                "tom",
                None,
                None,
            ),
        )
    )
    assert gaze_point("tom", "hall", view, Vector((0, 0, 1.6)), _places()) is None


# -- which way the body turns, room by room -----------------------------------


def test_a_body_faces_the_robot_by_default_and_when_named() -> None:
    from ludius.simulator.render.equirect import body_facing_point

    view, eye, places = _view(), Vector((0, 0, 1.6)), _places()
    spot = Vector((1.0, 0.0, 0.0))  # emily on hall/floor-1
    assert body_facing_point(None, "hall", spot, view, eye, places) == eye
    assert body_facing_point("robot", "hall", spot, view, eye, places) == eye


def test_a_body_in_another_room_keeps_its_orientation() -> None:
    from ludius.simulator.render.equirect import body_facing_point

    view, eye, places = _view(), Vector((0, 0, 1.6)), _places()
    # tom is in the den, not the robot's hall: nothing to stage, whatever facing says.
    assert body_facing_point("robot", "den", Vector((5.0, 0.0, 0.45)), view, eye, places) is None
    assert body_facing_point("away", "den", Vector((5.0, 0.0, 0.45)), view, eye, places) is None


def test_facing_away_turns_the_back_to_the_robot() -> None:
    from ludius.simulator.render.equirect import body_facing_point

    view, eye, places = _view(), Vector((0.0, 0.0, 1.6)), _places()
    spot = Vector((1.0, 0.0, 0.0))  # robot at origin, emily one metre out along +X
    target = body_facing_point("away", "hall", spot, view, eye, places)
    # A point pushed one metre further along the same +X ray: the body turns to
    # look away, so its back is to the camera.
    assert target is not None
    assert target.x == pytest.approx(2.0)
    assert (target - Vector((eye.x, eye.y, 0.0))).length > (
        spot - Vector((eye.x, eye.y, 0.0))
    ).length


def test_facing_a_person_turns_toward_their_spot() -> None:
    from ludius.simulator.render.equirect import body_facing_point

    eye, places = Vector((0.0, 0.0, 1.6)), _places()
    view = _view(
        people=(
            (
                "emily",
                "Female_Adult_01",
                "hall",
                "floor-1",
                "standing",
                "neutral",
                None,
                None,
                "sam",
            ),
            ("sam", "Male_Adult_01", "hall", "floor-0", "standing", "neutral", None, None, None),
        )
    )
    # emily on floor-1 faces sam on floor-0 (0,0,0) — his spot, not the camera.
    target = body_facing_point("sam", "hall", Vector((1.0, 0.0, 0.0)), view, eye, places)
    assert target is not None and target.x == pytest.approx(0.0) and target.y == pytest.approx(0.0)


def test_facing_a_person_who_is_elsewhere_falls_back_to_the_robot() -> None:
    from ludius.simulator.render.equirect import body_facing_point

    view, eye, places = _view(), Vector((0.0, 0.0, 1.6)), _places()
    # tom is in the den, so emily (in the hall) cannot turn toward him through a
    # wall — she faces the camera instead.
    assert body_facing_point("tom", "hall", Vector((1.0, 0.0, 0.0)), view, eye, places) == eye


def test_gaze_angles_know_which_side_is_her_left() -> None:
    from ludius.simulator.render.faces import gaze_angles

    head, mid = (0.0, 0.0, 1.6), (0.0, 0.1, 1.65)  # forward is +Y
    # +X is to the RIGHT of a body facing +Y, so a +X target is negative yaw.
    yaw, pitch = gaze_angles(head, mid, (1.0, 0.1, 1.65))
    assert yaw == pytest.approx(-90.0)
    assert pitch == pytest.approx(0.0)
    yaw, _ = gaze_angles(head, mid, (-1.0, 0.1, 1.65))
    assert yaw == pytest.approx(90.0)
    # Straight ahead and above: pure pitch.
    yaw, pitch = gaze_angles(head, mid, (0.0, 1.1, 2.65))
    assert yaw == pytest.approx(0.0)
    assert pitch == pytest.approx(45.0)


def test_eyes_exactly_over_the_head_bone_have_no_forward() -> None:
    from ludius.simulator.render.faces import gaze_angles

    with pytest.raises(ValueError, match="forward"):
        gaze_angles((0.0, 0.0, 1.6), (0.0, 0.0, 1.7), (1.0, 0.0, 1.7))


def test_a_door_shuts_to_the_nearest_along_wall_swing() -> None:
    import math

    from ludius.house.doors import door_shut_swing

    def shut_deg(open_deg: float) -> float:
        return round(math.degrees(door_shut_swing(math.radians(open_deg))), 3)

    # The twobed house's real baked swings: a leaf already shut (-92), one wide
    # open across the passage (-7), and a half-open one (-61) all land flush at
    # the same -90 — the along-wall pose, not the 0 the passage-facing open is.
    assert shut_deg(-92.2) == -90.0
    assert shut_deg(-7.4) == -90.0
    assert shut_deg(-60.9) == -90.0
    # A mirrored hinge (baked open the other way) shuts to +90, its own wall.
    assert shut_deg(5.0) == 90.0
    # Near the far-open 180, the nearest shut is still an odd multiple of 90.
    assert shut_deg(-170.0) == -90.0
    # Already shut is a fixed point.
    assert shut_deg(-90.0) == -90.0


def test_body_and_eye_gaze_target_the_measured_fallen_head():
    from floor_fixtures import placements

    from ludius.simulator.render.equirect import body_facing_point, gaze_point

    catalog = placements()
    view = _view(
        people=(
            (
                "emily",
                "Female_Adult_01",
                "hall",
                "floor-0",
                "lying_on_floor",
                "neutral",
                None,
                None,
                None,
            ),
        ),
        floor_placements=(("emily", "hall/fall-0"),),
    )
    eye, spot = Vector((1, 0, 1.6)), Vector((1, 0, 0))
    expected = Vector(catalog.get("hall/fall-0").head)
    assert gaze_point("emily", "hall", view, eye, _places(), catalog) == expected
    assert body_facing_point("emily", "hall", spot, view, eye, _places(), catalog) == expected
