"""Where a named face lands in the panorama.

The projection is geometry, so it is pinned with numbers and no renderer: a
face dead ahead, one to the robot's right, and the one case a single rectangle
cannot hold — a face straight behind, which the equirectangular frame cuts in
half and puts at both of its edges.
"""

from __future__ import annotations

import math

from ludius.simulator.render.face_boxes import FACE_ABOVE_HEAD_BONE_M, face_boxes

W, H = 1920, 960
EYE = (0.0, 0.0, 1.6)
NORTH = (0.0, 1.0, 0.0)


def head_at(x: float, y: float) -> tuple[float, float, float]:
    """A head bone whose face centre is level with the camera."""
    return (x, y, EYE[2] - FACE_ABOVE_HEAD_BONE_M)


def test_a_face_dead_ahead_is_one_box_around_the_frame_centre():
    (box,) = face_boxes(head_at(0, 2), EYE, NORTH, W, H)
    x0, y0, x1, y1 = box
    assert (x0 + x1) / 2 == W / 2
    assert (y0 + y1) / 2 == H / 2
    assert x1 - x0 == 2 * math.ceil(math.atan2(0.095, 2) / (2 * math.pi) * W)


def test_a_face_to_the_right_lands_right_of_centre():
    (box,) = face_boxes(head_at(2, 0), EYE, NORTH, W, H)
    assert (box[0] + box[2]) / 2 == W * 3 / 4


def test_the_frame_centre_follows_the_robots_forward_not_world_north():
    east = (1.0, 0.0, 0.0)
    (box,) = face_boxes(head_at(2, 0), EYE, east, W, H)
    assert (box[0] + box[2]) / 2 == W / 2


def test_a_face_straight_behind_is_cut_by_the_seam_into_two_boxes():
    left, right = face_boxes(head_at(0, -2), EYE, NORTH, W, H)
    assert left[0] == 0 and right[2] == W
    assert left[2] - left[0] == right[2] - right[0]
    assert left[1:4:2] == right[1:4:2]


def test_a_face_above_the_camera_lands_above_the_middle():
    (box,) = face_boxes((0, 2, EYE[2] + 1.0), EYE, NORTH, W, H)
    assert (box[1] + box[3]) / 2 < H / 2
