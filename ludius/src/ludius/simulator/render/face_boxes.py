"""Where a person's face lands in the equirectangular frame.

Geometry only: a head position, the camera and the frame's forward go in,
pixel rectangles come out. It names nobody and decides nothing about who can
be seen — the renderer knows whose head it passed in and whether anything
stands in the way.
"""

from __future__ import annotations

import math

from ludius.house import FACE_HALF_W_M

# Half the face's height, from the same face-legibility study that measured
# `FACE_HALF_W_M`.
FACE_HALF_H_M = 0.115
# The head bone sits at the base of the skull; the middle of the face is this
# far above it on the shipped avatars.
FACE_ABOVE_HEAD_BONE_M = 0.10

Box = tuple[int, int, int, int]


def face_centre(head) -> tuple[float, float, float]:
    return (head[0], head[1], head[2] + FACE_ABOVE_HEAD_BONE_M)


def face_boxes(head, eye, forward, width: int, height: int) -> list[Box]:
    """The face as `(x0, y0, x1, y1)` rectangles in a frame centred on `forward`.

    Measured off the frame's actual forward, not world +Y: the robot is turned
    at whatever anchor it faces, and the frame's centre turns with it.

    One rectangle, except for a face behind the robot. The frame's left and
    right edges are the same direction, so a face there is drawn half at each
    edge and no single rectangle holds it; it comes back as two.
    """
    cx_m, cy_m, cz_m = face_centre(head)
    dx, dy, dz = cx_m - eye[0], cy_m - eye[1], cz_m - eye[2]
    dist = math.sqrt(dx * dx + dy * dy + dz * dz)
    azimuth = math.atan2(dx, dy) - math.atan2(forward[0], forward[1])
    azimuth = (azimuth + math.pi) % (2 * math.pi) - math.pi
    elevation = math.asin(dz / dist)
    cx = (0.5 + azimuth / (2 * math.pi)) * width
    cy = (0.5 - elevation / math.pi) * height
    half_w = math.ceil((math.atan2(FACE_HALF_W_M, dist) / (2 * math.pi)) * width)
    half_h = math.ceil((math.atan2(FACE_HALF_H_M, dist) / math.pi) * height)
    y0, y1 = max(0, round(cy) - half_h), min(height, round(cy) + half_h)
    x0, x1 = round(cx) - half_w, round(cx) + half_w
    if x0 < 0:
        return [(0, y0, x1, y1), (width + x0, y0, width, y1)]
    if x1 > width:
        return [(0, y0, x1 - width, y1), (x0, y0, width, y1)]
    return [(x0, y0, x1, y1)]
