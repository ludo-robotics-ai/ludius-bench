"""The bodies in a house, as numbers: how wide a person and the robot
stand, how high a face sits, where the robot's camera is, and how far a face
and a thing stay legible to it.

Read by the bake, which measures with them, and by the running benchmark,
which checks against them."""

from __future__ import annotations

import math

# How far the arm's promise holds: `pickup`, `place` and `handover` measure
# against it at their own instant and answer `out_of_reach` when it fails. A
# walk does not use it — `moveto` ends at the nearest standable spot that
# sights the target, and whether the arm reaches from there is the
# manipulation's to say. What a search can see is `SEARCH_SIGHT_M` below
# and `identify_within` in route.py, not this.
MANIPULATION_REACH_M = 1.5

# How wide a standing body is, as a cylinder to keep clear of everything. Here
# rather than in `bake`, because this is what an anchor *means* — the bake only
# applies it, and the checks that an episode's placement is legible need it too
# without wanting `bpy` in the room. How *tall* is not a constant: the bake says
# where up the body it measures, and that list is the body.
#
# 0.22 is half the G1's shoulder width. It was 0.25, a round number, until the
# editor's furnished houses arrived: on the Emily house (2026-09-13 export) the
# gap between the armchair and the coffee table is 0.45 m, and at 0.25 the walk
# grid (0.25 m cells, a cell walkable when its centre clears the body) split the
# living room in two, cutting the front door and one bedroom off from the rest.
# Measured before changing it: at 0.22 the same grid connects the whole house,
# and on the shipped Infinigen fullhouse every existing floor, seat and surface
# anchor keeps its name and position — the new spots are appended.
BODY_R_M = 0.22
# How wide the robot is, standing. Measured off the posed body at the default
# joint values: 0.445 m from its axis, reached at a fingertip, because the G1's
# zero pose holds both arms out in front rather than at rest. A worked-out
# standing pose would be narrower and this wants re-measuring when there is one.
ROBOT_R_M = 0.445
# Any closer and the two bodies are in the same space. Note this is wider than
# `ANCHOR_GAP_M` (`bake/anchors.py`): two anchors can be far enough apart for
# two people and still too close for a person and the robot.
CLOSEST_M = BODY_R_M + ROBOT_R_M

# Half the width of a face, and the narrowest one the measurement could tell six
# moods apart at. Both come from the face-legibility study: at 1920 across, a
# face is 38 px at 1.5 m and six of six moods were identified; at 21 px only
# three of six were. Between those is unmeasured, so the floor is the smallest
# width that was actually shown to work, not the smallest that might.
FACE_HALF_W_M = 0.095
FACE_PX_FLOOR = 38.0
# How far the middle of a face sits above the camera. Measured on the shipped
# avatar standing on the shipped house's floor: eye 1.613 m, face 1.767 m —
# the face figure doubles as the person's height for anything that asks how
# tall a body is (`simulator/locate.py`), so it is named on its own below. It is
# here because everything that has a distance to compare has a *horizontal* one
# — two anchors, a person and the robot — while the optics are about the
# straight line to the face, and the two differ by this rise.
FACE_RISE_M = 0.154
# The same measurement, kept whole: the shipped avatar's face height off the
# floor, which is what a standing person answers for height.
PERSON_HEIGHT_M = 1.767
# And seated: the eyes measured 0.689 m above the pelvis bone on the shipped
# rig, and a seated pelvis rests on the seat anchor — so a seated face is the
# seat's own height plus this.
SEATED_FACE_RISE_M = 0.689


def face_px(distance_m: float, width: int) -> float:
    """How wide a face is, in pixels, that far from an equirect camera.

    Horizontal only. A full turn is `width` pixels, so an angle of `a` radians
    is `a * width / (2 * pi)` of them, and a face subtends `2 * atan(half / d)`.
    """
    return math.atan(FACE_HALF_W_M / distance_m) * width / math.pi


def legible_within(width: int) -> float:
    """The furthest apart two bodies can stand and still read a face, in metres.

    A **bound, not a distance**. Closer is better and the study says so: at
    0.6 m a face is 85 px against 38 px at 1.5 m, and both tell all six moods
    apart. This only says where the picture stops carrying one — and it moves
    with the frame, 1.52 m at 1920 across and 3.25 m at 4096.

    Horizontal, because that is the distance anything asking has: two anchors
    are a distance apart on the floor. The optics are about the straight line to
    the face, which is longer by `FACE_RISE_M`, so that is taken off here rather
    than left for each caller to remember. Comparing a floor distance against
    the straight-line bound was permissive by 0.2 px of face at the edge.
    """
    straight = FACE_HALF_W_M / math.tan(FACE_PX_FLOOR * math.pi / width)
    return math.sqrt(straight**2 - FACE_RISE_M**2)


def straight_line_to_face(gap_m: float) -> float:
    """Eye to face, for a person standing `gap_m` away on the same floor."""
    return math.hypot(gap_m, FACE_RISE_M)


# How close the robot must be to identify the smallest thing the benchmark
# holds. At 1920 px across, a thing is called identifiable when its widest
# extent spans about twenty-seven pixels, which is 5.0 degrees (route.py's
# IDENTIFY_DEG carries how that number was measured up from a 16-pixel guess). The cover's guarantee is priced at a 0.10 m cup: 0.10 /
# tan(5.0 deg) is 1.143 m, rounded down because conservative here only costs
# walking. Not at the narrowest pickable — the 0.055 m drink can identifies
# only within 0.63 m, and the body cannot stand that close to most furniture,
# so pricing the cover for it dropped all but four resting spots in the
# shipped house. A can-sized thing can therefore be walked past: the cover
# promises seeing, identify decides finding, and below a cup's width there is
# no guarantee.
SEARCH_SIGHT_M = 1.1

# Where the robot's camera sits above the floor: 15 cm above a G1 measuring
# 1.3228 m, both read off the URDF — see 2026-08-26_robot-body.html, which
# derived rather than chose it.
ROBOT_EYE_M = 1.4728
# What a sight ray is aimed at, above the anchor it targets: a surface spot is
# asked "would a cup resting here be seen", a floor spot "a standing face", a
# seat "a seated face". The seat rise is the measured pelvis-to-eyes figure the
# renderer poses with; the cup is the width the sight radius was priced at,
# and the standing face sits at nine tenths of the measured person.
SIGHT_AIM_RISE = {"surface": 0.10, "floor": 0.9 * PERSON_HEIGHT_M, "seat": SEATED_FACE_RISE_M}
