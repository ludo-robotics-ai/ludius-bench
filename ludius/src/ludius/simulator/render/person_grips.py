"""How a person holds each pickable kind: a table, not a solver.

The robot's grips are solved offline against mesh crossings because its hand
is rigid and the benchmark's own; a person's hold only has to read as natural,
and the reviewed prototype got there with one hand pose (`hands.hold_arm`)
and four placement styles. Placement is by **bounding box, never by origin** —
Infinigen origins sit anywhere, which is what stranded the first bag render
below an empty fist.

Every published kind must declare a person_hold in its object index or have a built-in row here; `assert_covers` is the whole-table
check, run before the first person-held thing is drawn — a kind that can be
seen but not handed over is a crash at load, not a surprise at the first
handover.
"""

from __future__ import annotations

import math

import bpy
from mathutils import Vector

from ludius.simulator.render import RenderError
from ludius.simulator.render.person.hands import grip_frame, hold_arm, reach_grip
from ludius.things import ThingKind

# style → parameters:
#   fist  (height fraction the fist sits at, outward push — None derives it
#          from the width, so a fat cup clears the palm a slim can nests in)
#   rim   (fingers over the top edge, the body hanging or lying beyond)
#   handle(turned so the handle lands in the fist — half a turn off the
#          holder's own facing)
#   pinch (outward push, how far the top rises past the grip)
#   flat  (lying level across the pinch, turned across the facing so a
#          face-on camera sees its length and not its point)
STYLES: dict[str, tuple] = {
    "coke_can": ("fist", 0.5, 0.0),
    "pepsi_can": ("fist", 0.5, 0.0),
    "coffee_black_can": ("fist", 0.5, 0.0),
    "dr_pepper_can": ("fist", 0.5, 0.0),
    "spring_water_green": ("fist", 0.62, 0.0),
    "cup": ("fist", 0.5, None),
    "food_tin": ("fist", 0.5, None),
    "jar": ("fist", 0.78, 0.0),
    "bottle": ("fist", 0.62, 0.0),
    "wineglass": ("fist", 0.35, 0.0),
    "jegi_cup": ("fist", 0.3, 0.0),
    "teddy_bear": ("fist", 0.4, None),
    "vase": ("fist", 0.8, 0.0),
    "food_box": ("fist", 0.82, None),
    "food_bag": ("pinch", 0.0, 0.015),
    "trinkets": ("pinch", 0.01, 0.012),
    "bowl": ("rim",),
    "pot": ("rim",),
    "book": ("rim",),
    "book_city_walks": ("rim",),
    "book_garden_notes": ("rim",),
    "book_home_cooking": ("rim",),
    "book_red": ("rim",),
    "blue_box": ("rim",),
    "blue_box_red": ("rim",),
    "folded_laundry": ("rim",),
    "plate": ("rim",),
    "hangwa_plate": ("rim",),
    "tteok_plate": ("rim",),
    "money_envelope": ("rim",),
    "money_envelope_red": ("rim",),
    "money_envelope_blue": ("rim",),
    "money_envelope_pink": ("rim",),
    "tteokguk_bowl": ("rim",),
    "seaweed_soup_bowl": ("rim",),
    "jeon_plate": ("rim",),
    "pan": ("handle",),
    "fork": ("flat",),
    "knife": ("flat",),
    "spoon": ("flat",),
    "chopsticks": ("flat",),
    "yut_sticks": ("flat",),
}

# Derived pushes, measured on the prototype: a 5.5 cm can nests against the
# palm untouched; anything up to the fingers' span clears it by half the
# difference.
FIST_NEST_M = 0.028
RIM_INSET_M = 0.012
# How far the closed fist's fingers reach past the grip point, measured on the
# posed rig (3.7 cm along `out`). A thing wider than their span, or deeper than
# their curl under a rim, cannot sit inside the fist without the fingers going
# through it (the 14 cm cup and 17 cm bowl did), so it stands just past them.
FINGERS_M = 0.04


def assert_covers(kinds: dict[str, ThingKind]) -> None:
    """Every published kind has a hold, including when only one baker ran.

    `load_thing_kinds` accepts independent authored/Infinigen publishes. Unused
    styles remain available for the other baker; they are not orphaned assets.
    """
    missing = sorted(k for k, dims in kinds.items() if dims.person_hold is None and k not in STYLES)
    if missing:
        raise RenderError(
            f"no person hold for {missing} — publish person_hold with each custom object"
        )


def _facing_yaw(forward: Vector) -> float:
    """The holder's facing as a yaw, so a turned style turns with the body."""
    return math.atan2(forward.y, forward.x)


def _bbox_world(obj) -> tuple[Vector, Vector]:
    corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    lo = Vector((min(c.x for c in corners), min(c.y for c in corners), min(c.z for c in corners)))
    hi = Vector((max(c.x for c in corners), max(c.y for c in corners), max(c.z for c in corners)))
    return lo, hi


def _move_bbox(obj, centre_xy: Vector, *, bottom: float | None = None, top: float | None = None):
    """Translate so the bounding box centre lands on `centre_xy` and its
    bottom or top lands on the given height. The box, never the origin."""
    if (bottom is None) == (top is None):
        raise RenderError(
            f"_move_bbox needs exactly one of bottom or top, got bottom={bottom!r} top={top!r}"
        )
    bpy.context.view_layer.update()
    lo, hi = _bbox_world(obj)
    centre = (lo + hi) / 2
    dz = (bottom - lo.z) if bottom is not None else (top - hi.z)
    obj.location = (
        obj.location.x + (centre_xy.x - centre.x),
        obj.location.y + (centre_xy.y - centre.y),
        obj.location.z + dz,
    )
    bpy.context.view_layer.update()


def hold(rig, obj, side: str, kind: str, dims: ThingKind, forward: Vector) -> None:
    """Put this thing into the posed hand, by the kind's own style.

    The arm is already in `hands.hold_arm`'s pose; the grip point and the
    out-of-palm direction are read off the posed bones, so the placement
    follows the person wherever the scene stood or sat them.
    """
    style = dims.person_hold if dims.person_hold is not None else STYLES.get(kind)
    if style is None:
        raise RenderError(f"no person hold for {kind!r} — publish person_hold with the object")
    grip, out = grip_frame(rig, side)
    # The renderer reuses one bpy object per thing for its whole life, so a
    # thing that rested on a spot arrives still wearing that spot's yaw.
    # Reset first; the turned styles overwrite it below.
    obj.rotation_euler = (0.0, 0.0, 0.0)
    if style[0] == "fist":
        _, frac, push = style
        if push is None:
            push = (
                dims.width_m / 2 + FINGERS_M
                if dims.width_m > 2 * FINGERS_M
                else max(0.0, dims.width_m / 2 - FIST_NEST_M)
            )
        _move_bbox(obj, grip + out * push, bottom=grip.z - frac * dims.height_m)
    elif style[0] == "rim":
        # Turned so its short side points out of the palm and the long one lies
        # across it, and pushed by that short half. Pushed by the long half
        # with the mesh unturned, the 0.37 x 0.20 m open notebook floated
        # clear of Mina's fist and reached under the robot's eye half a metre
        # away, where it read as lying on the table (sun-0960-scene-05 r30).
        short = min(dims.footprint_m)
        across = 0.0 if dims.footprint_m[0] == short else math.pi / 2
        obj.rotation_euler = (0.0, 0.0, _facing_yaw(out) + across)
        reach = FINGERS_M if dims.height_m > FINGERS_M else -RIM_INSET_M
        _move_bbox(obj, grip + out * (short / 2 + reach), top=grip.z + RIM_INSET_M)
    elif style[0] == "handle":
        obj.rotation_euler = (0.0, 0.0, _facing_yaw(forward) + math.pi)
        _move_bbox(obj, grip + out * (dims.width_m / 2 - RIM_INSET_M), top=grip.z + RIM_INSET_M)
    elif style[0] == "pinch":
        _, push, rise = style
        _move_bbox(obj, grip + out * push, top=grip.z + rise)
    elif style[0] == "flat":
        obj.rotation_euler = (0.0, 0.0, _facing_yaw(forward) + math.pi / 2)
        _move_bbox(obj, grip - forward * 0.02, top=grip.z - 0.004)
    else:
        raise RenderError(f"{kind!r} has an unrecognised person-hold style {style[0]!r}")


def hold_both(rig, obj, forward: Vector) -> None:
    """Two occupied hands contact opposite sides of one object, without scaling it."""
    for side in ("R", "L"):
        hold_arm(rig, side, forward)
    right, _ = grip_frame(rig, "R")
    left, _ = grip_frame(rig, "L")
    centre = right.lerp(left, 0.5) + forward * 0.03
    obj.rotation_euler = (0.0, 0.0, _facing_yaw(forward) + math.pi / 2)
    bpy.context.view_layer.update()
    local_width = max(v[0] for v in obj.bound_box) - min(v[0] for v in obj.bound_box)
    lo, hi = _bbox_world(obj)
    _move_bbox(obj, centre, bottom=centre.z - (hi.z - lo.z) * 0.4)
    lateral = Vector((0, 0, 1)).cross(forward).normalized()
    for side, sign in (("R", -1), ("L", 1)):
        reach_grip(rig, side, centre + lateral * sign * (local_width / 2 - 0.012))
