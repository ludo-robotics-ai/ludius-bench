"""Bringing the published pickable things into the open house.

The object bakes wrote one `.blend` per kind under `<scratch>/grasp/objects/`,
each object real-sized, standing on z=0 with +Z up, materials packed. This
imports one copy per thing id: two cans in a scene are two objects.
"""

from __future__ import annotations

from pathlib import Path

import bpy
from mathutils import Matrix

from ludius.scene.vocabulary import HANDS
from ludius.simulator.render import RenderError
from ludius.simulator.render.robot_poses import ALONGSIDE


def import_thing(objects: Path, kind: str, name: str):
    """One copy of this kind, renamed to the thing's id, linked to the scene."""
    path = objects / f"{kind}.blend"
    if not path.is_file():
        raise RenderError(f"{path} is not there — run the object bakes, which publish it")
    before = set(bpy.data.objects)
    with bpy.data.libraries.load(str(path), link=False) as (source, target):
        if kind not in source.objects:
            raise RenderError(f"{path} holds {list(source.objects)}, not {kind!r}")
        target.objects = [kind]
    new = [o for o in bpy.data.objects if o not in before]
    if len(new) != 1:
        raise RenderError(f"{path} appended as {len(new)} objects, wanted 1")
    obj = new[0]
    obj.name = name
    # A person's hold resets and turns the thing through `rotation_euler`, which
    # a quaternion-mode object ignores: the authored bake publishes those, and
    # the tilt a robot palm left on one rode on into the next holder's hand.
    obj.rotation_mode = "XYZ"
    bpy.context.scene.collection.objects.link(obj)
    return obj


def carried(holding, robot_joints, grip_of, offering, receiving):
    """What the held things put on the body: who rides which palm, and the
    joints their grips set; and, while a two-handed offer runs, the free arm
    held out beside the giving one (`robot_poses.ALONGSIDE`), and while a receive
    runs, each empty hand it reaches out, the same way.

    Pure over its arguments, so the refusal is testable without a house: a
    scene that poses any joint a grip or the free arm also sets is refused —
    two writers for one arm is a picture nobody could reproduce.
    """
    held = []
    overrides: dict[str, float] = {}
    riders: dict[str, str] = {}
    for hand, name, kind in holding:
        # One thing a palm, refused here for the standing-things reason: a
        # hand-built view reaches this code without passing through a Scene,
        # and a duplicate would silently clobber the first grip's joints and
        # draw both objects off one palm.
        if hand in riders:
            raise RenderError(f"{riders[hand]} and {name} are both held in the {hand} hand")
        riders[hand] = name
        grip = grip_of(kind, hand)
        held.append((hand, name, kind, grip))
        overrides.update(grip.arm)
        overrides.update(grip.fingers)
    if offering == "both":
        # `handover` refuses `both` while both hands hold, so exactly one
        # thing rides here; a hand-built view reaches this without it.
        if len(riders) != 1:
            raise RenderError(
                f"a two-handed offer with {sorted(riders)} holding; it needs one free"
            )
        overrides.update(ALONGSIDE[next(side for side in HANDS if side not in riders)])
    reaching = HANDS if receiving == "both" else (receiving,) if receiving else ()
    for side in reaching:
        if side in riders:
            raise RenderError(f"a receive reaches out the {side} hand, which holds {riders[side]}")
        overrides.update(ALONGSIDE[side])
    contested = sorted(set(overrides) & {joint for joint, _ in robot_joints})
    if contested:
        raise RenderError(
            f"the scene poses {contested} while a held thing needs that arm — "
            "two writers for one arm"
        )
    return held, overrides


def palm_world(body, hand: str) -> Matrix:
    """Where this palm ended up, read back off the posed geometry.

    `RobotBody.pose` keeps the base transform to itself, so the palm is
    recovered from a piece that sits on it rather than recomputed.
    """
    link = f"{hand}_hand_palm_link"
    piece = next((p for p in body.pieces if p.link == link), None)
    if piece is None:
        raise RenderError(f"this robot has no {link!r} to hang a thing off")
    return piece.obj.matrix_world @ Matrix(piece.local.tolist()).inverted()


# The largest a robot-held thing is drawn in the robot's own eye. The eye sits
# 15 cm over the head and the palm just below it, so a held blanket (1.02 m)
# fills the bottom of the panorama. 0.40 m clears every hand-sized kind
# published so far — bowls 0.29, wine bottles 0.33, an open notebook 0.37, a
# basket 0.395 — and shrinks the cardboard box, the umbrella and the blanket.
EYE_HELD_MAX_M = 0.40


def eye_scales(holding, size_of) -> dict[str, float]:
    """Each robot-held thing's uniform scale in the robot's eye: 1.0, or what
    brings its largest extent down to `EYE_HELD_MAX_M`. Pure over its
    arguments; `size_of(kind)` is the kind's measured `ThingKind`."""
    scales = {}
    for _, name, kind in holding:
        size = size_of(kind)
        scales[name] = min(1.0, EYE_HELD_MAX_M / max(*size.footprint_m, size.height_m))
    return scales
