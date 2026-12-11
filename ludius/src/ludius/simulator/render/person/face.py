"""The face: a mood, a gaze and shut eyes, written to the ARKit shape keys."""

from __future__ import annotations

import bpy
from mathutils import Vector

from ludius.simulator.render import RenderError
from ludius.simulator.render.faces import (
    MOOD_CHANNELS,
    expand,
    gaze_angles,
    gaze_channels,
)


def _arkit_blocks(mesh) -> tuple[dict[str, str], object]:
    """The 52 ARKit channels by lowercase name, and the key blocks they live in."""
    keys = mesh.data.shape_keys
    if keys is None:
        raise RenderError(f"{mesh.name} has no shape keys; this is not a _facial.fbx")
    blocks = keys.key_blocks
    arkit: dict[str, str] = {}
    for key in blocks:
        if not key.name.startswith("AK_"):
            continue
        parts = key.name.split("_", 2)
        if len(parts) < 3:
            # An IndexError here would be the one failure in this module that does
            # not say what went wrong.
            raise RenderError(
                f"{mesh.name} has shape key {key.name!r}; expected AK_<group>_<channel>"
            )
        arkit[parts[2].lower()] = key.name
    if len(arkit) != 52:
        raise RenderError(f"{mesh.name} has {len(arkit)} ARKit keys, wanted 52")
    return arkit, blocks


def _write_channels(mesh, arkit, blocks, channels: dict[str, float]) -> None:
    for channel, weight in channels.items():
        key = arkit.get(channel.lower())
        if key is None:
            raise RenderError(f"channel {channel} is not one of the 52 on {mesh.name}")
        # A recipe past 1.00 means it: Blender clamps a key to its slider_max.
        blocks[key].slider_max = max(blocks[key].slider_max, weight)
        blocks[key].value = weight


def set_mood(mesh, mood: str) -> None:
    """Write the mood's ARKit weights, zeroing every other channel first."""
    arkit, blocks = _arkit_blocks(mesh)
    if mood not in MOOD_CHANNELS:
        raise RenderError(f"no channels for mood {mood!r}; have {sorted(MOOD_CHANNELS)}")
    for name in arkit.values():
        blocks[name].value = 0.0
    _write_channels(mesh, arkit, blocks, expand(MOOD_CHANNELS[mood]))
    bpy.context.view_layer.update()


def set_gaze(mesh, yaw_deg: float, pitch_deg: float) -> None:
    """Point the pupils this far off the head's forward, via the eyeLook keys.

    Called after `set_mood`, which zeroes every channel first — so a resting
    gaze is simply not calling this. The moods write no eyeLook channel, so the
    two never fight over a key.
    """
    arkit, blocks = _arkit_blocks(mesh)
    _write_channels(mesh, arkit, blocks, gaze_channels(yaw_deg, pitch_deg))
    bpy.context.view_layer.update()


def aim_gaze(rig, mesh, target: Vector) -> None:
    """Point the pupils at a world-space target.

    The angles are measured off the HEAD's forward, not the body's: the Biped
    rest keeps the head turned a good twenty degrees off the spine, so a gaze
    computed against the body reads as looking past whatever it was aimed at.
    The head's forward comes off bone heads, like every aim on the body:
    the eyes sit in front of the head bone, so the horizontal line from it to
    their midpoint is where the face points.
    """
    mw = rig.matrix_world
    bones = rig.pose.bones
    for name in ("Bip01 LEye", "Bip01 REye", "Bip01 Head"):
        if bones.get(name) is None:
            raise RenderError(f"no bone {name!r}; this rig cannot aim its eyes")
    mid = (mw @ bones["Bip01 LEye"].head + mw @ bones["Bip01 REye"].head) / 2
    head = mw @ bones["Bip01 Head"].head
    try:
        yaw, pitch = gaze_angles(tuple(head), tuple(mid), tuple(target))
    except ValueError as broken:
        raise RenderError(str(broken)) from broken
    set_gaze(mesh, yaw, pitch)


def close_eyes(mesh) -> None:
    """Shut both eyelids over whatever the mood wrote: a sleeper's face."""
    arkit, blocks = _arkit_blocks(mesh)
    _write_channels(mesh, arkit, blocks, expand({"eyeBlink": 1.0}))
    bpy.context.view_layer.update()
