"""The wheelchair under a person whose posture is `wheelchair`.

One prop, Poly Haven's `wheelchair_01` (CC0), baked into `<scratch>/props/`.
It is not a thing: nobody picks it up, it arrives and leaves with the person
sitting in it.

The seat is stated here rather than read off the mesh at render time because a
face height is needed where no Blender runs (gaze, sight lines). The bake casts
a ray down at `SEAT` and refuses a mesh whose seat is not where this says.
"""

from __future__ import annotations

from pathlib import Path

from ludius.component import scratch_root

PROP = "wheelchair_01"
# In the baked prop's own frame: centred on x/y, wheels on z=0, facing -y.
# Measured on the sling with a 5 cm grid of downward rays: it is 0.55-0.58 m
# high over y in [-0.40, +0.05] of the source, the backrest rising behind it.
SEAT = (0.0, -0.09, 0.555)
FORWARD = (0.0, -1.0)
# The footrest plates, where the feet go instead of the floor.
FOOTREST_Z_M = 0.23


def props_dir(scratch: Path | None = None) -> Path:
    return scratch_root(scratch) / "props"


def prop_path(scratch: Path | None = None) -> Path:
    return props_dir(scratch) / f"{PROP}.blend"
