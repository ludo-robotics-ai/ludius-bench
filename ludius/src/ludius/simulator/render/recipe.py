"""The recipe every measured floor placement depends on, as one digest.

A floor placement is a pose, a support test, a collision test, a sight line
and a door bound, measured offline by `tools/bake_floor_placements.py`
through this package's `floor_pose` and `person` over the house readers.
Change any of those and every artifact measured before it is stale. This is
the renderer saying which code that is, in a module that imports no Blender,
so the loader can compare without opening one and `house/` pins no path into
`render/`: the bake writes `digest()` into the artifact as `pose_digest`, and
the floor tools hand `digest()` to `FloorPlacements.validate_recipe` before they
measure again. Running or drawing an episode reads a published artifact as it
was published and does not compare the digest: a published house is never
measured again, so a later change to this code does not retire it.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from ludius.component import COMPONENT
from ludius.house import digest_file

_RENDER = Path(__file__).resolve().parent
_HOUSE = _RENDER.parents[1] / "house"


def sources() -> tuple[Path, ...]:
    """Code that determines pose, support, collision, visibility and door bounds."""
    return (
        _RENDER / "floor_pose.py",
        *sorted((_RENDER / "person").glob("*.py")),
        _HOUSE / "bake" / "mesh.py",
        _HOUSE / "body.py",
        _HOUSE / "doors.py",
        _HOUSE / "floor_placements.py",
        _HOUSE / "nav.py",
        _HOUSE / "places.py",
        COMPONENT / "tools" / "bake_floor_placements.py",
    )


def digest() -> str:
    return hashlib.sha256("".join(digest_file(source) for source in sources()).encode()).hexdigest()
