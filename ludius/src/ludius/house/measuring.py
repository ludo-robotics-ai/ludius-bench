"""The digest of the code that measures a house.

A published house carries its measurements (places, nav, doors, devices,
objects) and, in its manifest, the digest of the code that took them. The
bake compares that digest with this one and measures again when they differ;
`tools/maintainer/publish.py` refuses to publish a house measured by other code. Loading a
house records the digest and does not compare it. Files are hashed by path, so
a reader never imports the bake.

Editing any file in `sources()`, a comment included, changes the digest.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from ludius.manifest import sha256_of

_HOUSE = Path(__file__).resolve().parent
_BAKE = _HOUSE / "bake"


def sources() -> tuple[Path, ...]:
    """The bake and the readers whose shapes it writes."""
    return (
        *sorted(_BAKE.glob("*.py")),
        _HOUSE / "body.py",
        _HOUSE / "places.py",
        _HOUSE / "nav.py",
        _HOUSE / "doors.py",
        _HOUSE / "devices.py",
        _HOUSE / "objects.py",
        _HOUSE / "layout.py",
        _HOUSE.parent / "spots.py",
    )


def digest() -> str:
    return hashlib.sha256("".join(sha256_of(source) for source in sources()).encode()).hexdigest()
