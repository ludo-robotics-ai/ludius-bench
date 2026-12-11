"""A baked house on disk, as the bake leaves it, for the store's tests and the
maintainers' publish tests."""

from __future__ import annotations

import json
from pathlib import Path

from ludius.house import measuring
from ludius.manifest import write_manifest


def a_house(scratch: Path, key: str) -> Path:
    """A baked house directory with a manifest, as the bake would leave it."""
    d = scratch / "houses" / key
    d.mkdir(parents=True)
    (d / "scene.blend").write_bytes(b"BLENDER-fake" * 100)
    for name in ("places.json", "nav.json", "objects.json", "doors.json", "devices.json"):
        (d / name).write_text(json.dumps({"house_key": key, "file": name}))
    write_manifest(
        d,
        "house",
        ["scene.blend", "places.json", "nav.json", "objects.json", "doors.json", "devices.json"],
        made_by="abc123",
        depends_on={"measuring": measuring.digest()},
    )
    return d
