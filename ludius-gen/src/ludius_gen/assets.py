"""The selected asset catalogue, joined to the local object bake's inventory."""

import json
from pathlib import Path

from ludius.component import CATALOGUES
from ludius.things import load_thing_kinds, objects_dir

CATALOGUE = CATALOGUES / "manipulatable_assets.json"


def asset_inventory(scratch: Path | None = None) -> list[dict]:
    catalogue = json.loads(CATALOGUE.read_text())
    if catalogue["schema_version"] != 1:
        raise ValueError("Unsupported manipulatable asset catalogue")
    published = load_thing_kinds(scratch)
    rows = []
    names = set()
    for asset in catalogue["assets"]:
        kind = asset["kind"]
        if kind in names:
            raise ValueError(f"Duplicate asset kind: {kind}")
        names.add(kind)
        ready = kind in published and (objects_dir(scratch) / f"{kind}.blend").is_file()
        rows.append(
            {
                **asset,
                "spawn_ready": ready,
                # Staging spaces things by `width_m`, a property the dump leaves out.
                "size": {**published[kind].model_dump(), "width_m": published[kind].width_m}
                if ready
                else None,
                "lifetime": "episode",
            }
        )
    return rows
