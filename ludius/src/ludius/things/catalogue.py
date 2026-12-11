"""The asset catalogue: which pickable things exist and where each comes from."""

from __future__ import annotations

import json

from ludius.component import CATALOGUES

CATALOGUE = CATALOGUES / "manipulatable_assets.json"


def entries() -> tuple[dict, ...]:
    """Every catalogued asset, by asset name: its kind, category and source."""
    return tuple(sorted(json.loads(CATALOGUE.read_text())["assets"], key=lambda a: a["asset"]))


def infinigen_assets() -> set[str]:
    """The catalogue's Infinigen-sourced asset names: the ones a generated
    house embeds and the house bake strips, so an episode can put them out."""
    return {
        a["asset"]
        for a in json.loads(CATALOGUE.read_text())["assets"]
        if a["source"] == "Infinigen"
    }
