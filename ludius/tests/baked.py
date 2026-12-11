"""Skips for tests that run on this machine's baked artifacts.

Not a test file (no `test_` prefix). The suite is hermetic except where it
deliberately runs on the real publish — the shipped scenario's house, the
object bake's indexes — and a machine without them (CI, a fresh clone) skips
those tests, the same way `test_walk` skips its shipped-house route.
"""

from __future__ import annotations

import pytest

from ludius.component import CATALOGUES, SCENARIOS
from ludius.house import HouseStore
from ludius.scenarios import Scenario
from ludius.things import INDEXES, objects_dir


def house_of(scenario_name: str) -> None:
    """Skip unless the scenario's house is baked on this machine."""
    scenario = Scenario.load(SCENARIOS / scenario_name, CATALOGUES)
    if not HouseStore().path(scenario.file.house, "nav.json").is_file():
        pytest.skip(f"house {scenario.file.house.key} is not baked on this machine")


def grasp_publish() -> None:
    """Skip unless the object bake's indexes are published on this machine."""
    if not any((objects_dir() / index).is_file() for index in INDEXES):
        pytest.skip("no published object bake on this machine")
