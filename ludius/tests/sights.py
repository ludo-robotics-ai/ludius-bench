"""Sight tables for hand-built worlds.

Not a test file (no `test_` prefix): the fixtures in several test modules
build a `Nav` by hand, and since sight became a baked table they need one.
The corridor worlds have no occluders, so the truthful table is the full one;
a test that wants a wall starts from `open_sights` and knocks pairs out.
"""

from __future__ import annotations

from ludius.house.nav import pack_sights


def open_sights(
    spots: dict[str, tuple[float, float, float]], targets: list[str]
) -> tuple[tuple[str, ...], dict[str, str]]:
    """Every spot sees every target: (sight_targets, sights) for a clear room."""
    ordered = tuple(sorted(targets))
    sees = {spot: set(ordered) for spot in spots}
    return ordered, pack_sights(sees, ordered)
