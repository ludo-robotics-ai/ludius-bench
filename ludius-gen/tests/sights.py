"""A sight table for a hand-built world.

Not a test file (no `test_` prefix): `reaction_fixtures` builds a `Nav` by
hand, and a `Nav` carries a baked sight table. The world has no occluders, so
the truthful table is the full one.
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
