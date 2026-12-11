"""Putting `nav.json` together out of the measure, with the checks that
refuse a house a body cannot walk or search."""

from __future__ import annotations

from ludius.house.body import ROBOT_EYE_M, SEARCH_SIGHT_M
from ludius.house.nav import (
    Edge,
    Nav,
    NavGrid,
    pack_card_sight_samples,
    pack_sights,
    patrol_cover,
    walk_components,
    walk_edges,
)
from ludius.house.places import Places
from ludius.spots import spot_name


def connected(spots: dict[str, tuple[float, float, float]], edges: tuple[Edge, ...]) -> None:
    """Crash unless every spot can be walked to from every other.

    A split graph is a doorway with no anchors in it, and it has to fail the
    bake rather than become a route that quietly cannot leave the kitchen.
    """
    components = walk_components(spots, edges)
    if len(components) > 1:
        # The message names the deterministic smallest piece — ties included —
        # not merely the last of the largest-first ordering.
        smallest = min(components, key=lambda c: (len(c), sorted(c)))
        raise ValueError(
            f"the walk graph is {len(components)} pieces, not one — "
            f"{sorted(smallest)} cannot be reached from the rest. A doorway with no "
            "edge through it fails here, at bake, not as a search that never arrives."
        )


def assemble(
    house_key: str,
    grid: NavGrid,
    places: Places,
    cards: tuple[str, ...],
    sees: dict[str, set[str]],
    card_samples: dict[str, dict[str, int]],
) -> Nav:
    """Put `nav.json` together from the grid, the anchors and the sight table.

    Pure, so the bake's only untested parts are the rasterising and the rays
    themselves. The connectivity and cover checks run in here — assembling a
    nav that cannot be walked or searched is the failure this step exists to
    catch.
    """
    stand = {
        spot_name(room.name, a.name): a.at for room in places.rooms for a in room.of_kind("floor")
    }
    targets = dict(stand)
    for room in places.rooms:
        for a in room.of_kind("surface"):
            targets[spot_name(room.name, a.name)] = a.at
    sight_targets = tuple(
        sorted(
            {spot_name(room.name, a.name) for room in places.rooms for a in room.anchors}
            | set(cards)
        )
    )
    missing = set(stand) - set(sees)
    if missing:
        raise ValueError(f"the sight table has no row for {sorted(missing)[:4]} — a bake bug")
    edges = walk_edges(grid, stand)
    connected(stand, edges)
    cover = patrol_cover(stand, targets, sees, sight_m=SEARCH_SIGHT_M)
    ordered_cards = tuple(sorted(cards))
    return Nav(
        house_key=house_key,
        sight_m=SEARCH_SIGHT_M,
        eye_m=ROBOT_EYE_M,
        grid=grid,
        edges=edges,
        cover=cover,
        sight_targets=sight_targets,
        sights=pack_sights(sees, sight_targets),
        card_sight_targets=ordered_cards,
        card_sight_samples=pack_card_sight_samples(card_samples, ordered_cards),
    )
