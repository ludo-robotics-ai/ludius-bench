"""Walking over what the bake wrote: the path, the patrol order, first sight.

All pure and all on hand-built fixtures — the commands in the build order's row
ten wire these to the world; nothing here touches a `.blend`, a scene or a
network.
"""

from __future__ import annotations

import pytest
from sights import open_sights

from ludius.house.body import ROBOT_EYE_M
from ludius.house.nav import Nav, NavGrid, pack_sights, walk_edges
from ludius.simulator.route import (
    first_sight_on,
    identify_within,
    nearest_sight_on,
    paths,
    patrol,
    shortest_path,
)


def open_grid(nx: int, ny: int) -> NavGrid:
    return NavGrid(
        x0=0.0,
        y0=0.0,
        step=0.25,
        nx=nx,
        ny=ny,
        walk=tuple(["1" * nx] * ny),
    )


def nav_over(
    spots: dict[str, tuple[float, float, float]],
    targets: list[str],
    sights: dict[str, str] | None = None,
) -> Nav:
    """A Nav for route tests: open floor, and the sight table given or full."""
    ordered, full = open_sights(spots, targets)
    return Nav(
        house_key="k",
        sight_m=1.0,
        eye_m=ROBOT_EYE_M,
        grid=open_grid(24, 1),
        edges=(),
        cover=(),
        sight_targets=ordered,
        sights=full if sights is None else sights,
        card_sight_targets=(),
        card_sight_samples={},
    )


def line_spots(n: int, gap: float = 0.5) -> dict[str, tuple[float, float, float]]:
    return {f"a/floor-{i}": (0.125 + gap * i, 0.125, 0.0) for i in range(n)}


# -- the path ------------------------------------------------------------------


def test_the_path_walks_the_chain_and_knows_its_length() -> None:
    spots = line_spots(5)
    edges = walk_edges(open_grid(16, 1), spots)
    chain, length = shortest_path(spots, edges, "a/floor-0", "a/floor-4")
    assert chain[0] == "a/floor-0" and chain[-1] == "a/floor-4"
    assert length == pytest.approx(2.0)


def test_the_path_prefers_the_shorter_way_round() -> None:
    # A triangle: 0 -> 2 directly is one edge of 1.0; 0 -> 1 -> 2 is 1.2.
    spots = {
        "a/floor-0": (0.125, 0.125, 0.0),
        "a/floor-1": (0.725, 0.125, 0.0),
        "a/floor-2": (1.125, 0.125, 0.0),
    }
    edges = walk_edges(open_grid(16, 1), spots)
    chain, length = shortest_path(spots, edges, "a/floor-0", "a/floor-2")
    assert chain == ["a/floor-0", "a/floor-2"]
    assert length == pytest.approx(1.0)


def test_nowhere_to_walk_is_a_named_refusal() -> None:
    spots = {"a/floor-0": (0.125, 0.125, 0.0), "b/floor-0": (9.0, 9.0, 0.0)}
    with pytest.raises(ValueError, match="b/floor-0"):
        shortest_path(spots, (), "a/floor-0", "b/floor-0")


def test_start_and_goal_must_be_spots() -> None:
    spots = line_spots(2)
    edges = walk_edges(open_grid(16, 1), spots)
    with pytest.raises(KeyError, match="c/floor-9"):
        shortest_path(spots, edges, "c/floor-9", "a/floor-1")


# -- the patrol order ------------------------------------------------------------


def test_the_patrol_takes_the_nearest_unvisited_first() -> None:
    spots = line_spots(5)
    edges = walk_edges(open_grid(16, 1), spots)
    pending = {"a/floor-4", "a/floor-1", "a/floor-3"}
    legs = list(patrol(edges, "a/floor-0", pending))
    assert [leg[-1] for leg in legs] == ["a/floor-1", "a/floor-3", "a/floor-4"]
    # Each leg is a chain from where the last one ended.
    assert [leg[0] for leg in legs] == ["a/floor-0", "a/floor-1", "a/floor-3"]
    assert pending == set()


def test_the_patrol_is_the_same_twice() -> None:
    spots = line_spots(6)
    edges = walk_edges(open_grid(16, 1), spots)
    cover = {"a/floor-5", "a/floor-2", "a/floor-4"}
    assert list(patrol(edges, "a/floor-0", set(cover))) == list(
        patrol(edges, "a/floor-0", set(cover))
    )


def test_what_the_caller_takes_out_between_legs_is_never_walked_to() -> None:
    # The set is the caller's: the search drops a cover spot whose targets
    # were all seen on the way, the vacuum drops the spots it drove through.
    spots = line_spots(6)
    edges = walk_edges(open_grid(16, 1), spots)
    pending = {"a/floor-2", "a/floor-4", "a/floor-5"}
    reached = []
    for leg in patrol(edges, "a/floor-0", pending):
        reached.append(leg[-1])
        pending.discard("a/floor-4")
    assert reached == ["a/floor-2", "a/floor-5"]


def test_a_start_off_the_graph_is_named_not_blamed_on_the_bake() -> None:
    spots = line_spots(3)
    edges = walk_edges(open_grid(16, 1), spots)
    with pytest.raises(ValueError, match="z/floor-9"):
        list(patrol(edges, "z/floor-9", {"a/floor-2"}))


def test_a_cover_spot_off_the_graph_is_a_named_refusal() -> None:
    spots = line_spots(3)
    edges = walk_edges(open_grid(16, 1), spots)
    with pytest.raises(ValueError, match="z/floor-9"):
        list(patrol(edges, "a/floor-0", {"z/floor-9"}))


def test_the_search_without_a_goal_reaches_everything_with_a_goal_stops_there() -> None:
    spots = line_spots(6)
    edges = walk_edges(open_grid(16, 1), spots)
    walked, chains = paths(edges, "a/floor-0")
    assert set(walked) == set(spots)
    assert (chains["a/floor-5"][0], chains["a/floor-5"][-1]) == ("a/floor-0", "a/floor-5")
    aimed, _ = paths(edges, "a/floor-0", toward=(spots, "a/floor-2"))
    assert "a/floor-2" in aimed and "a/floor-5" not in aimed


# -- first sight -----------------------------------------------------------------


def test_identify_within_scales_with_the_width() -> None:
    # A 2 m sofa is identifiable from across a room; a drink can from just over
    # half a metre. Twenty-seven pixels at 1920 across is 5 degrees — measured
    # up from a 16-pixel guess by the first live searches.
    assert identify_within(0.055) == pytest.approx(0.63, abs=0.01)
    assert identify_within(2.0) > 20.0


def test_the_walk_ends_at_the_first_chain_spot_that_sees_the_thing() -> None:
    spots = line_spots(8)
    edges = walk_edges(open_grid(24, 1), spots)
    chain, _ = shortest_path(spots, edges, "a/floor-0", "a/floor-7")
    assert len(chain) > 3  # the leg matters: the can must not wait for the end
    # A drink can beside the chain's middle: identifiable within ~0.63 m, so
    # the walk ends there — at a chain spot, which is the granularity the whole
    # design promises, and before the last one.
    mid = chain[len(chain) // 2]
    can = (spots[mid][0] + 0.1, spots[mid][1], 0.8)
    nav = nav_over(spots, [*spots, "a/surface-0"])
    hit = first_sight_on(nav, spots, chain, "a/surface-0", can, width_m=0.055)
    assert hit is not None
    index, spot = hit
    assert chain[index] == spot
    assert index < len(chain) - 1
    # And no earlier chain spot was within the identify distance.
    import math

    for earlier in chain[:index]:
        assert math.dist(spots[earlier][:2], can[:2]) > identify_within(0.055)


def test_a_thing_too_small_to_identify_is_found_from_the_nearest_spot_that_sees_it() -> None:
    # A drink can 0.9 m off the line: every chain spot is past its ~0.63 m
    # identify range, so `first_sight_on` walks past it. It is there and in
    # plain sight, so the search stops where it was closest.
    spots = line_spots(8)
    edges = walk_edges(open_grid(24, 1), spots)
    chain, _ = shortest_path(spots, edges, "a/floor-0", "a/floor-7")
    mid = chain[len(chain) // 2]
    can = (spots[mid][0], spots[mid][1] + 0.9, 0.8)
    nav = nav_over(spots, [*spots, "a/surface-0"])
    assert first_sight_on(nav, spots, chain, "a/surface-0", can, width_m=0.055) is None
    assert nearest_sight_on(nav, spots, chain, "a/surface-0", can) == (
        pytest.approx(0.9),
        chain.index(mid),
        mid,
    )


def test_a_thing_no_chain_spot_sees_has_no_nearest_sight() -> None:
    spots = line_spots(4)
    edges = walk_edges(open_grid(24, 1), spots)
    chain, _ = shortest_path(spots, edges, "a/floor-0", "a/floor-3")
    targets = [*spots, "a/surface-0"]
    walled = nav_over(
        spots,
        targets,
        sights=pack_sights({name: set(spots) for name in spots}, tuple(sorted(targets))),
    )
    assert nearest_sight_on(walled, spots, chain, "a/surface-0", (1.0, 0.5, 0.8)) is None


def test_a_thing_the_table_hides_is_not_seen_from_the_route() -> None:
    # The 7 cm target sits 0.75 m from the chain's last spot — inside its
    # ~0.80 m identify range — so only the sight table decides. The same
    # setup with a full table sees it, which is what proves the table is doing
    # the work and not the distance cutoff.
    spots = line_spots(4)
    edges = walk_edges(open_grid(24, 1), spots)
    chain, _ = shortest_path(spots, edges, "a/floor-0", "a/floor-3")
    hidden_at = (2.375, 0.125, 0.2)
    targets = [*spots, "a/surface-0"]
    ordered = tuple(sorted(targets))
    walled = nav_over(
        spots,
        targets,
        sights=pack_sights({name: set(spots) for name in spots}, ordered),
    )
    open_floor = nav_over(spots, targets)
    assert first_sight_on(walled, spots, chain, "a/surface-0", hidden_at, width_m=0.07) is None
    assert (
        first_sight_on(open_floor, spots, chain, "a/surface-0", hidden_at, width_m=0.07) is not None
    )


def test_the_shipped_house_walks_end_to_end() -> None:
    """Bathroom to dining room across the real graph, and a full patrol order —
    skipped where the house is not baked."""
    from ludius.house.spec import HouseSpec
    from ludius.house.store import HouseStore

    spec = HouseSpec(version="1.19.0", seed=0, variant="singleroom")
    store = HouseStore()
    if not store.is_baked(spec):
        pytest.skip(f"house {spec.key} is not baked on this machine")
    house = store.load(spec)
    nav = house.nav
    places = house.places
    spots = {f"{r.name}/{a.name}": a.at for r in places.rooms for a in r.of_kind("floor")}

    chain, length = shortest_path(spots, nav.edges, "bathroom/floor-0", "dining-room/floor-0")
    assert chain[0] == "bathroom/floor-0" and chain[-1] == "dining-room/floor-0"
    assert 5.0 < length < 40.0  # a real walk across a real house, not a teleport

    pending = set(nav.cover) - {"living-room/floor-0"}
    legs = list(patrol(nav.edges, "living-room/floor-0", pending))
    assert sorted(leg[-1] for leg in legs) == sorted(set(nav.cover) - {"living-room/floor-0"})
