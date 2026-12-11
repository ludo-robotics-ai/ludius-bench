"""The walk grid, the sight table, the edges and the patrol cover.

All pure: the bake rasterises the house into `nav.json` once, and everything
here runs on hand-built grids and tables so the suite never opens a `.blend`.
The rays that fill a real table are the bake's own and are exercised against
the baked houses at the bottom, not simulated here.
"""

from __future__ import annotations

import pytest

from ludius.house.bake.nav import assemble, connected
from ludius.house.body import ROBOT_EYE_M
from ludius.house.nav import (
    NAV_SCHEMA,
    Nav,
    NavGrid,
    pack_card_sight_samples,
    pack_sights,
    patrol_cover,
    walk_edges,
)
from ludius.house.places import Anchor, Places, Room
from ludius.house.spec import HouseSpec
from ludius.house.store import load_versioned

SPEC = HouseSpec(version="1.19.0", seed=0, variant="singleroom")


def grid(walk: list[str], step: float = 0.25) -> NavGrid:
    return NavGrid(
        x0=0.0,
        y0=0.0,
        step=step,
        nx=len(walk[0]),
        ny=len(walk),
        walk=tuple(walk),
    )


def open_grid(nx: int, ny: int, step: float = 0.25) -> NavGrid:
    return grid(["1" * nx] * ny, step)


def nav_with(sees: dict[str, set[str]], targets: tuple[str, ...]) -> Nav:
    return Nav(
        house_key="k",
        sight_m=1.0,
        eye_m=ROBOT_EYE_M,
        grid=open_grid(2, 2),
        edges=(),
        cover=(),
        sight_targets=targets,
        sights=pack_sights(sees, targets),
        card_sight_targets=(),
        card_sight_samples={},
    )


# -- the grid itself ---------------------------------------------------------


def test_a_walk_edge_does_not_depend_on_which_spot_is_named_first() -> None:
    """A segment through a cell corner visits different cells forwards and
    backwards; the edge must be one answer whatever the spots are called."""
    from ludius.house.nav import walk_edges

    # A blocked cell touching the corner (0.25, 0.25) on one side only.
    g = grid(["1111", "1011", "1111", "1111"])
    a, b = (0.25, 0.25, 0.0), (0.5, 0.0, 0.0)
    forwards = walk_edges(g, {"hall/floor-0": a, "hall/floor-1": b})
    backwards = walk_edges(g, {"hall/floor-1": a, "hall/floor-0": b})
    assert len(forwards) == len(backwards)
    # And over every pair of corner points of a grid with scattered blocks,
    # under a rename that reverses every name order: one edge set by position.
    g = grid(["1101", "1011", "0111", "1110"])
    points = [(x * 0.25, y * 0.25, 0.0) for x in range(4) for y in range(4)]
    named = {f"hall/floor-{i}": p for i, p in enumerate(points)}
    renamed = {f"hall/floor-{99 - i}": p for i, p in enumerate(points)}

    def by_position(spots, edges):
        return {tuple(sorted((spots[e.a][:2], spots[e.b][:2]))) for e in edges}

    assert by_position(named, walk_edges(g, named)) == by_position(renamed, walk_edges(g, renamed))


def test_a_ragged_walk_row_is_refused() -> None:
    with pytest.raises(ValueError, match="row"):
        grid(["111", "11"])


def test_walkable_reads_the_bitmap_and_outside_is_not_walkable() -> None:
    g = grid(["101"])
    assert g.walkable(0.1, 0.1)
    assert not g.walkable(0.35, 0.1)  # the '0' cell
    assert not g.walkable(-1.0, 0.1)  # off the grid entirely


# -- the sight table ---------------------------------------------------------


def test_sees_reads_the_packed_row_back() -> None:
    targets = ("a/floor-0", "a/surface-0", "card-1")
    nav = nav_with({"a/floor-0": {"a/floor-0", "card-1"}}, targets)
    assert nav.sees("a/floor-0", "a/floor-0")
    assert nav.sees("a/floor-0", "card-1")
    assert not nav.sees("a/floor-0", "a/surface-0")


def test_card_sample_masks_round_trip_and_must_agree_with_visibility() -> None:
    target = "card-1"
    base = nav_with({"a/floor-0": {target}}, (target,))
    data = {
        **base.model_dump(),
        "card_sight_targets": (target,),
        "card_sight_samples": pack_card_sight_samples({"a/floor-0": {target: 0b001100}}, (target,)),
    }
    nav = Nav.model_validate(data)
    assert nav.card_samples("a/floor-0", target) == 0b001100
    data["card_sight_samples"] = {"a/floor-0": "0"}
    with pytest.raises(ValueError, match="disagree"):
        Nav.model_validate(data)


def test_an_unknown_target_is_a_crash_not_a_hidden() -> None:
    nav = nav_with({"a/floor-0": set()}, ("a/floor-0",))
    with pytest.raises(KeyError, match="not a sight target"):
        nav.sees("a/floor-0", "b/floor-9")


def test_an_unknown_spot_is_a_crash_too() -> None:
    nav = nav_with({"a/floor-0": set()}, ("a/floor-0",))
    with pytest.raises(KeyError, match="no sight row"):
        nav.sees("b/floor-0", "a/floor-0")


def test_answering_sight_questions_does_not_change_what_a_nav_is() -> None:
    # Nav is frozen and compares by value; the decode caches must live outside
    # the model, or two identical navs stop being equal once one has answered.
    targets = ("a/floor-0", "card-1")
    one = nav_with({"a/floor-0": {"a/floor-0"}}, targets)
    other = nav_with({"a/floor-0": {"a/floor-0"}}, targets)
    assert one.sees("a/floor-0", "a/floor-0")
    assert one == other


def test_packing_a_name_the_columns_do_not_know_is_a_crash() -> None:
    with pytest.raises(KeyError):
        pack_sights({"a/floor-0": {"ghost"}}, ("a/floor-0",))


def test_a_row_that_is_not_hex_fails_at_load_not_at_the_first_question() -> None:
    with pytest.raises(ValueError, match="not hex"):
        Nav(
            house_key="k",
            sight_m=1.0,
            eye_m=ROBOT_EYE_M,
            grid=open_grid(2, 2),
            edges=(),
            cover=(),
            sight_targets=("a/floor-0",),
            sights={"a/floor-0": "not-hex!"},
            card_sight_targets=(),
            card_sight_samples={},
        )


def test_a_row_with_bits_beyond_the_targets_fails_at_load() -> None:
    with pytest.raises(ValueError, match="beyond"):
        Nav(
            house_key="k",
            sight_m=1.0,
            eye_m=ROBOT_EYE_M,
            grid=open_grid(2, 2),
            edges=(),
            cover=(),
            sight_targets=("a/floor-0",),
            sights={"a/floor-0": "ff"},
            card_sight_targets=(),
            card_sight_samples={},
        )


def test_a_duplicated_sight_target_fails_at_load() -> None:
    # Two columns with one name would silently collapse onto one bit and
    # answer plausibly for the wrong reason — the exact failure mode the
    # loud-lookup design exists to prevent.
    with pytest.raises(ValueError, match="twice"):
        Nav(
            house_key="k",
            sight_m=1.0,
            eye_m=ROBOT_EYE_M,
            grid=open_grid(2, 2),
            edges=(),
            cover=(),
            sight_targets=("a/floor-0", "a/floor-0"),
            sights={"a/floor-0": "1"},
            card_sight_targets=(),
            card_sight_samples={},
        )


def test_a_cover_spot_with_no_sight_row_fails_at_load() -> None:
    with pytest.raises(ValueError, match="no sight row"):
        Nav(
            house_key="k",
            sight_m=1.0,
            eye_m=ROBOT_EYE_M,
            grid=open_grid(2, 2),
            edges=(),
            cover=("a/floor-9",),
            sight_targets=("a/floor-0",),
            sights={"a/floor-0": "1"},
            card_sight_targets=(),
            card_sight_samples={},
        )


# -- edges -------------------------------------------------------------------


def test_two_spots_with_open_floor_between_them_are_joined() -> None:
    g = open_grid(8, 1)
    spots = {"a/floor-0": (0.125, 0.125, 0.0), "a/floor-1": (1.125, 0.125, 0.0)}
    edges = walk_edges(g, spots)
    assert [(e.a, e.b) for e in edges] == [("a/floor-0", "a/floor-1")]
    assert edges[0].d_m == pytest.approx(1.0)


def test_a_blocked_cell_between_two_spots_breaks_the_edge() -> None:
    g = grid(["11011"])
    spots = {"a/floor-0": (0.125, 0.125, 0.0), "a/floor-1": (1.125, 0.125, 0.0)}
    assert walk_edges(g, spots) == ()


def test_spots_too_far_apart_are_not_joined_directly() -> None:
    g = open_grid(20, 1)
    spots = {"a/floor-0": (0.125, 0.125, 0.0), "a/floor-1": (4.125, 0.125, 0.0)}
    assert walk_edges(g, spots) == ()


def test_an_edge_is_written_once_with_its_ends_in_order() -> None:
    g = open_grid(8, 1)
    spots = {"b/floor-0": (1.125, 0.125, 0.0), "a/floor-0": (0.125, 0.125, 0.0)}
    edges = walk_edges(g, spots)
    assert len(edges) == 1
    assert edges[0].a < edges[0].b


# -- connectivity ------------------------------------------------------------


def test_a_split_graph_names_the_smaller_piece() -> None:
    spots = {
        "a/floor-0": (0.0, 0.0, 0.0),
        "a/floor-1": (0.5, 0.0, 0.0),
        "b/floor-0": (9.0, 9.0, 0.0),
    }
    g = open_grid(4, 4)
    edges = walk_edges(g, {k: spots[k] for k in ("a/floor-0", "a/floor-1")})
    with pytest.raises(ValueError, match="b/floor-0"):
        connected(spots, edges)


def test_a_joined_graph_passes() -> None:
    g = open_grid(8, 1)
    spots = {"a/floor-0": (0.125, 0.125, 0.0), "a/floor-1": (1.125, 0.125, 0.0)}
    connected(spots, walk_edges(g, spots))


def test_components_come_largest_first() -> None:
    # Two spots walk to each other; the far one is a pocket of its own. A
    # furnished house pens floor off behind its sofas, and the bake drops the
    # pocket rather than failing — so the pieces come sized, biggest first.
    from ludius.house.nav import walk_components

    spots = {
        "a/floor-0": (0.0, 0.0, 0.0),
        "a/floor-1": (0.5, 0.0, 0.0),
        "b/floor-0": (9.0, 9.0, 0.0),
    }
    g = open_grid(4, 4)
    edges = walk_edges(g, {k: spots[k] for k in ("a/floor-0", "a/floor-1")})
    pieces = walk_components(spots, edges)
    assert pieces == [{"a/floor-0", "a/floor-1"}, {"b/floor-0"}]


def test_tied_components_come_in_name_order() -> None:
    # Two pieces of one spot each: the tie breaks on sorted names, so the
    # bake's "largest first" pick is the same on every machine. A tie that
    # actually holds whole rooms is not decided here at all — the bake crashes
    # when a room keeps no reachable floor spot, whichever side won.
    from ludius.house.nav import walk_components

    spots = {"b/floor-0": (9.0, 9.0, 0.0), "a/floor-0": (0.0, 0.0, 0.0)}
    pieces = walk_components(spots, ())
    assert pieces == [{"a/floor-0"}, {"b/floor-0"}]


# -- the patrol cover --------------------------------------------------------


def test_the_cover_sees_every_target_and_prefers_the_spot_that_sees_two() -> None:
    stand = {
        "a/floor-0": (0.375, 0.375, 0.0),
        "a/floor-1": (1.625, 1.625, 0.0),
    }
    targets = {
        "a/surface-0": (0.375, 1.125, 0.8),
        "a/surface-1": (1.125, 0.375, 0.8),
        **stand,
    }
    # floor-0 has clear lines to everything; floor-1 only to itself and one
    # surface — but the radius is what keeps floor-1 from seeing floor-0.
    sees = {
        "a/floor-0": set(targets),
        "a/floor-1": {"a/floor-1", "a/surface-1", "a/floor-0"},
    }
    cover = patrol_cover(stand, targets, sees, sight_m=1.0)
    assert cover[0] == "a/floor-0"
    seen = set()
    for spot in cover:
        ex, ey, _ez = stand[spot]
        for tid, t in targets.items():
            if (t[0] - ex) ** 2 + (t[1] - ey) ** 2 <= 1.0**2 and tid in sees[spot]:
                seen.add(tid)
    assert seen == set(targets)


def test_a_clear_line_beyond_the_radius_is_not_cover() -> None:
    # The table says the far surface is seen; the cup-priced radius says it is
    # not identifiable from there, so the cover must not lean on that line.
    stand = {"a/floor-0": (0.125, 0.125, 0.0)}
    targets = {"a/surface-0": (3.125, 0.125, 0.8), **stand}
    sees = {"a/floor-0": {"a/floor-0", "a/surface-0"}}
    with pytest.raises(ValueError, match="a/surface-0"):
        patrol_cover(stand, targets, sees, sight_m=1.0)


def test_a_target_nothing_can_see_is_a_loud_failure() -> None:
    stand = {"a/floor-0": (0.125, 0.125, 0.0)}
    targets = {"a/surface-0": (0.625, 0.125, 0.5), **stand}
    sees = {"a/floor-0": {"a/floor-0"}}  # the wall between them, as the bake measured
    with pytest.raises(ValueError, match="a/surface-0"):
        patrol_cover(stand, targets, sees, sight_m=1.0)


def test_the_cover_is_the_same_set_in_the_same_order_twice() -> None:
    stand = {f"a/floor-{i}": (0.375 + 0.5 * i, 0.375, 0.0) for i in range(4)}
    targets = dict(stand)
    sees = {name: set(stand) for name in stand}
    once = patrol_cover(stand, targets, sees, sight_m=1.0)
    again = patrol_cover(stand, targets, sees, sight_m=1.0)
    assert once == again


# -- the file ----------------------------------------------------------------


def test_an_old_nav_file_says_bake_it_again(tmp_path) -> None:
    nav = nav_with({}, ()).model_copy(update={"house_key": SPEC.key})
    raw = nav.model_dump(mode="json")
    raw["schema_version"] = NAV_SCHEMA - 1
    p = tmp_path / "nav.json"
    import json

    p.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="Bake it again"):
        load_versioned(p, NAV_SCHEMA, Nav, SPEC)


def test_a_current_nav_file_round_trips(tmp_path) -> None:
    nav = nav_with({"a/floor-0": {"a/floor-0"}}, ("a/floor-0", "card-1")).model_copy(
        update={"house_key": SPEC.key}
    )
    p = tmp_path / "nav.json"
    p.write_text(nav.model_dump_json())
    loaded = load_versioned(p, NAV_SCHEMA, Nav, SPEC)
    assert loaded == nav
    assert loaded.sees("a/floor-0", "a/floor-0")
    assert not loaded.sees("a/floor-0", "card-1")


def test_the_shipped_houses_nav_holds_together() -> None:
    """Read back off the real file, skipped where the house is not baked."""
    from ludius.house.store import HouseStore

    spec = SPEC
    store = HouseStore()
    if not store.is_baked(spec):
        pytest.skip(f"house {spec.key} is not baked on this machine")
    house = store.load(spec)
    nav = house.nav
    places = house.places
    stand = {f"{r.name}/{a.name}": a.at for r in places.rooms for a in r.of_kind("floor")}
    # One piece: every spot reachable from every other.
    connected(stand, nav.edges)
    # Every edge names spots that exist, and the cover stands on floor spots.
    for e in nav.edges:
        assert e.a in stand and e.b in stand
    assert nav.cover and all(spot in stand for spot in nav.cover)
    # Every anchor has a sight column and every stand spot a row — the table
    # covers everything the world can put somewhere.
    columns = set(nav.sight_targets)
    for r in places.rooms:
        for a in r.anchors:
            assert f"{r.name}/{a.name}" in columns
    for spot in stand:
        assert spot in nav.sights
    # Every surface that survived the bake is seen from some stand spot within
    # the priced radius — the bake's own filter, read back off the table.
    import math

    for r in places.rooms:
        for a in r.of_kind("surface"):
            key = f"{r.name}/{a.name}"
            assert any(
                math.hypot(a.at[0] - x, a.at[1] - y) <= nav.sight_m and nav.sees(spot, key)
                for spot, (x, y, _z) in stand.items()
            ), f"{key} survived the bake but nothing sees it"


# -- assembling the file from places -----------------------------------------


def test_assemble_joins_the_floor_spots_and_covers_the_surface() -> None:
    places = Places(
        house_key="k",
        rooms=(
            Room(
                name="den",
                floor_area_m2=4.0,
                anchors=(
                    Anchor(name="floor-0", kind="floor", at=(0.375, 0.375, 0.0), clear_m=0.9),
                    Anchor(name="floor-1", kind="floor", at=(1.375, 0.375, 0.0), clear_m=0.5),
                    Anchor(
                        name="surface-0",
                        kind="surface",
                        # 0.56 m from either floor spot: inside SEARCH_SIGHT_M.
                        at=(0.875, 0.625, 0.8),
                        clear_m=0.1,
                        source="SimpleDeskFactory(1).spawn_asset(1)",
                    ),
                ),
            ),
        ),
    )
    keys = ("den/floor-0", "den/floor-1", "den/surface-0")
    sees = {"den/floor-0": set(keys), "den/floor-1": set(keys)}
    samples = {
        "den/floor-0": {"SimpleDeskFactory(1).spawn_asset(1)": 0},
        "den/floor-1": {"SimpleDeskFactory(1).spawn_asset(1)": 0},
    }
    nav = assemble(
        "k", open_grid(8, 8), places, ("SimpleDeskFactory(1).spawn_asset(1)",), sees, samples
    )
    assert nav.house_key == "k"
    assert {e.a for e in nav.edges} | {e.b for e in nav.edges} == {"den/floor-0", "den/floor-1"}
    assert nav.cover and all(spot.startswith("den/floor-") for spot in nav.cover)
    assert "SimpleDeskFactory(1).spawn_asset(1)" in nav.sight_targets


def test_assemble_refuses_a_table_missing_a_stand_spot() -> None:
    places = Places(
        house_key="k",
        rooms=(
            Room(
                name="den",
                floor_area_m2=4.0,
                anchors=(
                    Anchor(name="floor-0", kind="floor", at=(0.375, 0.375, 0.0), clear_m=0.9),
                ),
            ),
        ),
    )
    with pytest.raises(ValueError, match="no row"):
        assemble("k", open_grid(8, 8), places, (), {}, {})
