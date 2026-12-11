"""The furniture cards: what a sentence will be matched against.

All pure — the bake measures the boxes out of the `.blend` once, and everything
here runs on hand-built cards. `looks` is absent on purpose: it arrives with
the thumbnail-and-VLM step, and a card without it is already enough for sizes,
rooms and relations.
"""

from __future__ import annotations

import json

import pytest

from ludius.house.bake.cards import beside
from ludius.house.objects import OBJECTS_SCHEMA, FurnitureCard, Objects
from ludius.house.spec import HouseSpec
from ludius.house.store import load_versioned

SPEC = HouseSpec(version="1.19.0", seed=0, variant="singleroom")


def card(id_: str, lo, hi, **kw) -> FurnitureCard:
    defaults = {"kind": "sofa", "room": "living-room", "against_wall": False}
    return FurnitureCard(id=id_, box_lo=lo, box_hi=hi, **{**defaults, **kw})


# -- the card ------------------------------------------------------------------


def test_size_and_centre_come_off_the_box() -> None:
    sofa = card("SofaFactory(1).spawn_asset(2)", (1.0, 2.0, 0.1), (3.0, 3.0, 1.2))
    assert sofa.size_m == (2.0, 1.1)  # widest horizontal extent, and height
    assert sofa.at == (2.0, 2.5, 0.65)


def test_a_box_inside_out_is_refused() -> None:
    with pytest.raises(ValueError, match="box"):
        card("SofaFactory(1).spawn_asset(2)", (3.0, 2.0, 0.1), (1.0, 3.0, 1.2))


# -- beside ---------------------------------------------------------------------


def test_beside_is_edge_to_edge_and_symmetric() -> None:
    sofa = card("SofaFactory(1).spawn_asset(1)", (0.0, 0.0, 0.0), (2.0, 1.0, 1.0))
    table = card(
        "SideTableFactory(2).spawn_asset(2)", (2.3, 0.0, 0.0), (2.8, 0.5, 0.6), kind="side table"
    )
    far = card("SimpleDeskFactory(3).spawn_asset(3)", (8.0, 8.0, 0.0), (9.0, 9.0, 0.8), kind="desk")
    near = beside((sofa, table, far))
    assert near[sofa.id] == (table.id,)
    assert near[table.id] == (sofa.id,)
    assert near[far.id] == ()


def test_a_ceiling_light_is_not_beside_the_rug_under_it() -> None:
    # The two overlap in x and y and are a room's height apart. "Beside" is a
    # word about standing next to something, and the gap is measured in three
    # dimensions so height separates them.
    rug = card("RugFactory(1).spawn_asset(1)", (0.0, 0.0, 0.14), (2.0, 2.0, 0.15), kind="rug")
    light = card(
        "CeilingLightFactory(2).spawn_asset(2)",
        (0.8, 0.8, 2.76),
        (1.2, 1.2, 2.84),
        kind="ceiling light",
    )
    near = beside((rug, light))
    assert near[rug.id] == () and near[light.id] == ()


def test_a_monitor_standing_on_the_desk_is_beside_it() -> None:
    desk = card(
        "SimpleDeskFactory(1).spawn_asset(1)", (0.0, 0.0, 0.14), (1.2, 0.6, 0.74), kind="desk"
    )
    monitor = card(
        "MonitorFactory(2).spawn_asset(2)", (0.4, 0.2, 0.74), (0.6, 0.5, 1.34), kind="monitor"
    )
    near = beside((desk, monitor))
    assert near[desk.id] == (monitor.id,)


def test_the_nearest_floor_is_measured_to_the_edge_not_the_corner() -> None:
    # A point just outside the long wall of a rectangle, mid-wall: the true
    # distance is to the edge (0.1), and the nearest vertex is metres away. A
    # vertex measure hands a window on this wall to whichever room has the
    # closer corner.
    from ludius.house.bake.cards import xy_reach

    room = [((0.0, 0.0), (10.0, 0.0), (10.0, 4.0)), ((0.0, 0.0), (10.0, 4.0), (0.0, 4.0))]
    assert xy_reach(room, (5.0, -0.1)) == pytest.approx(0.1)
    assert xy_reach(room, (5.0, 2.0)) == 0.0  # inside


def test_beside_ignores_a_pair_in_different_rooms() -> None:
    # Two boxes back to back through a wall are centimetres apart and a room
    # apart. "Beside" is a within-the-room word.
    a = card("SofaFactory(1).spawn_asset(1)", (0.0, 0.0, 0.0), (1.0, 1.0, 1.0), room="bedroom")
    b = card(
        "SimpleDeskFactory(2).spawn_asset(2)",
        (1.1, 0.0, 0.0),
        (2.0, 1.0, 0.8),
        kind="desk",
        room="kitchen",
    )
    near = beside((a, b))
    assert near[a.id] == () and near[b.id] == ()


# -- the file --------------------------------------------------------------------


def test_a_stale_objects_file_says_to_bake_again(tmp_path) -> None:
    objects = Objects(
        house_key=SPEC.key, cards=(card("SofaFactory(1).spawn_asset(1)", (0, 0, 0), (1, 1, 1)),)
    )
    raw = objects.model_dump(mode="json")
    raw["schema_version"] = OBJECTS_SCHEMA - 1
    p = tmp_path / "objects.json"
    p.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="Bake it again"):
        load_versioned(p, OBJECTS_SCHEMA, Objects, SPEC)


def test_a_current_objects_file_round_trips(tmp_path) -> None:
    objects = Objects(
        house_key=SPEC.key,
        cards=(
            card(
                "SofaFactory(1).spawn_asset(1)",
                (0, 0, 0),
                (1, 1, 1),
                besides=("SideTableFactory(2).spawn_asset(2)",),
            ),
            card(
                "SideTableFactory(2).spawn_asset(2)",
                (2, 0, 0),
                (3, 1, 1),
                kind="side table",
                against_wall=True,
                besides=("SofaFactory(1).spawn_asset(1)",),
            ),
        ),
    )
    p = tmp_path / "objects.json"
    p.write_text(objects.model_dump_json())
    back = load_versioned(p, OBJECTS_SCHEMA, Objects, SPEC)
    assert back == objects
    assert back.card("SideTableFactory(2).spawn_asset(2)").against_wall


def test_a_dangling_beside_is_refused() -> None:
    with pytest.raises(ValueError, match=r"names .*mug-3.* and no card has it"):
        Objects(
            house_key="k",
            cards=(
                card("SofaFactory(1).spawn_asset(1)", (0, 0, 0), (1, 1, 1), besides=("mug-3",)),
            ),
        )


def test_an_asymmetric_beside_is_refused() -> None:
    with pytest.raises(ValueError, match="not beside"):
        Objects(
            house_key="k",
            cards=(
                card(
                    "SofaFactory(1).spawn_asset(1)",
                    (0, 0, 0),
                    (1, 1, 1),
                    besides=("SideTableFactory(2).spawn_asset(2)",),
                ),
                card(
                    "SideTableFactory(2).spawn_asset(2)",
                    (1.1, 0, 0),
                    (2, 1, 1),
                    kind="side table",
                ),
            ),
        )


def test_a_card_beside_itself_is_refused() -> None:
    with pytest.raises(ValueError, match="itself"):
        Objects(
            house_key="k",
            cards=(
                card(
                    "SofaFactory(1).spawn_asset(1)",
                    (0, 0, 0),
                    (1, 1, 1),
                    besides=("SofaFactory(1).spawn_asset(1)",),
                ),
            ),
        )


def test_two_cards_with_one_id_are_refused() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        Objects(
            house_key="k",
            cards=(
                card("SofaFactory(1).spawn_asset(1)", (0, 0, 0), (1, 1, 1)),
                card("SofaFactory(1).spawn_asset(1)", (2, 0, 0), (3, 1, 1)),
            ),
        )


def test_duplicate_ids_report_as_duplicates_even_with_broken_besides() -> None:
    # The duplicate is the root cause; a symmetry message would point past it.
    with pytest.raises(ValueError, match="duplicate"):
        Objects(
            house_key="k",
            cards=(
                card("SofaFactory(1).spawn_asset(1)", (0, 0, 0), (1, 1, 1)),
                card(
                    "SofaFactory(1).spawn_asset(1)",
                    (2, 0, 0),
                    (3, 1, 1),
                    besides=("SofaFactory(1).spawn_asset(1)",),
                ),
            ),
        )


def test_looks_and_their_provenance_arrive_together() -> None:
    # A sentence with no model behind it, or a model with no sentences, is a
    # provenance hole: nobody can say what worded the catalogue.
    with pytest.raises(ValueError, match="provenance"):
        Objects(
            house_key="k",
            cards=(card("SofaFactory(1).spawn_asset(1)", (0, 0, 0), (1, 1, 1), looks="A sofa."),),
        )
    with pytest.raises(ValueError, match="provenance"):
        Objects(
            house_key="k",
            looks_model="gpt-4o-mini",
            looks_prompt=1,
            cards=(card("SofaFactory(1).spawn_asset(1)", (0, 0, 0), (1, 1, 1)),),
        )


def test_a_half_set_provenance_is_torn_even_with_no_sentences() -> None:
    with pytest.raises(ValueError, match="both"):
        Objects(
            house_key="k",
            looks_model="gpt-4o-mini",
            cards=(card("SofaFactory(1).spawn_asset(1)", (0, 0, 0), (1, 1, 1)),),
        )


def test_an_unknown_card_is_named_in_the_error() -> None:
    objects = Objects(house_key="k", cards=())
    with pytest.raises(KeyError, match="mug-3"):
        objects.card("mug-3")


def test_the_shipped_houses_cards_hold_together() -> None:
    """Read back off the real file, skipped where the house is not baked."""
    from ludius.house.store import HouseStore

    spec = SPEC
    if not HouseStore().is_baked(spec):
        pytest.skip(f"house {spec.key} is not baked on this machine")
    objects = HouseStore().load(spec).objects
    rooms = {"bathroom", "bedroom", "dining-room", "kitchen", "living-room"}
    ids = {c.id for c in objects.cards}
    for c in objects.cards:
        assert c.room in rooms
        assert c.size_m[0] > 0 and c.size_m[1] > 0
        # besides is symmetric and never dangles.
        for other in c.besides:
            assert other in ids
            assert c.id in objects.card(other).besides
    # The one sofa is where the renderer put a seat on it.
    sofa = [c for c in objects.cards if c.kind == "sofa"]
    assert len(sofa) == 1 and sofa[0].room == "living-room"
