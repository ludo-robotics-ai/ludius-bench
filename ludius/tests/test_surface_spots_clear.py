"""A resting spot a piece on its top stands over moves to clear room on that top."""

import math

from ludius.house.bake.surfaces import MOVED_GAP_M, SURFACE_EDGE_M, _gap_m, clear_of_pieces
from ludius.house.places import Anchor

# A measured kitchen counter: a 1.70 x 0.65 m top whose three spots sit in a
# row, the first two on the sink set into it.
TOP = "KitchenCabinetFactory(647081277).spawn_asset(0)"
TOP_Z = 0.6982
SINK = ("SinkFactory(310956478).spawn_asset(0)", (-3.315, 0.115, 0.70), (-2.765, 0.565, 0.853))
MICROWAVE = ("MicrowaveFactory(52052623).spawn_asset(0)", (-2.15, 0.355, 0.70), (-1.67, 0.705, 1.0))
CABINET = (TOP, (-3.35, 0.08, 0.0), (-1.65, 0.73, 0.70))
LO, HI = (-3.35, 0.08), (-1.65, 0.73)


def counter_samples() -> dict[str, list[tuple[float, float, float, float]]]:
    rows = []
    for i in range(16):
        for j in range(5):
            x, y = LO[0] + SURFACE_EDGE_M + 0.1 * i, LO[1] + SURFACE_EDGE_M + 0.1 * j
            edge = min(x - LO[0], HI[0] - x, y - LO[1], HI[1] - y)
            rows.append((round(edge, 4), x, y, TOP_Z))
    return {TOP: rows}


def spot(i: int, x: float) -> Anchor:
    return Anchor(
        name=f"surface-{i}", kind="surface", at=(x, 0.4669, TOP_Z), clear_m=0.136, source=TOP
    )


def seen_everywhere(_at, _source) -> bool:
    return True


def test_spots_on_the_sink_move_clear_and_keep_name_and_clearance():
    kept = [spot(2, -3.2178), spot(3, -2.7475), spot(4, -2.2771)]
    out = clear_of_pieces(
        "kitchen", kept, counter_samples(), [CABINET, SINK, MICROWAVE], seen_everywhere
    )
    assert [a.name for a in out] == ["surface-2", "surface-3", "surface-4"]
    assert [a.clear_m for a in out] == [0.136, 0.136, 0.136]
    assert out[2] == kept[2]
    assert out[0].at != kept[0].at and out[1].at != kept[1].at
    for a in out:
        assert a.source == TOP
        assert LO[0] + SURFACE_EDGE_M - 1e-9 <= a.at[0] <= HI[0] - SURFACE_EDGE_M + 1e-9
        for _name, lo, hi in (SINK, MICROWAVE):
            assert _gap_m(a.at[0], a.at[1], lo, hi) >= SURFACE_EDGE_M
    for a in out:
        for b in out:
            if a is not b:
                assert math.dist(a.at[:2], b.at[:2]) >= MOVED_GAP_M


def test_a_spot_with_no_clear_room_on_its_top_stays():
    covering = ("TrayFactory(1).spawn_asset(0)", (-3.35, 0.08, 0.70), (-1.65, 0.73, 0.75))
    kept = [spot(2, -3.2178)]
    out = clear_of_pieces("kitchen", kept, counter_samples(), [CABINET, covering], seen_everywhere)
    assert out == kept


def test_a_piece_above_a_cups_height_is_not_on_the_top():
    shelf = ("ShelfFactory(1).spawn_asset(0)", (-3.35, 0.08, 1.20), (-1.65, 0.40, 1.25))
    kept = [spot(2, -3.2178)]
    assert (
        clear_of_pieces("kitchen", kept, counter_samples(), [CABINET, shelf], seen_everywhere)
        == kept
    )


def test_a_spot_moves_only_where_a_stand_spot_sees_it():
    kept = [spot(2, -3.2178), spot(4, -2.2771)]

    def seen_right_of_microwave_front(at, _source) -> bool:
        return at[0] > -2.0

    out = clear_of_pieces(
        "kitchen",
        kept,
        counter_samples(),
        [CABINET, SINK, MICROWAVE],
        seen_right_of_microwave_front,
    )
    assert out[0].at[0] > -2.0
    assert out[1] == kept[1]
