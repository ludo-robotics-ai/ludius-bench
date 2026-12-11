"""A fixed prop occupies space even though it is not an episode thing, and a
placed thing occupies its own footprint, turned the way it rests."""

import math

import pytest
from sights import open_sights
from test_place import HELD, sim
from test_walk import world as desk_world

from ludius.house.objects import FurnitureCard, Objects
from ludius.house.places import Anchor
from ludius.scene import ThingInScene
from ludius.scene.model import spot_yaw
from ludius.simulator.commands.resting import resting_yaw
from ludius.things.kinds import ThingKind
from ludius.things.looks import KindLook


@pytest.mark.parametrize("blocked_count", [1, 3])
def test_place_avoids_fixed_props_and_preserves_hand_when_full(tmp_path, blocked_count):
    world = desk_world(tmp_path, ["desk"])
    anchors = world.places.room("hall").of_kind("surface")
    props = []
    for i, anchor in enumerate(anchors[:blocked_count]):
        x, y, z = anchor.at
        props.append(
            FurnitureCard(
                id=f"fixed-cup-{i}",
                kind="cup",
                room="hall",
                box_lo=(x - 0.04, y - 0.04, z),
                box_hi=(x + 0.04, y + 0.04, z + 0.1),
                against_wall=False,
                looks="A fixed white cup on the desk.",
            )
        )
    # Reach is checked against the sight table, so a fixed prop the arm may
    # aim at has to be a sight target like every other card.
    sight_targets, sights = open_sights(
        world.spots(), [*world.nav.sight_targets, *(prop.id for prop in props)]
    )
    world = world.model_copy(
        update={
            "objects": world.objects.model_copy(update={"cards": (*world.objects.cards, *props)}),
            "nav": world.nav.model_copy(update={"sight_targets": sight_targets, "sights": sights}),
        }
    )
    simulator = sim(tmp_path, world, {"cup-0": HELD}, {"right": "cup-0"})
    simulator.issue("place", {"target": "the desk"})
    result = simulator.advance()
    if blocked_count == 1:
        assert result.output == "success"
        assert simulator.scene.things["cup-0"].at == "surface-1"
    else:
        assert result.output == "no_room"
        assert simulator.scene.robot.holding == {"right": "cup-0"}


def _card(lo, hi):
    return FurnitureCard(
        id="knife", kind="knife", room="kitchen", box_lo=lo, box_hi=hi, against_wall=False
    )


SPOT = Anchor(name="surface-0", kind="surface", at=(0.0, 0.0, 0.7), clear_m=0.1, source="counter")


def test_a_long_thing_is_tested_by_its_own_footprint_not_a_square_of_its_length():
    # 0.1 x 0.7, as the spot turns it: a knife 0.25 m off its long side
    # clears the real rectangle and sits inside a 0.7 m square.
    umbrella = ThingKind(footprint_m=(0.1, 0.7), height_m=0.1)
    first = spot_yaw("kitchen", "surface-0")
    side = (0.25 * math.cos(first), 0.25 * math.sin(first))
    knife = _card((side[0] - 0.01, side[1] - 0.01, 0.7), (side[0] + 0.01, side[1] + 0.01, 0.72))
    assert max(abs(side[0]), abs(side[1])) < 0.35
    assert (
        resting_yaw("kitchen", SPOT, umbrella, Objects(house_key="k", cards=(knife,)), []) == first
    )


def test_the_spot_s_own_yaw_comes_first_and_a_turn_is_taken_only_when_it_collides():
    thing = ThingKind(footprint_m=(0.1, 0.7), height_m=0.1)
    nothing = Objects(house_key="k", cards=())
    assert resting_yaw("kitchen", SPOT, thing, nothing, []) == spot_yaw("kitchen", "surface-0")
    # A prop across the spot's own long axis forces a turn.
    first = spot_yaw("kitchen", "surface-0")
    ahead = (-0.3 * math.sin(first), 0.3 * math.cos(first))
    prop = _card((ahead[0] - 0.02, ahead[1] - 0.02, 0.7), (ahead[0] + 0.02, ahead[1] + 0.02, 0.8))
    yaw = resting_yaw("kitchen", SPOT, thing, Objects(house_key="k", cards=(prop,)), [])
    assert yaw is not None and yaw != first


def test_a_spot_ringed_by_props_has_no_yaw():
    thing = ThingKind(footprint_m=(0.3, 0.3), height_m=0.1)
    ring = Objects(house_key="k", cards=(_card((-0.2, -0.2, 0.7), (0.2, 0.2, 0.9)),))
    assert resting_yaw("kitchen", SPOT, thing, ring, []) is None


def test_place_rests_the_thing_at_the_yaw_it_found_room_at(tmp_path):
    world = desk_world(tmp_path, ["desk"])
    simulator = sim(tmp_path, world, {"cup-0": HELD}, {"right": "cup-0"})
    simulator.issue("place", {"target": "the desk"})
    assert simulator.advance().output == "success"
    cup = simulator.scene.things["cup-0"]
    assert cup.yaw == spot_yaw(cup.place, cup.at)


PLATE = ThingKind(footprint_m=(0.25, 0.25), height_m=0.03)
CUP = ThingKind(footprint_m=(0.1, 0.1), height_m=0.1)
NOTHING = Objects(house_key="k", cards=())


def test_a_thing_resting_beside_the_spot_keeps_off_what_would_overlap_it():
    # A 0.2 m square cup resting 0.2 m away: a cup still fits beside it at any
    # turn, a plate at none.
    beside = [((0.2, 0.0, 0.1, 0.1, 0.0), (0.7, 0.8))]
    assert resting_yaw("kitchen", SPOT, CUP, NOTHING, beside) is not None
    assert resting_yaw("kitchen", SPOT, PLATE, NOTHING, beside) is None


def test_a_thing_resting_higher_up_is_not_beside_the_spot():
    shelf = [((0.2, 0.0, 0.1, 0.1, 0.0), (1.2, 1.3))]
    assert resting_yaw("kitchen", SPOT, PLATE, NOTHING, shelf) is not None


def test_a_resting_thing_takes_the_room_of_its_own_turn():
    # A 0.6 m long thing centred 0.3 m off the spot: along x it reaches the
    # spot, turned a quarter it stands clear.
    along = [((0.3, 0.0, 0.3, 0.05, 0.0), (0.7, 0.8))]
    across = [((0.3, 0.0, 0.3, 0.05, math.pi / 2), (0.7, 0.8))]
    assert resting_yaw("kitchen", SPOT, CUP, NOTHING, along) is None
    assert resting_yaw("kitchen", SPOT, CUP, NOTHING, across) is not None


def test_place_keeps_a_plate_off_a_spot_beside_a_resting_plate(tmp_path):
    world = desk_world(tmp_path, ["desk"])
    room = world.places.room("hall")
    first = room.anchor("surface-0").at
    # Every other spot of the desk 0.15 m from the first, the way a spot moved
    # clear of a piece can sit closer than the widest thing.
    close = tuple(
        a.model_copy(update={"at": (first[0] + 0.15, first[1], first[2])})
        if a.kind == "surface" and a.name != "surface-0"
        else a
        for a in room.anchors
    )
    rooms = tuple(
        r.model_copy(update={"anchors": close}) if r.name == "hall" else r
        for r in world.places.rooms
    )
    world = world.model_copy(
        update={
            "places": world.places.model_copy(update={"rooms": rooms}),
            "thing_kinds": {**world.thing_kinds, "plate": PLATE},
            "kind_looks": {
                **world.kind_looks,
                "plate": KindLook(label="plate", looks="A white plate."),
            },
        }
    )
    things = {
        "plate-1": ThingInScene(kind="plate", place="hall", at="surface-0"),
        "plate-0": ThingInScene(kind="plate", place=None, at=None),
    }
    simulator = sim(tmp_path, world, things, {"right": "plate-0"})
    simulator.issue("place", {"target": "the desk"})
    assert simulator.advance().output == "no_room"
    assert simulator.scene.robot.holding == {"right": "plate-0"}
