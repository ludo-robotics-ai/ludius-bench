"""Reject door metadata whose anchor names refer to distant physical positions."""

import pytest

from ludius.house.doors import Door, Doors
from ludius.house.places import Anchor, Places, Room
from ludius.house.store import _validate_door_bindings


@pytest.mark.parametrize("x,valid", [(0.5, True), (1.05, True), (4.5, False)])
def test_door_binding_uses_position_not_only_existing_anchor_name(x, valid):
    places = Places(
        house_key="test",
        rooms=(
            Room(
                name="hallway",
                floor_area_m2=10,
                anchors=(Anchor(name="floor-0", kind="floor", at=(x, 0, 0), clear_m=1),),
            ),
        ),
    )
    doors = Doors(
        house_key="test",
        leaves=(
            Door(
                id="entry",
                rooms=("hallway", None),
                approaches={"hallway": "hallway/floor-0"},
                reachable=("hallway/floor-0",),
                center=(0, 0, 1),
                half=(0.05, 0.5, 1),
                yaw=0,
                open_z=0,
                closed_z=1.57,
            ),
        ),
    )
    if valid:
        _validate_door_bindings(doors, places)
    else:
        with pytest.raises(ValueError, match="Rebake doors and places together"):
            _validate_door_bindings(doors, places)


@pytest.mark.parametrize("room,valid", [("entrance", True), ("kitchen", False)])
def test_an_inner_door_is_reached_from_the_entrance_zone_only(room, valid):
    """The entrance is carved out of the front door's room after the doors are
    measured, so an inner door of that room keeps a spot renamed into it."""
    places = Places(
        house_key="test",
        rooms=(
            Room(
                name=name,
                floor_area_m2=10,
                anchors=(Anchor(name="floor-0", kind="floor", at=(x, 0, 0), clear_m=1),),
            )
            for name, x in (("bathroom", -0.5), ("living-room", 0.5), (room, 0.8))
        ),
    )
    doors = Doors(
        house_key="test",
        leaves=(
            Door(
                id="bathroom-door",
                rooms=("bathroom", "living-room"),
                approaches={"bathroom": "bathroom/floor-0", "living-room": "living-room/floor-0"},
                reachable=("bathroom/floor-0", "living-room/floor-0", f"{room}/floor-0"),
                center=(0, 0, 1),
                half=(0.05, 0.5, 1),
                yaw=0,
                open_z=0,
                closed_z=1.57,
            ),
        ),
    )
    if valid:
        _validate_door_bindings(doors, places)
    else:
        with pytest.raises(ValueError, match="Rebake doors and places together"):
            _validate_door_bindings(doors, places)


@pytest.mark.parametrize("x,valid", [(0.5, True), (1.6, False)])
def test_a_door_of_the_entrance_zone_is_reached_from_the_room_it_was_cut_from(x, valid):
    """A door whose approach fell inside the entrance zone joins the zone once the
    bake renames its room; its spots outside the zone keep the host room's name.
    Emily's house (1028551f67d4e010): `living-room/floor-24`, a floor spot 0.456 m
    from the leaf of a door joining `entrance` and `bedroom-2`. Reach still holds."""
    places = Places(
        house_key="test",
        rooms=(
            Room(
                name=name,
                floor_area_m2=10,
                anchors=(Anchor(name="floor-0", kind="floor", at=at, clear_m=1),),
            )
            for name, at in (
                ("entrance", (-0.5, 0, 0)),
                ("bedroom-2", (0.5, 0, 0)),
                ("living-room", (-x, 0.3, 0)),
            )
        ),
    )
    doors = Doors(
        house_key="test",
        leaves=(
            Door(
                id="bedroom-door",
                rooms=("entrance", "bedroom-2"),
                approaches={"entrance": "entrance/floor-0", "bedroom-2": "bedroom-2/floor-0"},
                reachable=("entrance/floor-0", "bedroom-2/floor-0", "living-room/floor-0"),
                center=(0, 0, 1),
                half=(0.05, 0.5, 1),
                yaw=0,
                open_z=0,
                closed_z=1.57,
            ),
        ),
    )
    if valid:
        _validate_door_bindings(doors, places)
    else:
        with pytest.raises(ValueError, match="Rebake doors and places together"):
            _validate_door_bindings(doors, places)
