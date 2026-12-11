"""A room's switchable pieces: the house says which exist, the episode sets
them, the scene carries them."""

from __future__ import annotations

from datetime import datetime

import pytest

from ludius.episodes.model import RoomSetup, SpillSetup
from ludius.episodes.setup import SetupError, lower_rooms
from ludius.house.bake import editor
from ludius.house.devices import DEVICES_SCHEMA, Devices, RoomDevices
from ludius.house.places import Anchor, Places, Room
from ludius.house.spec import HouseSpec
from ludius.house.store import load_versioned
from ludius.scene import RobotInScene, RoomState, Scene, Spill

SPEC = HouseSpec(version="1.19.0", seed=0, variant="singleroom")


def _places() -> Places:
    def room(name: str) -> Room:
        return Room(
            name=name,
            floor_area_m2=12.0,
            anchors=(
                Anchor(name="floor-0", kind="floor", at=(1.0, 1.0, 0.0), clear_m=1.0),
                Anchor(name="floor-1", kind="floor", at=(2.0, 1.0, 0.0), clear_m=0.8),
                Anchor(
                    name="surface-0",
                    kind="surface",
                    at=(1.5, 2.0, 0.7),
                    clear_m=0.2,
                    source="SideTableFactory(1).spawn_asset(0)",
                ),
            ),
        )

    return Places(house_key=SPEC.key, rooms=(room("living-room"), room("bathroom")))


DEVICES = Devices(
    house_key=SPEC.key,
    rooms={
        "living-room": RoomDevices(curtains=("win-0",), television=("tv-0",)),
        "bathroom": RoomDevices(),
    },
)


def test_a_bare_house_lists_every_room_and_switches_nothing() -> None:
    bare = Devices.bare("k", ("a", "b"))
    assert set(bare.rooms) == {"a", "b"}
    assert not bare.rooms["a"].has("curtains") and not bare.rooms["a"].has("television")
    assert bare.bindings("curtains") == {}
    assert DEVICES.bindings("television") == {"tv-0": "living-room"}
    with pytest.raises(KeyError):
        DEVICES.room("attic")


def test_the_catalogue_and_the_places_must_name_the_same_rooms() -> None:
    DEVICES.check_rooms(("living-room", "bathroom"))
    with pytest.raises(ValueError, match="not baked together"):
        DEVICES.check_rooms(("living-room", "bathroom", "entrance"))


def test_a_missing_or_foreign_catalogue_says_to_bake_again(tmp_path) -> None:
    path = tmp_path / "devices.json"
    with pytest.raises(ValueError, match="Bake it again") as error:
        load_versioned(path, DEVICES_SCHEMA, Devices, SPEC)
    assert SPEC.cli_flags in str(error.value)
    path.write_text(DEVICES.model_copy(update={"house_key": "other"}).model_dump_json())
    with pytest.raises(ValueError, match="sits under"):
        load_versioned(path, DEVICES_SCHEMA, Devices, SPEC)
    path.write_text(DEVICES.model_dump_json())
    assert load_versioned(path, DEVICES_SCHEMA, Devices, SPEC) == DEVICES


def test_a_room_left_out_opens_as_a_house_opens() -> None:
    rooms = lower_rooms("ep", {}, DEVICES, _places())
    assert rooms["living-room"] == RoomState(curtains="open", lights="on", tv="off", climate="off")
    # No window and no television: the state says so with None, not a default.
    assert rooms["bathroom"] == RoomState(curtains=None, lights="on", tv=None, climate="off")


def test_the_episode_sets_what_the_room_has() -> None:
    setup = {
        "living-room": RoomSetup(
            curtains="closed",
            lights="off",
            tv="on",
            speaker="on",
            climate="heating",
            spills=(SpillSetup(liquid="coffee", at="floor-1"),),
        )
    }
    living = lower_rooms("ep", setup, DEVICES, _places())["living-room"]
    assert living == RoomState(
        curtains="closed",
        lights="off",
        tv="on",
        speaker="on",
        climate="heating",
        spills=(Spill(liquid="coffee", at="floor-1"),),
    )


@pytest.mark.parametrize(
    ("setup", "says"),
    [
        ({"bathroom": RoomSetup(curtains="closed")}, "bathroom has no curtains"),
        ({"bathroom": RoomSetup(tv="on")}, "bathroom has no television"),
        ({"attic": RoomSetup(lights="off")}, "rooms the house does not have"),
        (
            {"living-room": RoomSetup(spills=(SpillSetup(liquid="milk", at="floor-9"),))},
            "no anchor 'floor-9'",
        ),
        (
            {
                "living-room": RoomSetup(
                    spills=(
                        SpillSetup(liquid="milk", at="floor-0"),
                        SpillSetup(liquid="tea", at="floor-0"),
                    )
                )
            },
            "two spills on one anchor",
        ),
    ],
)
def test_what_the_house_cannot_hold_is_refused_as_a_placement(setup, says) -> None:
    with pytest.raises(SetupError, match=says):
        lower_rooms("ep", setup, DEVICES, _places())


def test_a_spill_lies_on_the_floor_not_on_a_surface() -> None:
    with pytest.raises(ValueError):
        SpillSetup(liquid="milk", at="surface-0")


def test_the_view_carries_every_room_state_but_speaker_and_climate() -> None:
    scene = Scene(
        at=datetime(2026, 8, 24, 8, 0),
        house_key=SPEC.key,
        robot=RobotInScene(place="living-room", at="floor-0", facing="floor-1"),
        people={},
        rooms={
            "living-room": RoomState(
                curtains="closed",
                tv="on",
                speaker="on",
                climate="cooling",
                spills=(Spill(liquid="cola", at="floor-1"),),
            )
        },
    )
    view = scene.view()
    assert view.rooms == (("living-room", "closed", "on", "on", (("cola", "floor-1"),)),)
    warmer = scene.model_copy(
        update={
            "rooms": {
                "living-room": scene.rooms["living-room"].model_copy(
                    update={"climate": "off", "speaker": "off"}
                )
            }
        }
    )
    assert warmer.view().digest() == view.digest()
    shut = scene.model_copy(
        update={
            "rooms": {"living-room": scene.rooms["living-room"].model_copy(update={"tv": "off"})}
        }
    )
    assert shut.view().digest() != view.digest()


def test_the_editor_draft_says_which_room_has_curtains_and_a_television() -> None:
    draft = {
        "entities": [
            {
                "id": "home-0-living-room-curtained_window-0",
                "room": "living-room",
                "furnishing_role": "curtained_window",
            },
            {
                "id": "home-0-living-room-television-0",
                "room": "living-room",
                "furnishing_role": "television",
            },
            {
                "id": "home-0-kitchen-curtained_window-0",
                "room": "kitchen",
                "furnishing_role": "curtained_window",
            },
            {"id": "home-0-kitchen-sink-0", "room": "kitchen", "furnishing_role": "sink"},
            {"id": "kitchen-0-cups-0", "room": "kitchen"},
        ]
    }
    assert editor.room_devices(draft) == {
        "living-room": RoomDevices(
            curtains=("home-0-living-room-curtained_window-0",),
            television=("home-0-living-room-television-0",),
        ),
        "kitchen": RoomDevices(curtains=("home-0-kitchen-curtained_window-0",)),
    }
