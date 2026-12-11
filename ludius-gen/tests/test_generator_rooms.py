"""The generator knows a room's devices: an episode may set them up where the
house has them, the prompt names them and the tool that switches them, and the
compiler lowers the setup as it was written."""

from __future__ import annotations

from dataclasses import asdict

import pytest

from ludius_gen.initial_reactions import initial_models
from ludius_gen.key.roles import HouseView, RoomFacts
from ludius_gen.key.world import build_world
from ludius_gen.runtime.lower import episode_document
from ludius_gen.week import scenes
from ludius_gen.week.scenes import NormalizeError, normalize

HOUSE = HouseView(
    rooms=(
        RoomFacts("living-room", False, False, ("surface-0",), curtains=True, television=True),
        RoomFacts("bathroom", False, False, ()),
    ),
    resident_rooms={},
    kitchen="living-room",
    common="living-room",
    dining=None,
    assets=[{"kind": "book", "spawn_ready": True}],
)


def _raw(rooms) -> dict:
    return {
        "id": "dim-the-room",
        "kind": "probe",
        "case": "6-3",
        "room": "living-room",
        "robot_faces": "person",
        "present": [{"person": "person", "lookat": "robot"}],
        "things": [{"kind": "book", "room": "living-room"}],
        "gradable": {"success": "person_holds", "person": "person", "thing_kind": "book"},
        "user_models": initial_models(person="person", text="Bring me the book."),
        "rooms": rooms,
    }


def _normalize(rooms):
    return normalize(_raw(rooms), "06", HOUSE, {"person"}, set(), set())


def test_a_room_setup_the_house_can_hold_is_kept_as_written() -> None:
    spec = _normalize(
        {
            "living-room": {
                "curtains": "closed",
                "tv": "on",
                "spills": [{"liquid": "coffee", "at": "floor-2"}],
            },
            "bathroom": {"lights": "off", "climate": "heating"},
        }
    )
    assert spec.rooms == {
        "living-room": {
            "curtains": "closed",
            "tv": "on",
            "spills": [{"liquid": "coffee", "at": "floor-2"}],
        },
        "bathroom": {"lights": "off", "climate": "heating"},
    }
    # And an episode that sets nothing up carries nothing.
    assert _normalize({}).rooms == {}
    assert _normalize(None).rooms == {}


@pytest.mark.parametrize(
    ("rooms", "says"),
    [
        ({"lounge": {"lights": "off"}}, "not in the house"),
        ({"bathroom": {"curtains": "closed"}}, "bathroom has no curtains"),
        ({"bathroom": {"tv": "on"}}, "bathroom has no television"),
        ({"living-room": {"lights": "dim"}}, "not a room setup"),
        ({"living-room": {"spills": [{"liquid": "lava", "at": "floor-0"}]}}, "not a room setup"),
        ({"living-room": {"spills": [{"liquid": "milk", "at": "surface-0"}]}}, "not a room setup"),
        ({"living-room": {"volume": 3}}, "not a room setup"),
        (["living-room"], "must map"),
    ],
)
def test_a_setup_the_house_cannot_hold_is_the_models_mistake(rooms, says) -> None:
    with pytest.raises(NormalizeError, match=says):
        _normalize(rooms)


def test_the_compiler_lowers_the_room_setup_verbatim_and_sorted() -> None:
    spec = _normalize({"living-room": {"tv": "on"}, "bathroom": {"lights": "off"}})
    spec.window = (480, 500)
    episode = episode_document(spec, {"living-room": ["surface-0"]})
    assert list(episode["setup"]["rooms"]) == ["bathroom", "living-room"]
    assert episode["setup"]["rooms"]["living-room"] == {"tv": "on"}
    bare = _normalize({})
    bare.window = (480, 500)
    assert "rooms" not in episode_document(bare, {"living-room": ["surface-0"]})["setup"]


def test_the_prompt_names_the_devices_and_the_tool_that_switches_them() -> None:
    world = build_world(3)
    person = world.residents[world.a]
    prompt = scenes._user(
        "06", HOUSE, [person.name], {}, [], [], 2, [], {person.name: asdict(person)}
    )
    assert "living-room: " in prompt and "devices=curtains, television" in prompt
    assert "bathroom: " in prompt and "devices=lights, climate and speaker only" in prompt
    assert "- devices: " in prompt and "heating_on(room=<string>)" in prompt
    assert '"rooms"' in prompt
    assert "No IoT" not in prompt
    assert "thermostat" not in scenes._system()
    assert "controls nothing but the tool list" in scenes._system()
