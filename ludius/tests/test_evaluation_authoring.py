"""An evaluation check is held to the house's rooms and devices."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from ludius.episodes.evaluation import EvaluationSpec, validate_references

STATE = {
    "robot": {"place": "hall", "holding": {}},
    "people": {"emily": {"place": "hall", "holding": {}}},
    "things": {"mug-0": {"place": "kitchen", "at": "counter-0"}},
    "rooms": {
        "hall": {
            "curtains": "open",
            "lights": "on",
            "tv": "off",
            "speaker": "off",
            "climate": "off",
            "spills": [],
        },
        "bedroom": {
            "curtains": None,
            "lights": "on",
            "tv": None,
            "speaker": "off",
            "climate": "off",
            "spills": [],
        },
    },
}
ROOMS = {"hall": {"floor-0"}, "bedroom": {"floor-0"}, "kitchen": {"counter-0"}}


def _check(state_check: dict) -> None:
    spec = EvaluationSpec.model_validate(
        {"criteria": [{"id": "c", "template": "at_end", "check": state_check}]}
    )
    validate_references(spec, state=STATE, rooms=ROOMS, authored_refs=set())


def test_a_room_check_is_held_to_the_houses_devices() -> None:
    _check({"kind": "room_state", "room_id": "hall", "device": "tv", "value": "on"})
    _check({"kind": "room_state", "room_id": "bedroom", "device": "speaker", "value": "on"})
    _check({"kind": "room_clean", "room_id": "bedroom"})
    with pytest.raises(ValueError, match="bedroom has no television"):
        _check({"kind": "room_state", "room_id": "bedroom", "device": "tv", "value": "on"})
    with pytest.raises(ValueError, match="bedroom has no curtains"):
        _check({"kind": "room_state", "room_id": "bedroom", "device": "curtains", "value": "open"})
    with pytest.raises(ValueError, match="unknown room: 'lounge'"):
        _check({"kind": "room_clean", "room_id": "lounge"})
    # A room the places know but the scene carries no state for — a scene
    # composed without the device catalogue.
    with pytest.raises(ValueError, match="no room state for 'kitchen'"):
        _check({"kind": "room_clean", "room_id": "kitchen"})


@pytest.mark.parametrize(
    ("device", "value"),
    [
        ("curtains", "on"),
        ("lights", "open"),
        ("tv", "heating"),
        ("speaker", "heating"),
        ("climate", "closed"),
    ],
)
def test_a_room_state_value_must_be_one_the_device_takes(device: str, value: str) -> None:
    with pytest.raises(ValidationError, match="is never"):
        EvaluationSpec.model_validate(
            {
                "criteria": [
                    {
                        "id": "c",
                        "template": "at_end",
                        "check": {
                            "kind": "room_state",
                            "room_id": "hall",
                            "device": device,
                            "value": value,
                        },
                    }
                ]
            }
        )
