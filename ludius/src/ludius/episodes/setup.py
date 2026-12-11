"""Lowering an episode's `setup.rooms` into the scene.

What the house's rooms are set to when the episode opens, as opposed to where
its people and things are (`compose.py` keeps those) and which doors are shut
(`Doors.closed` holds those to the house's leaves). One function, so the
scenario loader and the benchmark lower a room setup the same way and refuse
the same mistakes — a curtain state in a room with no window, a spill on a
spot that is not floor.
"""

from __future__ import annotations

from ludius.episodes.model import RoomSetup
from ludius.house.devices import Devices
from ludius.house.places import Places
from ludius.scene import RoomState, Spill
from ludius.scene.vocabulary import OPENING_ROOM


class SetupError(Exception):
    """An episode's setup cannot stand in this house: a name it does not
    have, a body or thing with nowhere to go, a room state its devices cannot
    take."""


def lower_rooms(
    episode_id: str, rooms: dict[str, RoomSetup], devices: Devices, places: Places
) -> dict[str, RoomState]:
    """Every room of the house, set as the episode says or as a house opens:
    curtains open, lights on, television off, speaker off, climate off, a
    clean floor.

    A device the room lacks cannot be set, and the state carries `None` there,
    so a command can refuse on the scene alone. Every failure is a
    `SetupError`, the door every other setup mistake comes out of.
    """
    unknown = sorted(set(rooms) - set(devices.rooms))
    if unknown:
        raise SetupError(
            f"{episode_id} sets up rooms the house does not have: {unknown}; "
            f"it has {sorted(devices.rooms)}"
        )
    lowered: dict[str, RoomState] = {}
    for name, carried in devices.rooms.items():
        wanted = rooms.get(name, RoomSetup())
        for device, value in (("curtains", wanted.curtains), ("television", wanted.tv)):
            if value is not None and not carried.has(device):
                raise SetupError(
                    f"{episode_id} sets {name}'s {device} to {value!r}, but {name} has no {device}"
                )
        spills = []
        for spill in wanted.spills:
            try:
                anchor = places.room(name).anchor(spill.at)
            except KeyError as missing:
                raise SetupError(f"{episode_id} spills in {name}: {missing.args[0]}") from missing
            if anchor.kind != "floor":
                raise SetupError(
                    f"{episode_id} spills {spill.liquid} on {name}/{spill.at}, which is a "
                    f"{anchor.kind} spot — a spill lies on the floor"
                )
            spills.append(Spill(liquid=spill.liquid, at=spill.at))
        try:
            lowered[name] = RoomState(
                curtains=(
                    wanted.curtains if wanted.curtains is not None else OPENING_ROOM["curtains"]
                )
                if carried.has("curtains")
                else None,
                lights=wanted.lights if wanted.lights is not None else OPENING_ROOM["lights"],
                tv=(wanted.tv if wanted.tv is not None else OPENING_ROOM["tv"])
                if carried.has("television")
                else None,
                speaker=wanted.speaker if wanted.speaker is not None else OPENING_ROOM["speaker"],
                climate=wanted.climate if wanted.climate is not None else OPENING_ROOM["climate"],
                spills=tuple(spills),
            )
        except ValueError as wrong:
            raise SetupError(f"{episode_id} sets up {name}: {wrong}") from wrong
    return lowered
