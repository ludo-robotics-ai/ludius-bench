"""Which room has which switchable device: the house's fact, baked once.

A room's curtains and television are state the scene carries and the robot
switches, but whether a room *has* them is decided when the house is built.
This catalogue says so, per room, and names the visual bindings the renderer
selects between — one binding id per curtained window or television, the same
ids the blend's variant meshes carry. Lights and climate are not listed: every
room has both by definition (the renderer lights every room, and climate is
invisible), so a catalogue entry for them would say nothing.

Written by the bake beside `doors.json`, read by the store, checked against the
places at load and against the blend's tags when the renderer opens it.
"""

from __future__ import annotations

from typing import Literal, get_args

from pydantic import BaseModel, ConfigDict, Field

DEVICES_SCHEMA = 1

# The kinds a room can lack. A command naming one in a room without it is
# refused at issue, and an episode setting its state is refused at load.
Device = Literal["curtains", "television"]
# The devices a house can lack: a room without one refuses the command that
# needs it, and the materials document says which those are.
DEVICES: tuple[str, ...] = get_args(Device)


class RoomDevices(BaseModel):
    """The switchable pieces one room carries, as the renderer's binding ids."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    curtains: tuple[str, ...] = ()
    television: tuple[str, ...] = ()

    def has(self, device: Device) -> bool:
        return bool(getattr(self, device))


class Devices(BaseModel):
    """Every room of the house, with what it carries — an empty entry for a
    room that carries nothing, so absence is a fact and not a missing key."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal[1] = DEVICES_SCHEMA
    house_key: str
    rooms: dict[str, RoomDevices] = Field(min_length=1)

    @classmethod
    def bare(cls, house_key: str, room_names) -> Devices:
        """A house that switches nothing: every room listed, nothing in any.
        What an Infinigen bake writes, whose scenes carry no tagged variants."""
        return cls(house_key=house_key, rooms={name: RoomDevices() for name in room_names})

    def room(self, name: str) -> RoomDevices:
        # `check_rooms` made the names the places' at load: the lookup is theirs.
        return self.rooms[name]

    def check_rooms(self, room_names) -> None:
        """The catalogue and the places name the same rooms, both ways."""
        listed, measured = set(self.rooms), set(room_names)
        if listed != measured:
            raise ValueError(
                f"devices.json names rooms {sorted(listed ^ measured)} that the places do "
                "not, or the other way round — the two were not baked together"
            )

    def bindings(self, device: Device) -> dict[str, str]:
        """Binding id to room, for every binding of one device kind."""
        return {
            binding: room
            for room, devices in self.rooms.items()
            for binding in getattr(devices, device)
        }
