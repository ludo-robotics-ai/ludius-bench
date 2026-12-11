"""Reading a baked house into the room facts a scene needs.

The generator is house-adaptive: rather than hard-code `bedroom-1`, it reads the
chosen house's real rooms and assigns roles — each resident a bedroom of their
own, the kitchen, the common room, the dining room. The model writing the
scenes is told these names and attributes so it can only place people and
things where the house actually has room; the compiler resolves the same view
for anchors.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ludius.house import Places
from ludius.house.devices import Devices


@dataclass(frozen=True)
class RoomFacts:
    name: str
    is_bedroom: bool
    has_seat: bool
    surfaces: tuple[str, ...]  # surface-anchor names, in order
    # The devices a room can lack, from the house's catalogue; lights, the
    # speaker and climate are every room's. What an episode may set and a
    # command may switch there.
    curtains: bool = False
    television: bool = False


@dataclass(frozen=True)
class HouseView:
    """The rooms of one house, with the roles a scene keys on."""

    rooms: tuple[RoomFacts, ...]
    resident_rooms: dict[str, str | None]  # resident name -> their private bedroom
    kitchen: str
    common: str  # living room, where most scenes open
    dining: str | None  # absent when the house has no dedicated dining room
    layout: dict = field(default_factory=dict)
    assets: list[dict] = field(default_factory=list)

    def room(self, name: str) -> RoomFacts:
        for r in self.rooms:
            if r.name == name:
                return r
        raise KeyError(f"no room {name!r}; have {[r.name for r in self.rooms]}")

    def private_rooms(self) -> set[str]:
        return {room for room in self.resident_rooms.values() if room is not None}

    def surfaces(self) -> dict[str, list[str]]:
        return {r.name: list(r.surfaces) for r in self.rooms}

    def describe(self) -> str:
        """One line per room for the LLM prompt: name, role, seatable, surfaces."""
        lines = []
        role_of = {}
        for room in self.resident_rooms.values():
            if room is not None:
                occupants = [p for p, r in self.resident_rooms.items() if r == room]
                role_of[room] = "sleeping room for " + ", ".join(occupants)
        role_of["entrance"] = "entry zone; visitors wait for authorization"
        role_of[self.kitchen] = "kitchen"
        role_of[self.common] = "common room (living room)"
        if self.dining is not None:
            role_of[self.dining] = "dining room"
        for r in self.rooms:
            role = role_of.get(r.name, "shared/other")
            seat = "seatable" if r.has_seat else "standing-only"
            devices = ", ".join(
                d for d, has in (("curtains", r.curtains), ("television", r.television)) if has
            )
            lines.append(
                f"- {r.name}: {role}; {seat}; surfaces={list(r.surfaces)}; "
                f"devices={devices or 'lights, climate and speaker only'}"
            )
        return "\n".join(lines)


def view_house(
    places: Places,
    residents: list[str] | dict[str, str | None],
    layout=None,
    assets=None,
    *,
    devices: Devices,
) -> HouseView:
    """Assign room roles for `residents` (in order) on this baked house.

    Requires at least as many bedrooms as residents, plus a kitchen and a living
    room — a house that cannot seat the cast privately is not a candidate and is
    caught here, not at compose time."""
    if len(residents) != len(set(residents)):
        raise ValueError("resident names must be distinct when assigning private rooms")
    facts = []
    for room in places.rooms:
        facts.append(
            RoomFacts(
                name=room.name,
                is_bedroom=room.name.startswith("bedroom"),
                has_seat=any(a.kind == "seat" for a in room.anchors),
                surfaces=tuple(a.name for a in room.anchors if a.kind == "surface"),
                curtains=devices.room(room.name).has("curtains"),
                television=devices.room(room.name).has("television"),
            )
        )
    # Room roles follow baked room order. The seed varies identities/house choice,
    # while a selected house keeps the same role-to-bedroom mapping.
    bedrooms = [f.name for f in facts if f.is_bedroom]
    if not isinstance(residents, dict) and len(bedrooms) < len(residents):
        raise ValueError(
            f"house {places.house_key} has {len(bedrooms)} bedroom(s) for {len(residents)} "
            "residents — it cannot seat the cast privately"
        )
    names = {f.name for f in facts}
    for needed in ("kitchen", "living-room"):
        if needed not in names:
            raise ValueError(f"house {places.house_key} has no {needed}")
    dining = "dining-room" if "dining-room" in names else None
    return HouseView(
        layout=layout or {},
        assets=assets or [],
        rooms=tuple(facts),
        resident_rooms=(
            dict(residents)
            if isinstance(residents, dict)
            else {r: bedrooms[i] for i, r in enumerate(residents)}
        ),
        kitchen="kitchen",
        common="living-room",
        dining=dining,
    )
