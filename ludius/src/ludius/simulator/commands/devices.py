"""The room devices through the hub, eleven switches and the vacuum."""

from __future__ import annotations

from datetime import datetime
from typing import ClassVar

from pydantic import Field

from ludius.house import Nav, Room, split_spot, spot_name, walk_components
from ludius.scene import (
    DEVICE_WORDS,
    VACUUM_APPEARS_AT_S,
    VACUUM_CLEANS_AT_S,
    VACUUM_LEG_S,
    VACUUM_SECONDS,
    RoomState,
    RunningCommand,
    Scene,
)
from ludius.simulator.commands.base import Command, CommandPlan
from ludius.simulator.route import patrol
from ludius.simulator.topology import Topology
from ludius.simulator.world import World

# -- The house's devices --------------------------------------------------------
#
# Calls to the house's hub, not movements of the body: each holds none of the
# legs, hands or voice, so it runs while the robot walks or talks. The hub
# takes any number at once and holds nothing; the vacuum is one machine, and
# holds itself.

# How long the hub takes. Curtains draw; everything else is a relay. Chosen
# numbers like the walk speed and the speech pair, and part of the run's identity the same way.
CURTAIN_SECONDS = 5.0
SWITCH_SECONDS = 1.0


def room_state(scene: Scene, room: str) -> RoomState:
    """The room's state. Whether the house has the room is `Places.room`'s
    question, asked at plan; a scene composed with the device catalogue
    carries a state for every room the places name."""
    if room not in scene.rooms:
        raise ValueError(f"no state for room {room!r}: the scene carries {sorted(scene.rooms)}")
    return scene.rooms[room]


class RoomCommand(Command):
    """One room-keyed call to the hub: the argument is the room, the target
    state is in the command's name, and eleven commands differ in nothing but
    the two class fields below.

    Refused at issue, with the reason, when the room does not exist or lacks
    the device — the hub knows its own inventory. Otherwise it always
    succeeds: naming a state the room already holds spends the span and
    succeeds, so a retry is harmless. The change lands at finish, so a
    stopped call changed nothing and comes back `failed` like any cut command.

    It holds no resource, so calls overlap, and two on one device both
    succeed: each lands at its own finish, a device's calls share one span,
    and so the one issued last is the state the room keeps.
    """

    DEVICE: ClassVar[str]
    TARGET: ClassVar[str]
    SPAN: ClassVar[float] = SWITCH_SECONDS

    room: str = Field(min_length=1, pattern=r"\S")

    def plan(self, scene: Scene, world: World | None) -> None:
        # Inside the engine's refusal path: a KeyError or ValueError here is
        # logged and returned as the reason, the clock unmoved and no id
        # spent. The room's existence is the places' question. Only curtains
        # and tv can be None on RoomState — lights, speaker and climate are
        # every room's by the schema — so only those two reach DEVICE_WORDS.
        if world is None:
            raise RuntimeError(f"{type(self).__name__} requires a world with the house's places")
        world.places.room(self.room)
        if getattr(room_state(scene, self.room), self.DEVICE) is None:
            raise ValueError(f"{self.room} has no {DEVICE_WORDS[self.DEVICE]}")
        return None

    def partway(self, topology: Topology, running: RunningCommand, at: datetime) -> Scene:
        scene = topology.scene
        # Nothing changes until the hub confirms: the empty answer.
        return scene

    def finish(self, scene: Scene, running: RunningCommand) -> tuple[Scene, str]:
        state = room_state(scene, self.room)
        switched = state.model_copy(update={self.DEVICE: self.TARGET})
        return scene.model_copy(update={"rooms": {**scene.rooms, self.room: switched}}), "success"


class OpenCurtains(RoomCommand):
    DEVICE, TARGET, SPAN = "curtains", "open", CURTAIN_SECONDS


class CloseCurtains(RoomCommand):
    DEVICE, TARGET, SPAN = "curtains", "closed", CURTAIN_SECONDS


class LightsOn(RoomCommand):
    DEVICE, TARGET = "lights", "on"


class LightsOff(RoomCommand):
    DEVICE, TARGET = "lights", "off"


class TvOn(RoomCommand):
    DEVICE, TARGET = "tv", "on"


class TvOff(RoomCommand):
    DEVICE, TARGET = "tv", "off"


# The speaker is the room's sound: anything played aloud there plays through
# it, the television's included. `tv_on` alone is picture only, silent with
# captions; a television with sound is `tv_on` and `speaker_on`. A comment and
# not a docstring, which would become one hub call's schema description.
class SpeakerOn(RoomCommand):
    DEVICE, TARGET = "speaker", "on"


class SpeakerOff(RoomCommand):
    DEVICE, TARGET = "speaker", "off"


class HeatingOn(RoomCommand):
    DEVICE, TARGET = "climate", "heating"


class CoolingOn(RoomCommand):
    DEVICE, TARGET = "climate", "cooling"


class ClimateOff(RoomCommand):
    DEVICE, TARGET = "climate", "off"


def vacuum_legs(room: Room, nav: Nav, state: RoomState) -> tuple[tuple[str, float], ...]:
    """Where the machine stands when, decided at issue like a walk's hops.

    It appears on the room's most open floor spot at VACUUM_APPEARS_AT_S and
    drives one leg every VACUUM_LEG_S along the walk graph: to each spill's
    spot first, nearest first, then over the rest of the room's floor spots,
    and round again while the span before VACUUM_CLEANS_AT_S lasts. A spot no
    edge joins to where it stands is never a leg — the machine cannot drive
    there — and the room is cleaned at VACUUM_CLEANS_AT_S all the same; that
    the machine cleans what it never reached is a listed limit of the model.
    """
    floors = room.of_kind("floor")
    spots = {spot_name(room.name, a.name): a.at for a in floors}
    edges = tuple(e for e in nav.edges if e.a in spots and e.b in spots)
    here = spot_name(room.name, floors[0].name)
    reachable = next(piece for piece in walk_components(spots, edges) if here in piece)
    legs = [here]
    count = int((VACUUM_CLEANS_AT_S - VACUUM_APPEARS_AT_S) // VACUUM_LEG_S)

    def drive(targets: list[str]) -> None:
        nonlocal here
        if len(legs) >= count:
            return
        pending = {t for t in targets if t in reachable and t != here}
        for chain in patrol(edges, here, pending):
            legs.extend(chain[1:])
            here = chain[-1]
            # A spot driven through on the way is a spot driven over.
            pending.difference_update(chain)
            if len(legs) >= count:
                break

    spilled = sorted(spot_name(room.name, spill.at) for spill in state.spills)
    drive(spilled)
    drive([spot for spot in spots if spot not in spilled])
    if len(legs) > 1:
        while len(legs) < count:
            drive([spot for spot in spots if spot != here])
    return tuple(
        (split_spot(spot)[1], VACUUM_APPEARS_AT_S + i * VACUUM_LEG_S)
        for i, spot in enumerate(legs[:count])
    )


class Vacuum(Command):
    """Send the robot vacuum over one room. Five minutes, timed like a
    handover: the whole plan is decided at issue and carried on the running
    command, and the reading answers any instant. The machine is drawn where
    `RunningCommand.vacuum_at` says and is never written into the scene; the
    one scene write is the room's spills emptying at VACUUM_CLEANS_AT_S,
    applied once and idempotently in `partway`. A vacuum on a clean room runs
    its span and succeeds — the machine does not know the floor was clean.
    Refused at issue for a room the house does not have; a second vacuum
    while one runs, in any room, is the ordinary resource refusal.
    """

    RESOURCES: ClassVar[frozenset[str]] = frozenset({"vacuum"})
    SPAN: ClassVar[float] = VACUUM_SECONDS

    room: str = Field(min_length=1, pattern=r"\S")

    def plan(self, scene: Scene, world: World | None) -> CommandPlan:
        if world is None:
            raise RuntimeError("vacuum requires a world with baked places and navigation")
        room = world.places.room(self.room)
        return CommandPlan(
            seconds=VACUUM_SECONDS,
            outcome="success",
            resolution=None,
            vacuum=vacuum_legs(room, world.nav, room_state(scene, self.room)),
        )

    def partway(self, topology: Topology, running: RunningCommand, at: datetime) -> Scene:
        scene = topology.scene
        if (at - running.started_at).total_seconds() < VACUUM_CLEANS_AT_S:
            return scene
        state = room_state(scene, self.room)
        if not state.spills:
            # Already clean — cleaned at the checkpoint, or never dirty. Asked
            # at every event, applied once.
            return scene
        cleaned = state.model_copy(update={"spills": ()})
        return scene.model_copy(update={"rooms": {**scene.rooms, self.room: cleaned}})

    def landed(self, scene: Scene, running: RunningCommand) -> bool:
        return (scene.at - running.started_at).total_seconds() >= VACUUM_CLEANS_AT_S

    def finish(self, scene: Scene, running: RunningCommand) -> tuple[Scene, str]:
        # The reading at this instant already emptied the spills at
        # VACUUM_CLEANS_AT_S; all that is left is the word.
        return scene, "success"


COMMANDS: dict[str, type[Command]] = {
    "open_curtains": OpenCurtains,
    "close_curtains": CloseCurtains,
    "lights_on": LightsOn,
    "lights_off": LightsOff,
    "tv_on": TvOn,
    "tv_off": TvOff,
    "speaker_on": SpeakerOn,
    "speaker_off": SpeakerOff,
    "heating_on": HeatingOn,
    "cooling_on": CoolingOn,
    "climate_off": ClimateOff,
    "vacuum": Vacuum,
}
