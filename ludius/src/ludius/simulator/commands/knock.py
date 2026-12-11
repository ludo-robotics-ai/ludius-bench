"""The knock on a door."""

from __future__ import annotations

import math
from datetime import datetime
from typing import ClassVar

from ludius.house import DOOR_REACH_M, GEOMETRY_EPS, spot_name
from ludius.scene import (
    RunningCommand,
    Scene,
)
from ludius.simulator.commands.base import Command, CommandPlan
from ludius.simulator.topology import Topology
from ludius.simulator.world import World

KNOCK_SECONDS = 1.5


class Knock(Command):
    """A door-borne knock while the body and hands remain occupied."""

    RESOURCES: ClassVar[frozenset[str]] = frozenset({"legs", "hands"})
    REASONS: ClassVar[dict[str, str]] = {"failed": "no closed door here"}
    SPAN: ClassVar[float] = KNOCK_SECONDS

    def plan(self, scene: Scene, world: World | None) -> CommandPlan:
        if world is None:
            raise RuntimeError("knock requires a world with baked doors")
        here = spot_name(scene.robot.place, scene.robot.at)
        at = world.spots()[here]
        room = world.places.room(scene.robot.place)
        toward = room.anchor(scene.robot.facing).at
        # Within 45 degrees of its facing, or facing a door as squarely as
        # any spot of its room lets it: facing is quantised to the room's
        # spots, and one door approach in each baked house has no spot inside
        # the cone, so a robot walked up to that door knocked on nothing.
        squarely = [
            d
            for d in world.doors.leaves
            if here in d.reachable
            and d.distance(at) <= DOOR_REACH_M + GEOMETRY_EPS
            and scene.robot.facing != scene.robot.at
            and _off(at, toward, d.center)
            <= min(_off(at, a.at, d.center) for a in room.anchors if a.name != scene.robot.at)
            + 1e-9
        ]
        cone = world.doors.resolve_knock(here, at, toward)
        door = min(
            [*squarely, *([cone] if cone else [])],
            key=lambda d: (d.distance(at), d.id),
            default=None,
        )
        if door is None or door.id not in scene.closed_doors:
            return CommandPlan(
                hops=((here, 0.0, scene.robot.facing),),
                seconds=0.0,
                outcome="failed",
                resolution=None,
                door_id=None if door is None else door.id,
            )
        return CommandPlan(
            hops=((here, 0.0, scene.robot.facing), (here, KNOCK_SECONDS, scene.robot.facing)),
            seconds=KNOCK_SECONDS,
            outcome="success",
            resolution=None,
            door_id=door.id,
        )

    def partway(self, topology: Topology, running: RunningCommand, at: datetime) -> Scene:
        scene = topology.scene
        return scene

    def finish(self, scene: Scene, running: RunningCommand) -> tuple[Scene, str]:
        return scene, (
            "success"
            if running.outcome == "success" and running.door_id in scene.closed_doors
            else "failed"
        )


COMMANDS: dict[str, type[Command]] = {"knock": Knock}


def _off(at, toward, target) -> float:
    """The angle between the bearings from `at` to `toward` and to `target`."""
    ahead = math.atan2(toward[1] - at[1], toward[0] - at[0])
    return abs(math.remainder(math.atan2(target[1] - at[1], target[0] - at[0]) - ahead, math.tau))
