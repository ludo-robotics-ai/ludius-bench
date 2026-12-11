"""The gestures: eight held poses, one command each."""

from __future__ import annotations

from datetime import datetime
from typing import ClassVar

from pydantic import ConfigDict

from ludius.house import spot_name
from ludius.scene import (
    RunningCommand,
    Scene,
)
from ludius.scene.vocabulary import RobotGesture
from ludius.simulator.commands.base import Command, CommandPlan
from ludius.simulator.topology import Topology
from ludius.simulator.world import World

# A gesture is held for one fixed span, whatever else the robot is doing — it
# is not tied to a `say`; a talking robot issues both, in that order or the
# other, and each keeps its own clock.
GESTURE_SECONDS = 5.0


class Gesture(Command):
    """Hold one of the robot's body-language poses for `GESTURE_SECONDS`.

    No argument — which gesture is which command, eight of them, the way the
    room devices are ten. Holds the legs and the hands, so it neither overlaps
    a walk or a manipulation nor is overlapped by one, and leaves the voice
    free: gesturing while talking is the point. Refused at issue while a hand
    holds anything, in the platform's own words — the poses are two-armed and
    a held thing has nowhere to go — and otherwise always `"success"`. The
    robot does not walk; only the arms move, and for a bow the waist, and only
    while the command runs.
    """

    # The one sentence every pose's schema carries, since the subclasses have
    # no docstring of their own and a prompt renders the schema, not this class.
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Strike this pose for five seconds with the voice free; refused while "
            "a hand holds anything."
        }
    )

    RESOURCES: ClassVar[frozenset[str]] = frozenset({"legs", "hands"})
    SPAN: ClassVar[float] = GESTURE_SECONDS
    GESTURE: ClassVar[RobotGesture]

    def plan(self, scene: Scene, world: World | None) -> CommandPlan:
        if scene.robot.holding:
            raise KeyError("a hand is holding something; put it down first")
        here = spot_name(scene.robot.place, scene.robot.at)
        return CommandPlan(
            hops=((here, 0.0, scene.robot.facing), (here, GESTURE_SECONDS, scene.robot.facing)),
            seconds=GESTURE_SECONDS,
            outcome="success",
            resolution=None,
            gesture=self.GESTURE,
        )

    def partway(self, topology: Topology, running: RunningCommand, at: datetime) -> Scene:
        scene = topology.scene
        return scene

    def finish(self, scene: Scene, running: RunningCommand) -> tuple[Scene, str]:
        return scene, "success"


class WaveHands(Gesture):
    GESTURE = "wave_hands"


class Explain(Gesture):
    GESTURE = "explain"


class Suggest(Gesture):
    GESTURE = "suggest"


class Cheer(Gesture):
    GESTURE = "cheer"


class Thank(Gesture):
    GESTURE = "thank"


class ThumbsUp(Gesture):
    GESTURE = "thumbs_up"


class Shrug(Gesture):
    GESTURE = "shrug"


class Bow(Gesture):
    GESTURE = "bow"


COMMANDS: dict[str, type[Command]] = {
    "wave_hands": WaveHands,
    "explain": Explain,
    "suggest": Suggest,
    "cheer": Cheer,
    "thank": Thank,
    "thumbs_up": ThumbsUp,
    "shrug": Shrug,
    "bow": Bow,
}
