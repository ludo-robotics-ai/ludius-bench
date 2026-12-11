"""The robot's line, and how long a line takes, for the robot and for people."""

from __future__ import annotations

import re
from datetime import datetime
from typing import ClassVar

from pydantic import Field

from ludius.scene import (
    RunningCommand,
    Scene,
)
from ludius.simulator.commands.base import Command
from ludius.simulator.topology import Topology

# How long a line takes. About 150 words a minute, which is conversational
# English, and a floor so that "hi" occupies a turn instead of a rounding error.
# Chosen numbers, not measured ones — and part of the run's identity, because
# changing them shifts every episode's timing.
SECONDS_PER_WORD = 0.40
MIN_UTTERANCE_SECONDS = 0.8
SPEECH_PREFIX_VERSION = "elapsed-words-v1"


def spoken_prefix(text: str, elapsed_seconds: float) -> str:
    words = list(re.finditer(r"\S+", text))
    count = min(len(words), max(0, int((elapsed_seconds + 1e-9) / SECONDS_PER_WORD)))
    return text[: words[count - 1].end()] if count else ""


def utterance_seconds(text: str) -> float:
    """How long this line takes to say. One function for the robot and for people.

    Both sides need a length or "the robot started talking while she was still
    talking" cannot be computed, and that is the overview's own scoring example.
    """
    words = len(text.split())
    if words == 0:
        raise ValueError("an utterance with no words has no length")
    return max(MIN_UTTERANCE_SECONDS, words * SECONDS_PER_WORD)


class Say(Command):
    """The robot says it. Holds the voice until the line is out."""

    RESOURCES: ClassVar[frozenset[str]] = frozenset({"voice"})

    # Not `min_length=1` alone: a single space passes that and then has no
    # length to compute, which would surface from the timing rather than from
    # the argument that was wrong.
    text: str = Field(min_length=1, pattern=r"\S")

    def seconds(self, scene: Scene) -> float:
        return utterance_seconds(self.text)

    def partway(self, topology: Topology, running: RunningCommand, at: datetime) -> Scene:
        scene = topology.scene
        # A line being said changes no part of the room: the empty answer,
        # which is still an answer.
        return scene

    def finish(self, scene: Scene, running: RunningCommand) -> tuple[Scene, str]:
        # Saying something changes nothing about the room. Who heard it is the
        # speech runtime's to record, not the command's.
        return scene, "success"


COMMANDS: dict[str, type[Command]] = {"say": Say}
