"""What comes back from `advance()`.

Command outcomes, sensed triggers, and scene transitions are separate events.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict


class CommandResult(BaseModel):
    """A command the robot issued, coming back at the moment it ended."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    event_id: str
    time: datetime
    kind: Literal["command_result"] = "command_result"
    command_id: str
    command: str
    output: str
    # What the body learned by trying, in words a solver can act on, and only
    # that: "not close enough" is proprioception, "not pickable" is a hand that
    # closed on a sofa, "someone took it" is a person's hand closing on the
    # thing first. A thing gone some other way carries none. `output` stays the
    # word scoring and reactions read.
    reason: str | None = None


class Trigger(BaseModel):
    """The world doing something. `output` has the shape that trigger defines."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    event_id: str
    time: datetime
    kind: Literal["trigger"] = "trigger"
    trigger: str
    output: dict[str, object]


class SceneTransition(BaseModel):
    """The next episode setup is installed; private grading data is omitted."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    event_id: str
    time: datetime
    kind: Literal["scene_transition"] = "scene_transition"
    cancelled_command_ids: tuple[str, ...]


Event = CommandResult | Trigger | SceneTransition
