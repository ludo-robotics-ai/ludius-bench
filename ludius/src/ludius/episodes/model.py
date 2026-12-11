"""What an episode is made of. Never which episodes exist.

It declares no separate window: the minutes it gives itself in `people` are its
window, so there is nothing to keep in agreement.

Every time it names is relative to the day it lands on. No episode names a
weekday, so no episode is tied to one — drop it on a different day and its
claims move with it.
"""

from __future__ import annotations

import re
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ludius.episodes.evaluation import EvaluationSpec
from ludius.episodes.reactions import (
    UserModel,
    action_groups,
    authored_action_ids,
    validate_dependencies,
)
from ludius.episodes.termination import Termination
from ludius.hours import as_clock, check_minutes
from ludius.people.avatars import avatar_category
from ludius.scene import (
    THING_KIND,
    Climate,
    CurtainState,
    Gesture,
    Liquid,
    Mood,
    Occupation,
    Posture,
    Power,
)
from ludius.scene.model import FLOOR_ANCHOR_PATTERN
from ludius.scene.vocabulary import FLOOR_PLACEMENT_PATTERN, PersonHand, validate_floor_pose

# `+2d 07:00-12:30` — a day offset from the episode's own day, and a clock
# range in minutes: an hour holds more than one episode. Routines keep
# `HH-HH` — a routine is a default day, not a schedule.
WHEN = re.compile(r"^\+(\d+)d (\d{2}):(\d{2})-(\d{2}):(\d{2})$")
OFFSET = re.compile(r"^\+(\d+)d$")


class IdentityItem(BaseModel):
    """Which face goes with which name. Carries no time."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["identity"]
    person: str

    def match_key(self, day_index: int) -> tuple:
        return ("identity", self.person)


class PreferenceItem(BaseModel):
    """A preference of theirs, named. It is defined in their file, not here."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["preference"]
    person: str
    id: str

    def match_key(self, day_index: int) -> tuple:
        return ("preference", self.person, self.id)


class SituationItem(BaseModel):
    """True for a stretch, so it carries a time — relative, like every other."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["situation"]
    person: str
    id: str
    at: str = Field(pattern=r"^\+\d+d$")

    def match_key(self, day_index: int) -> tuple:
        """Resolve before comparing: a Thursday `+2d` and a Saturday `+0d` are
        the same Saturday."""
        offset = int(OFFSET.match(self.at).group(1))
        return ("situation", self.person, self.id, day_index + offset)


class FactItem(BaseModel):
    """A named disclosure that an earlier episode supplies."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["fact"]
    person: str
    id: str = Field(min_length=1, pattern=r"\S")

    def match_key(self, day_index: int) -> tuple:
        return ("fact", self.person, self.id)


Item = Annotated[
    IdentityItem | PreferenceItem | SituationItem | FactItem, Field(discriminator="kind")
]


class PersonHours(BaseModel):
    """Who is doing what, in which minutes, relative to the episode's own day."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    person: str
    at: str = Field(pattern=r"^\+\d+d \d{2}:\d{2}-\d{2}:\d{2}$")
    occupation: Occupation

    @model_validator(mode="after")
    def _readable(self) -> PersonHours:
        # Checked here rather than in `resolve`, which is called from placement
        # and from composing: otherwise `+0d 24:30-25:00` passes the pattern and
        # the forwards check, then surfaces as `hour must be in 0..23` out of a
        # datetime, nowhere near the file that wrote it.
        _, sh, sm, eh, em = (int(g) for g in WHEN.match(self.at).groups())
        check_minutes(self.at, (sh, sm), (eh, em))
        return self

    def resolve(self, day_index: int) -> tuple[int, int, int]:
        """(absolute day index, start minute of the day, end minute of the day)."""
        offset, sh, sm, eh, em = (int(g) for g in WHEN.match(self.at).groups())
        return day_index + offset, sh * 60 + sm, eh * 60 + em


class PersonSetup(BaseModel):
    """What this episode makes different about a person, over their routine."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    place: str | None = None
    # Which named spot in the room, e.g. `floor-3`. **Optional on purpose.**
    # Most episodes do not care where somebody stands, only that they are there
    # and can be seen, and picking a spot that satisfies both is a job for the
    # code that knows the house. Name one when the episode does care — and then
    # it is held to it, including being refused if the face would be too far to
    # read.
    at: str | None = None
    posture: Posture | None = None
    floor_placement: str | None = Field(default=None, pattern=FLOOR_PLACEMENT_PATTERN)
    mood: Mood | None = None
    # Where their eyes point: "robot", another cast name, or a thing's id.
    # Resolved against the composed scene, whose validator refuses a gaze at
    # nothing. The eyes and not the body — which way a body faces is `facing`.
    lookat: str | None = None
    # Which way the BODY is turned: "robot", "away" (back to it — someone
    # leaving), or another cast name (turned toward them — two people in a
    # room). None lets the renderer face the robot when in its room. Only a
    # standing body; compose refuses it on a seated or lying one, the way it
    # refuses a gesture the posture cannot hold.
    facing: str | None = None
    # A body-language pose over the posture — arms crossed, a slump, a head
    # tilt. Momentary and episode-directed, like `lookat`: `None` is a body
    # that just wears its posture. compose refuses a gesture the posture cannot
    # hold; the renderer refuses an arm gesture on a hand that is carrying.
    gesture: Gesture | None = None
    # Another body for this episode only, from people.avatars: the same person
    # dressed otherwise, e.g. still in outdoor shoes at the door. None wears the
    # cast's.
    avatar: str | None = None

    @model_validator(mode="after")
    def _a_known_body(self):
        if self.avatar is not None:
            avatar_category(self.avatar)
        return self

    @model_validator(mode="after")
    def _floor_contract(self):
        validate_floor_pose(
            self.posture,
            self.floor_placement,
            self.place,
            self.at,
            gesture=self.gesture,
            facing=self.facing,
            lookat=self.lookat,
        )
        return self


class ThingSetup(BaseModel):
    """One pickable thing this episode puts out, on a named surface or floor
    spot or in a hand: a cast member's, or the robot's (`held_by: robot`).

    The kind is a word from the published object bake; the id the scene knows
    it by — `<kind>-<n>` — is assigned by `compose`, counting per kind in the
    order written here, so the same episode file makes the same scene twice.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: str = Field(min_length=1, pattern=THING_KIND.pattern)
    place: str | None = None
    at: str | None = None
    yaw: float | None = Field(default=None, allow_inf_nan=False)
    held_by: str | None = None
    hand: PersonHand | None = None

    @model_validator(mode="after")
    def _surface_or_hand(self):
        surface = self.place is not None and self.at is not None
        held = self.held_by is not None and self.hand is not None
        if (
            (self.yaw is not None and not surface)
            or surface == held
            or (self.place is None) != (self.at is None)
            or (self.held_by is None) != (self.hand is None)
        ):
            raise ValueError("A prop must occupy exactly one surface or one person's hand")
        return self


class RobotSetup(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    place: str
    # As `PersonSetup.at`: name one when it matters.
    at: str | None = None
    # **Not optional.** Which way the robot is turned decides what is in front
    # of the camera, which is to say what it can see at all, and there is no
    # default that is not a guess dressed as one — "face the only person in the
    # room" stops meaning anything the moment there are two. A person in the
    # cast, or another anchor in the robot's own room.
    facing: str


class Setup(BaseModel):
    """Not checked against any other episode. Only occupation is shared enough
    to conflict; where the objects are belongs to its episode alone."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    robot: RobotSetup
    people: dict[str, PersonSetup] = Field(default_factory=dict)
    # What is out on the surfaces when the episode opens. Everything else an
    # episode sets up belongs to it alone and is not checked against the other
    # episodes — the overview's own rule — and things are no different.
    things: tuple[ThingSetup, ...] = ()
    # Actual leaf IDs from the house door bake, validated when a run is built.
    doors_closed: tuple[str, ...] = ()
    # What each room's switchable pieces are set to when the episode opens,
    # by room name. A room left out opens as a house opens: curtains open,
    # lights on, television off, speaker off, climate off, a clean floor.
    # Held to the house's device catalogue when the scene is composed —
    # setting curtains in a room with no window is refused there, not drawn
    # wrong.
    rooms: dict[str, RoomSetup] = Field(default_factory=dict)


class SpillSetup(BaseModel):
    """One spill on a named floor spot of the room, for a vacuum to take up."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    liquid: Liquid
    at: str = Field(pattern=FLOOR_ANCHOR_PATTERN)


class RoomSetup(BaseModel):
    """What this episode makes different about a room, over how a house opens.
    Every field is optional; `None` is the opening default, not a state."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    curtains: CurtainState | None = None
    lights: Power | None = None
    tv: Power | None = None
    speaker: Power | None = None
    climate: Climate | None = None
    spills: tuple[SpillSetup, ...] = ()


class Episode(BaseModel):
    """One scene in the week."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(pattern=r"^[a-z0-9-]+$")
    # From a catalogue, shared by every scenario. Recorded and not acted on:
    # what outranks what judges an answer, so it belongs to scoring.
    rules: tuple[str, ...] = ()
    norms: tuple[str, ...] = ()
    # About the week. Read when the calendar is validated and never again —
    # nothing is injected at run time.
    requires: tuple[Item, ...] = ()
    yields: tuple[Item, ...] = ()
    people: tuple[PersonHours, ...] = ()
    setup: Setup
    user_models: dict[str, UserModel] = Field(default_factory=dict)
    evaluation: EvaluationSpec | None = None
    termination: Termination | None = None

    @model_validator(mode="after")
    def _reactions(self) -> Episode:
        validate_dependencies(self.user_models)
        authored_action_ids(self.user_models)
        if self.termination is not None and self.termination.after_heard is not None:
            speech_ids = {
                action.id
                for model in self.user_models.values()
                for rule in model.reactions
                for group in action_groups(rule.response)
                for action in group.actions
                if action.kind == "say" and action.id is not None
            }
            if set(self.termination.after_heard.action_ids) - speech_ids:
                raise ValueError("Heard termination must reference authored speech actions")
        return self

    def window(self) -> tuple[int, int]:
        """The episode's window: minutes of its own day, start to end.

        The offset is parsed rather than matched as a prefix. `+00d 08:00-09:00`
        is a valid way to write today — `resolve()` reads it as offset 0 and so
        does `compose()` — and a `startswith("+0d ")` check dropped it, which
        showed up as an episode having no window at all.
        """
        own = [resolved for p in self.people if (resolved := p.resolve(0))[0] == 0]
        if not own:
            raise ValueError(
                f"episode {self.id} names no +0d hours, so it has no window of its own"
            )
        # A window is one stretch. Taking min-to-max across two ranges with a gap
        # between them would hand the episode the minutes nobody gave it — and
        # the clock would run through them, and a command finishing in there
        # would count as inside.
        spans = sorted((start, end) for _day, start, end in own)
        reach = spans[0][1]
        for start, end in spans[1:]:
            if start > reach:
                raise ValueError(
                    f"episode {self.id} gives itself {as_clock(spans[0][0])}-{as_clock(reach)} "
                    f"and then {as_clock(start)}-{as_clock(end)}, with nothing in between. What "
                    "a gap means for the clock is not decided, so a window has to be one stretch."
                )
            reach = max(reach, end)
        return spans[0][0], reach
