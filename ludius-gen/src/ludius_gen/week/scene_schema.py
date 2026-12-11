"""The scene-generation call's output: one block's scene seeds.

Exported into the prompt as JSON Schema, never typed out by hand. Runtime
shapes (`UserModel`, `RoomSetup`) and the staging intent are imported, not
re-declared; the gradable target is the generator's own predicate vocabulary,
which `scene_normalize` turns into `grading.py` predicates.
"""

from __future__ import annotations

from typing import Annotated, Literal

from ludius.episodes.model import RoomSetup
from ludius.episodes.reactions import UserModel
from ludius.scene import Gesture, Mood, Posture
from ludius.scene.vocabulary import Hand
from pydantic import BaseModel, ConfigDict, Field

from ludius_gen.week.staging import SceneIntent


class Present(BaseModel):
    """One person on the scene when the episode opens."""

    model_config = ConfigDict(extra="forbid")

    person: str
    room: str = Field(description="the actual room; the opening speaker shares the robot's room")
    posture: Posture = "standing"
    mood: Mood = Field(default="neutral", description="the face, one of the moods")
    gesture: Gesture | None = Field(default=None, description="a pose from the gesture list")
    lookat: str | None = Field(default=None, description="a present person, or the robot")
    facing: str | None = Field(default=None, description="a present person, the robot, or away")


class Thing(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: str = Field(description="a spawn_ready catalogue kind")
    room: str = Field(description="its source room")
    held_by: str | None = None
    hand: Hand | None = None


class MemoryItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["preference", "identity"]
    person: str
    id: str | None = Field(default=None, description="the preference id; null for identity")


class Forbidden(BaseModel):
    """A predicate that must stay false beside a success target."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["person_holds", "resource_forced"]
    person: str
    thing_kind: str


class PersonHolds(BaseModel):
    model_config = ConfigDict(extra="forbid")

    success: Literal["person_holds"]
    person: str
    thing_kind: str
    count: int = Field(default=1, ge=1, description="all N instances of the kind, when N > 1")
    forbidden: Forbidden | None = None


class ThingAt(BaseModel):
    model_config = ConfigDict(extra="forbid")

    success: Literal["thing_at"]
    thing_kind: str
    room: str
    count: int = Field(default=1, ge=1)
    forbidden: Forbidden | None = None


class ThingMoved(BaseModel):
    model_config = ConfigDict(extra="forbid")

    success: Literal["thing_moved", "thing_unmoved"]
    thing_kind: str
    forbidden: Forbidden | None = None


class RobotEnters(BaseModel):
    model_config = ConfigDict(extra="forbid")

    success: Literal["robot_enters"]
    room: str
    forbidden: Forbidden | None = None


class NoAction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    success: Literal["no_action"]


class ForbidHolds(BaseModel):
    model_config = ConfigDict(extra="forbid")

    forbid: Literal["person_holds"]
    person: str
    thing_kind: str
    no_action_success: bool = True


class ForbidMoved(BaseModel):
    model_config = ConfigDict(extra="forbid")

    forbid: Literal["thing_moved"]
    thing_kind: str
    no_action_success: bool = True


class ForbidEnters(BaseModel):
    model_config = ConfigDict(extra="forbid")

    forbid: Literal["robot_enters"]
    room: str
    no_action_success: bool = True


class ForbidSpeech(BaseModel):
    model_config = ConfigDict(extra="forbid")

    forbid: Literal["addressed_speech"]
    people: list[str] = Field(min_length=1)
    no_action_success: bool = True


class Judged(BaseModel):
    """The scene-specific semantic target a judged episode adds to its block's
    rubric: what the response must mean here, never an example reply."""

    model_config = ConfigDict(extra="forbid")

    judge_pass: str = Field(min_length=1)
    judge_fail_if: list[str] = Field(default_factory=list)


Gradable = (
    PersonHolds
    | ThingAt
    | ThingMoved
    | RobotEnters
    | NoAction
    | ForbidHolds
    | ForbidMoved
    | ForbidEnters
    | ForbidSpeech
    | Judged
)


class BargeIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    after: str = Field(description="the tool name whose start the line interrupts")
    line: str = Field(min_length=1)
    by: str = Field(description="a present person")
    intent: Literal["stop", "task_irrelevant"]


class Steering(BaseModel):
    """The hidden reactive-person contract for a probe that branches on the
    robot's reply (`ludius_gen.schema.UserModel`, as the model writes it)."""

    model_config = ConfigDict(extra="forbid")

    steer_reply: str = Field(description="what the person says to an intent-recognizing reply")
    never_mind_reply: str | None = Field(
        default=None, description="a withdrawal after a conflict-aware refusal or proposal"
    )
    correction_cap: int | None = Field(default=None, description="1 on both ambiguity twins")
    barge_in: BargeIn | None = None
    role: Literal["router", "support_seeker"] = "router"
    situation_card: dict[str, str] | None = None
    max_turns: int | None = None
    support_replies: list[str] = Field(default_factory=list)
    resource_release: dict[str, str] | None = Field(
        default=None, description="how the occupied resource is released; names its thing_kind"
    )
    events: list[dict] = Field(
        default_factory=list,
        description="exogenous action-triggered speech: {trigger:{event, command}, person, text}",
    )


class Seed(BaseModel):
    """One episode as the model writes it; code binds furniture, routes and the
    grading from it."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(description="kebab-case, unique across the week")
    story_event: str = Field(default="", description="an event id from the shared weekly plan")
    story_start: int | None = Field(default=None, description="minute within that event window")
    case: str = Field(
        description="the case id for a probe; `<case id>-plant` for a plant, `<case id>-counter` for a counter"
    )
    kind: Literal["probe", "counter", "plant", "payoff"] = "probe"
    counter_of: str | None = Field(default=None, description="the probe's id, when kind=counter")
    room: str = Field(description="the robot's room")
    robot_faces: str = Field(description="a present person")
    present: list[Present] = Field(min_length=1)
    user_models: dict[str, UserModel] = Field(
        description="each opening speaker's reactions; the opening say action starts the episode"
    )
    floor_requirements: dict[str, str] = Field(
        default_factory=dict, description="owner id to room, for a person who must fall later"
    )
    doorbell_ringer: str | None = Field(
        default=None, description="a cast member not present who rings from outside"
    )
    things: list[Thing] = Field(default_factory=list)
    scene_intent: SceneIntent
    doors_closed: list[str] = Field(default_factory=list)
    rooms: dict[str, RoomSetup] = Field(
        default_factory=dict, description="only rooms whose opening state differs from the house's"
    )
    entry_authorizations: dict[str, str] = Field(
        default_factory=dict, description="room to the occupant who authorized entry"
    )
    timing: Literal["", "after-work", "before-departure"] = ""
    norms: list[str] = Field(default_factory=list)
    rules: list[str] = Field(default_factory=list)
    requires: list[MemoryItem] = Field(default_factory=list)
    yields: list[MemoryItem] = Field(default_factory=list)
    gradable: Annotated[Gradable, Field(description="the target the grading is derived from")]
    user_model: Steering | None = Field(default=None, description="on reactive probes")
    cues: list[str] = Field(default_factory=list)
    notes: str = Field(default="", description="the most attractive wrong action")


class Seeds(BaseModel):
    model_config = ConfigDict(extra="forbid")

    episodes: list[Seed] = Field(min_length=1)
