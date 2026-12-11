"""The schema a character's reactions are written in. Execution belongs to
the simulator."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ludius.scene import THING_KIND, Gesture, Mood, Scene
from ludius.scene.vocabulary import FLOOR_PLACEMENT_PATTERN, PersonHand


class Value(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class SayAction(Value):
    """A fixed utterance spoken by the owning character; text and emotion are authored before runtime."""

    id: str | None = Field(default=None, min_length=1, pattern=r"\S")
    kind: Literal["say"]
    text: str = Field(min_length=1, pattern=r"\S")
    emotion: Mood = "neutral"


class OpenDoorAction(Value):
    """The owning character opens a closed door bordering the named room; physical door resolution and reach must succeed."""

    id: str | None = Field(default=None, min_length=1, pattern=r"\S")
    kind: Literal["open_door"]
    room_id: str = Field(min_length=1, pattern=r"\S")


class FallAction(Value):
    """Instantly use the owning avatar's baked floor placement; runtime validates occupancy before mutation."""

    id: str | None = Field(default=None, min_length=1, pattern=r"\S")
    kind: Literal["fall"]
    placement: str = Field(pattern=FLOOR_PLACEMENT_PATTERN)


class RingDoorbellAction(Value):
    """The owning character, who is out of the house, rings the doorbell; the robot hears it wherever it is."""

    id: str | None = Field(default=None, min_length=1, pattern=r"\S")
    kind: Literal["ring_doorbell"]


class MoveAction(Value):
    """Walk the owning character onto a free floor anchor: in the room `to` names, or the nearest one that sights what `near` describes. They land at once, freeing the spot they left; the walk then takes its straight-line length at the robot's walking speed, during which they are heard from where they set off, their next action waits, and only a reaction that just speaks may run. Stands them up; clears gaze and gesture; refused while lying on the floor, because walking there stands them up."""

    id: str | None = Field(default=None, min_length=1, pattern=r"\S")
    kind: Literal["move"]
    to: str | None = Field(default=None, min_length=1, pattern=r"\S")
    near: str | None = Field(default=None, min_length=1, pattern=r"\S")
    facing: str | None = Field(default=None, min_length=1, pattern=r"\S")

    @model_validator(mode="after")
    def _one_destination(self) -> MoveAction:
        if (self.to is None) == (self.near is None):
            raise ValueError("move requires exactly one of to, near")
        return self


class LeaveAction(Value):
    """The owning character walks out of the house: no place, occupation out; whatever they hold goes with them; refused while lying on the floor, because walking out stands them up."""

    id: str | None = Field(default=None, min_length=1, pattern=r"\S")
    kind: Literal["leave"]


class ArriveAction(Value):
    """The owning character, out of the house, steps onto a free entrance floor anchor with occupation home; clears gaze and gesture.
    `at` names the anchor (a visitor just inside the front door); without it, the first free one by name."""

    id: str | None = Field(default=None, min_length=1, pattern=r"\S")
    kind: Literal["arrive"]
    facing: str | None = Field(default=None, min_length=1, pattern=r"\S")
    at: str | None = Field(
        default=None, min_length=1, pattern=r"\S", exclude_if=lambda v: v is None
    )


class StandAction(Value):
    """A sitting owner stands on the nearest free floor anchor of the same room; a seat cannot hold a standing body."""

    id: str | None = Field(default=None, min_length=1, pattern=r"\S")
    kind: Literal["stand"]


class GestureAction(Value):
    """Set, or with `none` clear, the standing owner's gesture; refused while a hand is carrying or the owner is out of the house."""

    id: str | None = Field(default=None, min_length=1, pattern=r"\S")
    kind: Literal["gesture"]
    gesture: Gesture | Literal["none"]


class LookAction(Value):
    """Point the owner's eyes: `robot`, `away` (at nothing), or at the nearest person or thing the sentence describes; the owner must be in the house."""

    id: str | None = Field(default=None, min_length=1, pattern=r"\S")
    kind: Literal["look"]
    at: str = Field(min_length=1, pattern=r"\S")


class PutDownAction(Value):
    """Rest what a hand holds on the nearest free surface spot of what `on` describes; a standing owner steps to a floor spot within reach only when the target is out of reach, a sitting owner always stands and steps, and a lying one is refused."""

    id: str | None = Field(default=None, min_length=1, pattern=r"\S")
    kind: Literal["put_down"]
    on: str = Field(min_length=1, pattern=r"\S")
    hand: PersonHand | None = None


class PickUpAction(Value):
    """Take the nearest resting thing the sentence describes into a free hand; a standing owner steps to a floor spot within reach only when the thing is out of reach, a sitting owner always stands and steps, and a lying one is refused."""

    id: str | None = Field(default=None, min_length=1, pattern=r"\S")
    kind: Literal["pick_up"]
    object: str = Field(min_length=1, pattern=r"\S")


CHARACTER_ACTIONS = (
    MoveAction,
    LeaveAction,
    ArriveAction,
    StandAction,
    GestureAction,
    LookAction,
    PutDownAction,
    PickUpAction,
)
# The character actions the engine (`simulator/character_actions.py`) raises on
# for a body that cannot do them; authoring refuses them before the episode
# runs. `tests/test_character_refusals.py` holds the two to the same cases.
# Lying: they reach nothing, `look` needs eyes the engine refuses to point from
# the floor, and `leave` and `move` would otherwise stand them up without going
# through `stand`.
LYING_REFUSED = PickUpAction | PutDownAction | LookAction | LeaveAction | MoveAction
# Out of the house: `_here` and `_position` refuse a gesture nothing would see,
# a gaze pointed from nowhere, a step, a reach or a put-down measured from no
# spot, and a second way out. `arrive` is the mirror, refused from inside, and
# `fall` has its own check.
OUTSIDE_REFUSED = (
    GestureAction | LookAction | MoveAction | PickUpAction | PutDownAction | LeaveAction
)

Action = Annotated[
    SayAction
    | OpenDoorAction
    | FallAction
    | RingDoorbellAction
    | MoveAction
    | LeaveAction
    | ArriveAction
    | StandAction
    | GestureAction
    | LookAction
    | PutDownAction
    | PickUpAction,
    Field(discriminator="kind"),
]


class EpisodeStarted(Value):
    """Internal lifecycle event after episode setup; not a public sensor trigger."""

    kind: Literal["episode_started"]


class EpisodeElapsed(Value):
    """Internal clock event once at the authored positive offset from episode setup; reveals no external state."""

    kind: Literal["episode_elapsed"]
    seconds: float = Field(gt=0, allow_inf_nan=False)


class KnockFinished(Value):
    """Dispatches after the robot completes a physical knock on the named room door."""

    kind: Literal["robot_knock_finished"]
    room_id: str


class SpeechFinished(Value):
    """Dispatches only for completed speech perceived by the owning character in heard_by; interrupted or unheard speech does not dispatch."""

    kind: Literal["speech_finished"]
    speaker: str
    heard_by: str


class SpeechStarted(Value):
    """The owner hears speech begin; no words or unspoken remainder are disclosed."""

    kind: Literal["speech_started"]
    speaker: str
    heard_by: str


class SpeechProgress(Value):
    """An uninterrupted listener receives the committed prefix while speech is active."""

    kind: Literal["speech_progress"]
    speaker: str
    heard_by: str


class ReceivedObject(Value):
    """Dispatches when the owning character actually receives an object of the named kind."""

    kind: Literal["character_received_object"]
    character: str
    thing_kind: str = Field(min_length=1, pattern=THING_KIND.pattern)


class DoorbellRang(Value):
    """Dispatches to every character inside the house when a doorbell rings; it does not say who rang."""

    kind: Literal["doorbell_rang"]


class RobotCommandObserved(Value):
    """An owning character witnesses a robot command boundary: hears a say, sees any other command in line of sight at any distance."""

    kind: Literal["robot_command_observed"]
    command: str = Field(min_length=1)
    phase: Literal["started", "finished"]


On = Annotated[
    EpisodeStarted
    | EpisodeElapsed
    | KnockFinished
    | SpeechFinished
    | SpeechStarted
    | SpeechProgress
    | ReceivedObject
    | DoorbellRang
    | RobotCommandObserved,
    Field(discriminator="kind"),
]


class Moved(Value):
    """Additional state condition: at least one object of the named kind changed its surface location from the opening scene. This does not dispatch an event."""

    kind: Literal["moved"]
    thing_kind: str = Field(min_length=1, pattern=THING_KIND.pattern)

    def holds(self, scene: Scene, opening: Scene) -> bool:
        return any(
            thing.kind == self.thing_kind
            and thing.place is not None
            and (thing.place, thing.at) != (opening.things[name].place, opening.things[name].at)
            for name, thing in scene.things.items()
        )


class Holding(Value):
    """Additional state condition: the named actor currently holds an object of this kind. Perception still comes from the trigger; this condition dispatches no event."""

    kind: Literal["holding"]
    actor: str = Field(min_length=1, pattern=r"\S")
    thing_kind: str = Field(min_length=1, pattern=THING_KIND.pattern)

    def holds(self, scene: Scene, opening: Scene) -> bool:
        actor = scene.robot if self.actor == "robot" else scene.people[self.actor]
        return any(scene.things[name].kind == self.thing_kind for name in actor.holding.values())


class RobotInRoomCondition(Value):
    """Gate a perceived event on the robot's current room, never its private destination."""

    kind: Literal["robot_in_room"]
    room_id: str

    def holds(self, scene: Scene, opening: Scene) -> bool:
        return scene.robot.place == self.room_id


class DisplacedCount(Value):
    """Gate on how many objects of a kind have left their opening support, including held objects."""

    kind: Literal["displaced_count"]
    thing_kind: str = Field(min_length=1, pattern=THING_KIND.pattern)
    at_least: int = Field(ge=1)

    def holds(self, scene: Scene, opening: Scene) -> bool:
        return (
            sum(
                t.kind == self.thing_kind
                and (t.place, t.at, t.inside)
                != (opening.things[n].place, opening.things[n].at, opening.things[n].inside)
                for n, t in scene.things.items()
            )
            >= self.at_least
        )


class RestsOn(Value):
    """Gate on whether an object of a kind rests on one of a room's named spots; with `rests`
    false, on whether none does."""

    kind: Literal["rests_on"]
    thing_kind: str = Field(min_length=1, pattern=THING_KIND.pattern)
    place: str = Field(min_length=1, pattern=r"\S")
    at: tuple[str, ...] = Field(min_length=1)
    rests: bool = True

    def holds(self, scene: Scene, opening: Scene) -> bool:
        on = any(
            t.kind == self.thing_kind and t.place == self.place and t.at in self.at
            for t in scene.things.values()
        )
        return on == self.rests


Condition = Annotated[
    Moved | Holding | RobotInRoomCondition | DisplacedCount | RestsOn,
    Field(discriminator="kind"),
]


class FixedResponse(Value):
    """Execute the authored action sequence after a supported event, at most max_uses times."""

    mode: Literal["fixed"]
    max_uses: int = Field(default=1, ge=1)
    execution: Literal["sequence"] = "sequence"
    actions: tuple[Action, ...]
    allow_overlap: bool = False


# The runtime's own choices beside the authored ones: `none` when no authored
# condition held, `own_reply` when the character then answered in its own words.
RUNTIME_CHOICES = frozenset({"none", "own_reply"})


class SelectCandidate(Value):
    """An authored response intent: actions to run when its condition holds.

    The description is the condition. Silence is not a candidate: when no
    condition holds the runtime decides between silence and a short reply of
    the character's own (`simulator/reaction_runtime.py`), which is what a catch-all
    silence candidate used to decide wrongly — a direct question met silence.
    """

    id: str = Field(min_length=1, max_length=64, pattern=r"^[a-z][a-z0-9_-]*$")
    description: str = Field(min_length=1, pattern=r"\S")
    actions: tuple[Action, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _id_is_not_a_runtime_choice(self) -> SelectCandidate:
        if self.id in RUNTIME_CHOICES:
            raise ValueError(f"candidate id {self.id!r} is reserved for the runtime")
        return self


class LlmSelectResponse(Value):
    """Run the authored candidate whose condition holds, or the character's own reply.

    No candidates at all is a reaction that only ever answers in the
    character's own words, or stays silent.
    """

    mode: Literal["llm_select"]
    candidates: tuple[SelectCandidate, ...] = ()

    @model_validator(mode="after")
    def _candidate_ids_are_unique(self) -> LlmSelectResponse:
        ids = [candidate.id for candidate in self.candidates]
        duplicates = sorted({candidate_id for candidate_id in ids if ids.count(candidate_id) > 1})
        if duplicates:
            raise ValueError(f"selector candidate ids must be unique: {duplicates}")
        return self


Response = Annotated[FixedResponse | LlmSelectResponse, Field(discriminator="mode")]


def action_groups(response: FixedResponse | LlmSelectResponse) -> tuple[Value, ...]:
    """The action sequences a response can run: the one of a fixed response,
    the candidates of a select. Every walk over a reaction's actions goes
    through here, so what a group is has one spelling."""
    return (response,) if isinstance(response, FixedResponse) else response.candidates


class Reaction(Value):
    """A supported perceived event mapped to a response, optionally gated by prior reaction and state conditions."""

    id: str = Field(min_length=1)
    after: str | None = None
    after_action: str | None = Field(default=None, min_length=1)
    on: On
    conditions: tuple[Condition, ...] = ()
    response: Response


class UserModel(Value):
    """One owning character's executable event-to-response mappings."""

    reactions: tuple[Reaction, ...] = ()


def validate_dependencies(models: dict[str, UserModel]) -> None:
    rules = [r for model in models.values() for r in model.reactions]
    by_id = {r.id: r for r in rules}
    if len(by_id) != len(rules):
        raise ValueError("reaction ids must be globally unique")
    for rule in rules:
        if isinstance(rule.on, EpisodeStarted) and (rule.after or rule.conditions):
            raise ValueError(
                f"{rule.id}: episode_started cannot depend on later reactions or state changes"
            )
        seen = {rule.id}
        parent = rule.after
        while parent is not None:
            if parent not in by_id:
                raise ValueError(f"reaction {rule.id} has unknown dependency {parent}")
            if parent in seen:
                raise ValueError(f"reaction dependency cycle at {parent}")
            seen.add(parent)
            parent = by_id[parent].after
        if rule.after_action is not None and (
            rule.after is None
            or rule.after_action
            not in {
                action.id
                for group in action_groups(by_id[rule.after].response)
                for action in group.actions
            }
        ):
            raise ValueError(f"{rule.id}: after_action must name an action in its after rule")


def named_characters(models: dict[str, UserModel]) -> set[str]:
    names = set(models)
    for model in models.values():
        for rule in model.reactions:
            if isinstance(rule.on, SpeechFinished | SpeechStarted | SpeechProgress):
                names.update((rule.on.speaker, rule.on.heard_by))
            elif isinstance(rule.on, ReceivedObject):
                names.add(rule.on.character)
    return names - {"robot"}


def authored_action_ids(models: dict[str, UserModel]) -> set[str]:
    """Return unique episode-local IDs available to evaluation references."""
    ids = []
    for model in models.values():
        for reaction in model.reactions:
            response = reaction.response
            groups = (
                (response.actions,)
                if isinstance(response, FixedResponse)
                else tuple(candidate.actions for candidate in response.candidates)
            )
            for actions in groups:
                ids.extend(action.id for action in actions if action.id is not None)
    if len(ids) != len(set(ids)):
        raise ValueError("authored action IDs must be unique within an episode")
    return set(ids)
