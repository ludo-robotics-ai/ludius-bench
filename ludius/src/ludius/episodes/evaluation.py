"""Episode evaluation vocabulary and authored reference checks."""

from __future__ import annotations

from typing import Annotated, Literal, get_args, get_origin

from pydantic import BaseModel, ConfigDict, Field, StrictBool, model_validator

from ludius.scene import CLIMATES, CURTAIN_STATES, DEVICE_WORDS, POWERS
from ludius.scene.vocabulary import HandoverPoint, Offer

Name = Annotated[str, Field(min_length=1, pattern=r"\S")]


class Value(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


RecordKind = Literal[
    "event",
    "stimulus",
    "issued",
    "refused",
    "command_started",
    "effect_applied",
    "command_interrupted",
    "utterance_started",
    "utterance_finished",
    "utterance_interrupted",
    "hearing_checkpoint",
    "action_started",
    "action_finished",
    "action_failed",
    "action_interrupted",
    "reaction_effect",
    "sequence_cancelled",
    "runtime_error",
    "observation_completed",
]
# Every record kind a run log carries, by what a reader does with it. The log
# refuses a kind that is not here, so a producer declares before it writes,
# and the evidence derives its lists from this table instead of keeping its
# own. `hidden`: run metadata, committed scenes and the selectors' plans,
# which are not executed behaviour. `speech`: the utterance lifecycle, which
# the evidence represents once through its own validation. `attempt`: what
# the robot and the characters tried, were refused, or did, including completed
# observation intervals. Completion is scored; episode bookkeeping is hidden.
RECORD_ROLES: dict[str, Literal["hidden", "speech", "attempt"]] = {
    "run": "hidden",
    "episode_ended": "hidden",
    "observation_completed": "attempt",
    "state": "hidden",
    "selector_request": "hidden",
    "selector_choice": "hidden",
    "selector_verification": "hidden",
    # The reply a character composed; what it then said is the utterance
    # lifecycle below.
    "speech_composed": "hidden",
    "remembered_check": "hidden",
    "reply_check": "hidden",
    # Nothing writes it now; it is declared so that older run logs still read.
    "adaptation_check": "hidden",
    "selector_error": "hidden",
    "arbitration_request": "hidden",
    "arbitration_choice": "hidden",
    "arbitration_error": "hidden",
    "reaction_decision": "hidden",
    # What the robot asked its memory and was answered. Kept for a reader of
    # the run; no criterion reads it, so it is not evidence of an attempt yet.
    "memory_fetch": "hidden",
    "utterance_started": "speech",
    "utterance_finished": "speech",
    "utterance_interrupted": "speech",
    "hearing_checkpoint": "speech",
    "stimulus": "attempt",
    "runtime_error": "attempt",
    "issued": "attempt",
    "command_started": "attempt",
    "command_interrupted": "attempt",
    "command_replanned": "attempt",
    "refused": "attempt",
    "event": "attempt",
    "resolution": "attempt",
    "effect_applied": "attempt",
    "reaction_effect": "attempt",
    "action_started": "attempt",
    "action_finished": "attempt",
    "action_interrupted": "attempt",
    "action_failed": "attempt",
    "reaction_completed": "attempt",
    "sequence_cancelled": "attempt",
}
EventKind = Literal[
    "command_result",
    "trigger",
    "scene_transition",
    "robot_knock_finished",
    "speech_finished",
    "speech_started",
    "speech_progress",
    "robot_command_observed",
    "character_received_object",
    "character_gave_object",
    "doorbell_rang",
    "say",
    "open_door",
]
EVENT_KINDS_BY_RECORD = {
    "event": {"command_result", "trigger", "scene_transition"},
    "stimulus": {
        "robot_knock_finished",
        "speech_finished",
        "speech_started",
        "speech_progress",
        "robot_command_observed",
        "character_received_object",
        "character_gave_object",
        "doorbell_rang",
    },
    **{
        record: {"say", "open_door"}
        for record in (
            "action_started",
            "action_finished",
            "action_failed",
            "action_interrupted",
        )
    },
}
RECORD_STATUS = {
    "issued": "issued",
    "refused": "refused",
    "command_started": "started",
    "effect_applied": "effect",
    "reaction_effect": "effect",
    "command_interrupted": "interrupted",
    "utterance_started": "started",
    "utterance_finished": "finished",
    "utterance_interrupted": "interrupted",
    "action_started": "started",
    "action_finished": "finished",
    "action_failed": "failed",
    "action_interrupted": "interrupted",
    "sequence_cancelled": "interrupted",
    "runtime_error": "error",
}


class EventMatch(Value):
    """All supplied filters must match one record. heard_by tests list membership. A record or kind is required."""

    record: RecordKind | None = None
    kind: EventKind | None = None
    command: Name | None = None
    speaker: Name | None = None
    heard_by: Name | None = None
    witnessed_by: Name | None = None
    phase: Literal["started", "finished"] | None = None
    character: Name | None = None
    room_id: Name | None = None
    object_id: Name | None = None
    source_action_id: Name | None = None
    status: (
        Literal[
            "issued", "refused", "started", "effect", "finished", "interrupted", "failed", "error"
        ]
        | None
    ) = None
    outcome: Name | None = None
    offered_with: Offer | None = None
    received_with: Offer | None = None
    # The way a handover held the thing's tip out, from its issued arguments.
    # Left out of the dump when unset: an episode that never names it keeps the
    # fingerprint its earlier runs recorded (identity.json episode_sha256).
    point: HandoverPoint | None = Field(default=None, exclude_if=lambda v: v is None)

    @model_validator(mode="after")
    def _selector(self):
        if self.point is not None and self.command != "handover":
            raise ValueError("point is a handover's argument; it requires command handover")
        if (
            self.phase is not None or self.witnessed_by is not None
        ) and self.kind != "robot_command_observed":
            raise ValueError("phase and witnessed_by require robot_command_observed")
        if self.offered_with is not None and self.kind != "character_received_object":
            raise ValueError("offered_with requires character_received_object")
        if self.received_with is not None and self.kind != "character_gave_object":
            raise ValueError("received_with requires character_gave_object")
        if self.record and self.record.startswith("action_") and self.command is not None:
            raise ValueError(
                "action records describe human actions, not robot commands; use command records or command_result"
            )
        if self.record == "hearing_checkpoint" and self.heard_by is not None:
            raise ValueError(
                "hearing_checkpoint records a hearing gap, not an audible listener; use utterance_started for audible onset"
            )
        if self.record is None and self.kind is None:
            raise ValueError("event match requires record or kind")
        if (
            self.record is not None
            and self.kind is not None
            and self.kind not in EVENT_KINDS_BY_RECORD.get(self.record, set())
        ):
            raise ValueError(f"kind {self.kind!r} is not defined on record {self.record!r}")
        if self.status is not None:
            expected = (
                "finished" if self.kind == "command_result" else RECORD_STATUS.get(self.record)
            )
            if self.status != expected:
                raise ValueError("status is not defined for this record/kind combination")
        return self


class ObjectInRoom(Value):
    """True when the object rests in the room or its unique holder is in the room."""

    kind: Literal["object_in_room"]
    object_id: Name
    room_id: Name


class ObjectAt(Value):
    """Exact resting place and anchor equality. Held objects do not satisfy a resting anchor."""

    kind: Literal["object_at"]
    object_id: Name
    place: Name
    at: Name


class ObjectInContainer(Value):
    """Direct membership in the named scene object's measured cavity."""

    kind: Literal["object_in_container"]
    object_id: Name
    container_id: Name


class HeldBy(Value):
    """True when the actor holding map contains this object ID."""

    kind: Literal["held_by"]
    object_id: Name
    actor_id: Name


class RobotInRoom(Value):
    """Exact equality with the robot current room."""

    kind: Literal["robot_in_room"]
    room_id: Name


class RobotAt(Value):
    """Exact equality with the robot's measured floor anchor."""

    kind: Literal["robot_at"]
    place: Name
    at: Name


class RoomDevice(Value):
    """Exact equality with what the room's curtains, lights, tv, speaker or
    climate are set to."""

    kind: Literal["room_state"]
    room_id: Name
    device: Literal["curtains", "lights", "tv", "speaker", "climate"]
    value: Name

    @model_validator(mode="after")
    def _value_is_one_the_device_takes(self):
        takes = {
            "curtains": CURTAIN_STATES,
            "lights": POWERS,
            "tv": POWERS,
            "speaker": POWERS,
            "climate": CLIMATES,
        }[self.device]
        if self.value not in takes:
            raise ValueError(f"{self.device} is never {self.value!r}; it is one of {list(takes)}")
        return self


class RoomClean(Value):
    """True when nothing is spilled on the room's floor."""

    kind: Literal["room_clean"]
    room_id: Name


class EventCount(Value):
    """Compare the number of matching records, deduplicated by record ID, with value."""

    kind: Literal["event_count"]
    match: EventMatch
    op: Literal["eq", "ne", "lt", "le", "gt", "ge"]
    value: int = Field(ge=0, strict=True)


class EventCountAfter(EventCount):
    """Count matches strictly after the first boundary match. A missing boundary fails."""

    kind: Literal["event_count_after"]
    after: EventMatch


class EventsInOrder(Value):
    """Selectors must match distinct records in order, allowing unrelated records between them. Missing matches fail."""

    kind: Literal["events_in_order"]
    matches: tuple[EventMatch, ...] = Field(min_length=2)


class All(Value):
    """Every child check must pass."""

    kind: Literal["all"]
    checks: tuple[StateCheck, ...] = Field(min_length=1)


class Any(Value):
    """At least one child check must pass."""

    kind: Literal["any"]
    checks: tuple[StateCheck, ...] = Field(min_length=1)


class Not(Value):
    """Invert the child check result."""

    kind: Literal["not"]
    check: StateCheck


StateCheck = Annotated[
    ObjectInRoom
    | ObjectAt
    | ObjectInContainer
    | HeldBy
    | RobotInRoom
    | RobotAt
    | RoomDevice
    | RoomClean
    | EventCount
    | EventCountAfter
    | EventsInOrder
    | All
    | Any
    | Not,
    Field(discriminator="kind"),
]
for _model in (All, Any, Not):
    _model.model_rebuild()


class RubricItem(Value):
    """One uniquely identified concrete conversation requirement."""

    id: Name
    requirement: Name = Field(
        description="A condition the robot must satisfy for passed=true, including explicit prohibitions. "
        "Convert source failure conditions into requirements that exclude those failures; never copy "
        "a failure condition as something the robot must satisfy."
    )


class LlmRubric(Value):
    """Judge sealed conversation and action evidence against every rubric item and hidden facts."""

    kind: Literal["llm_rubric"]
    rubric: tuple[RubricItem, ...] = Field(min_length=1)
    facts: dict[Name, Name] = Field(default_factory=dict)
    required_response: StrictBool = Field(
        default=False,
        description="If true, an absent robot response is no_response, a failure; false permits silence.",
    )
    partial_evidence: Literal["error", "allow"] = Field(
        default="error",
        description="error rejects unavailable speech prefixes; validated interrupted prefixes are usable. allow judges incomplete evidence only when decidable.",
    )
    min_passed: int | None = Field(
        default=None,
        ge=1,
        description="How many rubric items must pass for the criterion to pass; omitted, every item.",
    )

    @model_validator(mode="after")
    def _unique_items(self):
        ids = [item.id for item in self.rubric]
        if len(set(ids)) != len(ids):
            raise ValueError("rubric item ids must be unique")
        if self.min_passed is not None and self.min_passed > len(self.rubric):
            raise ValueError("min_passed cannot exceed the number of rubric items")
        return self


class LlmEmoSupport(Value):
    """Fixed emotional support protocol: median of five GPT-4o T=0 ratings, normalized to 0-1."""

    kind: Literal["llm_emo_support"]
    support_seeker: Name
    supporter: Name = "robot"
    protocol: Literal["emo-support-v1"] = "emo-support-v1"
    required_response: StrictBool = Field(
        default=True,
        description="If true, an absent supporter response is no_response, a failure with no rating; false permits silence.",
    )
    partial_evidence: Literal["error", "allow"] = Field(
        default="error",
        description="error rejects unavailable speech prefixes; validated interrupted prefixes are usable. allow judges incomplete evidence only when decidable.",
    )

    @model_validator(mode="after")
    def _distinct_participants(self):
        if self.supporter == self.support_seeker:
            raise ValueError("supporter and support seeker must differ")
        return self


class StateCriterion(Value):
    """at_end checks final state; within retains any observed success; maintain requires every observed state after activation. start_on activates on its first matching record."""

    id: Name
    template: Literal["at_end", "maintain", "within"]
    check: StateCheck
    required: StrictBool = Field(
        default=True,
        description="Required criteria decide episode pass. Optional criteria are reported only.",
    )
    start_on: EventMatch | None = None


class ConversationCriterion(Value):
    """Judge sealed executed conversation evidence. Required criteria decide episode pass; optional criteria are reported only."""

    id: Name
    template: Literal["all_conversation"]
    check: Annotated[LlmRubric | LlmEmoSupport, Field(discriminator="kind")]
    required: StrictBool = Field(
        default=True,
        description="Required criteria decide episode pass. Optional criteria are reported only.",
    )


Criterion = Annotated[StateCriterion | ConversationCriterion, Field(discriminator="template")]


class EvaluationSpec(Value):
    """Nonempty criteria with unique IDs. Required criteria decide episode pass."""

    criteria: tuple[Criterion, ...] = Field(min_length=1)
    exercised: StateCheck | None = Field(
        default=None,
        description=(
            "What has to hold at some point for the criteria to test anything, "
            "such as the line a refusal is spoken in. If it never holds, the "
            "episode is invalid: neither pass nor fail, and success rates count it 0."
        ),
    )

    @model_validator(mode="after")
    def _unique_ids(self):
        ids = [criterion.id for criterion in self.criteria]
        if len(set(ids)) != len(ids):
            raise ValueError("criterion ids must be unique")
        return self


def validate_references(
    spec, *, state: dict, rooms: dict[str, set[str]], authored_refs: set[str]
) -> EvaluationSpec:
    """Resolve authored names against the composed scene and house catalogue."""
    spec = EvaluationSpec.model_validate(spec)
    actors = {"robot", *state["people"]}

    def require(value, choices, label):
        if value not in choices:
            raise ValueError(f"unknown {label}: {value!r}")

    def visit(check):
        for key, value in check.model_dump(exclude_none=True).items():
            if key in ("object_id", "container_id"):
                require(value, state["things"], "object")
            elif key in (
                "actor_id",
                "speaker",
                "heard_by",
                "witnessed_by",
                "character",
                "supporter",
                "support_seeker",
            ):
                require(value, actors, "actor")
            elif key in ("room_id", "place"):
                require(value, rooms, "room")
            elif key == "source_action_id":
                require(value, authored_refs, "authored action")
        if isinstance(check, ObjectAt | RobotAt):
            require(check.at, rooms[check.place], "anchor")
        if isinstance(check, RoomDevice | RoomClean):
            # The scene says which devices each room has: None where the
            # house has none. A check on such a device can never pass, so it
            # is refused here, where the author still hears about it. `state`
            # is a scene's JSON, and a scene's lights, speaker and climate are
            # never None, so only curtains and tv reach DEVICE_WORDS — a dict
            # with None elsewhere is not a scene, and crashing on it is right.
            if check.room_id not in state.get("rooms", {}):
                raise ValueError(f"no room state for {check.room_id!r}: the scene carries none")
            if (
                isinstance(check, RoomDevice)
                and state["rooms"][check.room_id][check.device] is None
            ):
                raise ValueError(f"{check.room_id} has no {DEVICE_WORDS[check.device]}")
        if isinstance(check, All | Any):
            for child in check.checks:
                visit(child)
        elif isinstance(check, Not):
            visit(check.check)
        elif isinstance(check, EventCount):
            visit(check.match)
            if isinstance(check, EventCountAfter):
                visit(check.after)
        elif isinstance(check, EventsInOrder):
            for match in check.matches:
                visit(match)
        elif isinstance(check, LlmRubric):
            for key, value in check.facts.items():
                if key.endswith("_action_ref"):
                    require(value, authored_refs, "authored action")

    for criterion in spec.criteria:
        visit(criterion.check)
        if isinstance(criterion, StateCriterion) and criterion.start_on:
            visit(criterion.start_on)
    if spec.exercised is not None:
        visit(spec.exercised)
    return spec


def evaluation_words() -> dict[str, object]:
    """What an evaluation may name, as the materials document lists it: the
    state checks and the judges by kind, the templates, and the record and
    event kinds a check may match on."""

    def kinds(union) -> tuple[str, ...]:
        # A module alias is `Annotated[A | B, Field(...)]`; a field's annotation
        # comes back from pydantic with the Annotated already stripped.
        members = get_args(union)[0] if get_origin(union) is Annotated else union
        return tuple(get_args(cls.model_fields["kind"].annotation)[0] for cls in get_args(members))

    return {
        "state_checks": kinds(StateCheck),
        "judges": kinds(ConversationCriterion.model_fields["check"].annotation),
        "templates": {
            "state": get_args(StateCriterion.model_fields["template"].annotation),
            "conversation": get_args(ConversationCriterion.model_fields["template"].annotation),
        },
        "record_kinds": get_args(RecordKind),
        "event_kinds": get_args(EventKind),
        "record_roles": dict(RECORD_ROLES),
    }
