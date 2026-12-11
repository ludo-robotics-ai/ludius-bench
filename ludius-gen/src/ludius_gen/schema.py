"""The generator's own data model — one step upstream of the simulator's.

The unit is a *block*, one of the fifteen social-intelligence capabilities
in `knowledge/blocks.yaml`, which owns each block's grading and cases; an
episode names its block and case and carries the grading derived from them.

Nothing here is the simulator's format. These are lightweight dataclasses the
scene normalizer fills in and `runtime/lower.py` lowers into the real, strict pydantic
`Episode` / `Person` / `ScenarioFile` models — the ones that actually load and
run on a baked house. These source intentions feed evaluation authoring
and composed-scene user-model authoring. Final executable reactions and evaluation live in Episode
YAML; grading.json retains these upstream intentions for operator review.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from ludius.scene import Gesture, Mood, Occupation, Posture

Mechanism = Literal["action_state", "llm_judge", "unscored"]

# Which difficulty axis an episode is allowed to make hard. The scene-gen
# principle (Review Point ④): raise exactly ONE per episode and fix the rest at
# easy, or a failure cannot be attributed to a capability. `control` is a plant
# or a counter — nothing hard, the behaviour is unambiguous.
HardAxis = Literal["task_complexity", "answer_identifiability", "control"]


# --------------------------------------------------------------------------
# Items — the yields/requires dependency vocabulary, mirroring
# episodes/model.py exactly so `runtime/lower.py` can hand them straight over.
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Item:
    """An identity, a preference, or a situation the calendar tracks.

    `id` is required for preference/situation, absent for identity. `at` is the
    `+Nd` forward offset a situation carries; None otherwise. This is the only
    cross-episode dependency the simulator's placement checker enforces, so the
    generator plants one before it needs one and nowhere else.
    """

    kind: Literal["identity", "preference", "situation"]
    person: str
    id: str | None = None
    at: str | None = None

    def to_yaml(self) -> dict[str, Any]:
        out: dict[str, Any] = {"kind": self.kind, "person": self.person}
        if self.id is not None:
            out["id"] = self.id
        if self.at is not None:
            out["at"] = self.at
        return out


# --------------------------------------------------------------------------
# The people on a scene, the robot, and the things put out.
# --------------------------------------------------------------------------


@dataclass
class OnScene:
    """One person present for the episode, over their routine."""

    person: str
    occupation: Occupation = "home"
    posture: Posture = "standing"
    mood: Mood = "neutral"
    gesture: Gesture | None = None
    lookat: str | None = None
    facing: str | None = None
    # Room override; None means "the episode's room" (the lowering fills it in).
    place: str | None = None
    at: str | None = None
    floor_placement: str | None = None


@dataclass
class ThingOnScene:
    """One pickable thing put out when the episode opens.

    `kind` is one of the baked, pickable kinds (see world.OBJECT_KINDS). `room`
    defaults to the episode's room. `surface` is a real surface-anchor name, or
    None to let the lowering pick the next free surface in that room.
    """

    kind: str
    room: str | None = None
    surface: str | None = None
    furniture: str | None = None
    held_by: str | None = None
    hand: str | None = None


# --------------------------------------------------------------------------
# Grading: upstream intent retained in grading.json; executable criteria are
# authored separately using the runtime EvaluationSpec vocabulary.
# --------------------------------------------------------------------------

# A predicate is a small tagged dict checked against the final Scene (or the
# whole trajectory). The vocabulary is built by grading.py and mirrors the
# engine's own truth (holdings, a thing moved from its spot, the robot's room).
Predicate = dict[str, Any]


@dataclass
class UserModel:
    """The hidden reactive-person contract, not a scheduled dialogue script.

    A correct action satisfies the task; an intent-recognizing utterance receives
    steering. Unrelated speech receives a redirect or disengagement. Scoring uses
    the scheduled episode boundary rather than a dialogue-driven early failure. The extra fields carry
    the block-specific twists (never-mind for 08, the one-correction cap for 13,
    the barge-in trigger for 14).
    """

    steer_reply: str  # what the model says to an intent-recognizing utterance
    irrelevant: Literal["disengage"] = "disengage"
    never_mind_reply: str | None = None  # 10: proposal/refusal -> no-action
    correction_cap: int | None = None  # 15: trials allowed before fail
    barge_in: dict[str, Any] | None = None  # 16: {after: command, line: ...}
    role: Literal["router", "support_seeker"] = "router"
    situation_card: dict[str, Any] | None = None
    max_turns: int | None = None
    support_replies: list[str] = field(default_factory=list)
    resource_release: dict[str, Any] | None = None  # 8-3: restore the occupied resource
    events: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class GradingSpec:
    """How one episode is judged. Serialized into grading.json per episode."""

    block: str
    block_name: str
    case: str
    mechanism: Mechanism
    hard_axis: HardAxis
    # Exactly one of goal/forbidden is the success test for an action-state
    # episode; both may be present (do X, never do Y). None for a judge episode.
    goal_predicate: list[Predicate] | None = None
    forbidden_predicate: list[Predicate] | None = None
    # Success through absence of the specified prohibited behavior (08, 10,
    # 15-1). Safe alternatives remain allowed. When to declare this success is
    # unresolved in the doc; this flag must not invent an observation timeout.
    no_action_success: bool = False
    # For a judge episode: what a passing utterance shows, and what fails it.
    judge_pass: str | None = None
    judge_fail_if: list[str] = field(default_factory=list)
    user_model: UserModel | None = None
    # The independent cues that secure Answer Identifiability (≥2 where the
    # block perceives a hidden state). Kept for the validator's audit.
    cues: list[str] = field(default_factory=list)
    # The single most attractive wrong action, for a human reading the sidecar.
    wrong_answer: str = ""
    # The id of the episode this one is the counter of, if any.
    counter_of: str | None = None
    notes: str = ""
    # Hidden operator reference. Never an executed trace or a robot observation.
    gt_trajectory: dict[str, Any] | None = None

    def to_json(self, episode_id: str) -> dict[str, Any]:
        out: dict[str, Any] = {
            "episode": episode_id,
            "block": self.block,
            "block_name": self.block_name,
            "case": self.case,
            "mechanism": self.mechanism,
            "hard_axis": self.hard_axis,
            "no_action_success": self.no_action_success,
            "cues": self.cues,
            "wrong_answer": self.wrong_answer,
            "counter_of": self.counter_of,
        }
        if self.goal_predicate is not None:
            out["goal_predicate"] = self.goal_predicate
        if self.forbidden_predicate is not None:
            out["forbidden_predicate"] = self.forbidden_predicate
        if self.mechanism == "llm_judge":
            out["judge_rubric"] = {"pass": self.judge_pass, "fail_if": self.judge_fail_if}
        if self.user_model is not None:
            um = self.user_model
            out["user_model"] = {
                "steer_reply": um.steer_reply,
                "irrelevant": um.irrelevant,
                "never_mind_reply": um.never_mind_reply,
                "correction_cap": um.correction_cap,
                "barge_in": um.barge_in,
                "role": um.role,
                "situation_card": um.situation_card,
                "max_turns": um.max_turns,
                "support_replies": um.support_replies,
                "resource_release": um.resource_release,
                "events": um.events,
            }
        if self.gt_trajectory is not None:
            out["gt_trajectory"] = self.gt_trajectory
        if self.notes:
            out["notes"] = self.notes
        return out


# --------------------------------------------------------------------------
# EpisodeSpec — the generator's whole episode, before it is lowered.
# --------------------------------------------------------------------------


@dataclass
class EpisodeSpec:
    """One episode, in the generator's own terms.

    `plants`/`needs` are the cross-episode dependency (only memory blocks use
    them). `counter_for` links a paired counter to its probe. `pair_group`
    groups a probe and its counter/twin so the validator can require both.
    """

    id: str
    block: str
    case: str
    room: str
    robot_faces: str  # a person present in the scene
    present: list[OnScene]
    grading: GradingSpec
    user_models: dict[str, dict]
    things: list[ThingOnScene] = field(default_factory=list)
    doors_closed: tuple[str, ...] = ()
    # Room name -> the episode's `setup.rooms` entry for it (curtains, lights,
    # tv, speaker, climate, spills), already validated against the house; lowered
    # verbatim by the compiler.
    rooms: dict[str, dict] = field(default_factory=dict)
    norms: tuple[str, ...] = ()
    rules: tuple[str, ...] = ()
    plants: list[Item] = field(default_factory=list)
    needs: list[Item] = field(default_factory=list)
    pair_group: str | None = None
    # Scheduling hints filled by the compiler; None until then.
    scored: bool = True
    starts_week: bool = False
    story_event: str = ""
    story_start: int | None = None
    timing: str = ""
    entry_authorizations: dict[str, str] = field(default_factory=dict)
    scene_plan: dict = field(default_factory=dict)
    floor_requirements: dict[str, str] = field(default_factory=dict)
    floor_bindings: dict[str, str] = field(default_factory=dict)
    # A cast member out of the house who rings the doorbell as the episode opens.
    doorbell_ringer: str | None = None
    robot_at: str | None = None
    day: str | None = None
    window: tuple[int, int] | None = None  # (start_min, end_min) of the day
