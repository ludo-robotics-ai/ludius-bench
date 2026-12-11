"""Evaluation authoring and exact, deterministic reference binding."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict
from typing import Literal, Protocol

from ludius.episodes.evaluation import EvaluationSpec, validate_references
from ludius.scoring.protocol import load_protocol
from pydantic import BaseModel, ConfigDict, Field, model_validator

from ludius_gen.answers.trajectory_contracts import build_terminal
from ludius_gen.initial_reactions import initial_action
from ludius_gen.prompt_resources import evaluation_guide
from ludius_gen.runtime.review_rules import evaluation_errors
from ludius_gen.schema import EpisodeSpec

REFERENCE_FIELDS = {
    "object_id": "object",
    "actor_id": "actor",
    "speaker": "actor",
    "heard_by": "actor",
    "character": "actor",
    "supporter": "actor",
    "support_seeker": "actor",
    "room_id": "room",
    "place": "room",
    "at": "anchor",
    "source_action_id": "action",
}


class StructuredAuthor(Protocol):
    def author(self, *, name, output_model, system, inputs, validate) -> BaseModel: ...


class ReferenceBinding(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    symbol: str = Field(min_length=1, pattern=r"^[^@\s]+$")
    category: Literal["actor", "object", "room", "anchor", "action"]
    source: str = Field(
        min_length=1, description="Explicit catalogue source ID, never a kind selector."
    )
    requirement: str = Field(
        default="", description="For actions, the fixed authored action needed."
    )


class RequirementProvenance(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    requirement_id: str
    criterion_ids: tuple[str, ...] = Field(min_length=1)


class EvaluationPlan(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    evaluation: EvaluationSpec
    bindings: tuple[ReferenceBinding, ...] = ()
    provenance: tuple[RequirementProvenance, ...] = Field(min_length=1)

    @property
    def action_requirements(self) -> tuple[ReferenceBinding, ...]:
        return tuple(b for b in self.bindings if b.category == "action")

    @model_validator(mode="after")
    def _references(self):
        symbols = [b.symbol for b in self.bindings]
        if len(set(symbols)) != len(symbols):
            raise ValueError("ambiguous binding: duplicate symbol")
        requirements = [p.requirement_id for p in self.provenance]
        if len(set(requirements)) != len(requirements):
            raise ValueError("duplicate requirement provenance")
        ids = {c.id for c in self.evaluation.criteria}
        for p in self.provenance:
            if not set(p.criterion_ids) <= ids:
                raise ValueError("unknown provenance criterion")
        if set().union(*(set(p.criterion_ids) for p in self.provenance)) != ids:
            raise ValueError("every criterion requires intent provenance")
        _replace(self.evaluation.model_dump(), {b.symbol: b for b in self.bindings}, None)
        return self


def _replace(value, bindings, resolve, *, facts=False, validate_literal=None):
    if isinstance(value, list | tuple):
        return [_replace(v, bindings, resolve, validate_literal=validate_literal) for v in value]
    if not isinstance(value, dict):
        return value
    result = {}
    for key, child in value.items():
        category = "action" if facts and key.endswith("_action_ref") else None
        if not facts:
            category = REFERENCE_FIELDS.get(key)
        if category and isinstance(child, str) and child.startswith("@"):
            symbol = child[1:]
            if symbol not in bindings:
                raise ValueError(f"unknown symbol: {symbol}")
            binding = bindings[symbol]
            if binding.category != category:
                raise ValueError(f"symbol {symbol} requires {category} binding")
            result[key] = child if resolve is None else resolve(binding)
        elif category and isinstance(child, str) and validate_literal is not None:
            validate_literal(category, child)
            result[key] = child
        elif key == "facts":
            result[key] = _replace(
                child, bindings, resolve, facts=True, validate_literal=validate_literal
            )
        elif key in {"rubric", "facts"} or facts:
            result[key] = child
        else:
            result[key] = _replace(child, bindings, resolve, validate_literal=validate_literal)
    return result


def lower_evaluation(
    plan: EvaluationPlan,
    *,
    state: dict,
    rooms: dict[str, set[str]],
    authored_refs: set[str],
    action_bindings: dict[str, str],
    source_bindings: dict[str, str],
) -> EvaluationSpec:
    """Replace exact symbolic reference values; never alter scoring decisions.

    source_bindings maps catalogue source IDs to composed IDs. Action bindings
    map declared action symbols to actual episode-local authored action IDs.
    """
    plan = EvaluationPlan.model_validate(plan)

    def resolve(binding):
        catalogue = action_bindings if binding.category == "action" else source_bindings
        key = binding.symbol if binding.category == "action" else binding.source
        if key not in catalogue:
            raise ValueError(f"missing {binding.category} binding: {key}")
        result = catalogue[key]
        if not isinstance(result, str) or not result or result.startswith("@"):
            raise ValueError(f"ambiguous or invalid binding: {key}")
        return result

    object_ids = {}
    for binding in plan.bindings:
        resolved = resolve(binding)
        if binding.category == "object":
            if resolved in object_ids and object_ids[resolved] != binding.source:
                raise ValueError("ambiguous object binding: distinct sources share an instance")
            object_ids[resolved] = binding.source
    lowered = _replace(plan.evaluation.model_dump(), {b.symbol: b for b in plan.bindings}, resolve)
    return validate_references(lowered, state=state, rooms=rooms, authored_refs=authored_refs)


def evaluation_manifest(spec: EpisodeSpec, *, context: dict | None = None) -> dict:
    """Pre-composition sources distinguish every object by authored ordinal."""
    grading = spec.grading.to_json(spec.id)
    actions = {"opening": initial_action(spec.user_models)["text"]}
    um = spec.grading.user_model
    if um is not None:
        for slot in ("steer_reply", "never_mind_reply"):
            text = getattr(um, slot)
            if text:
                actions[f"user_model.{slot}"] = text
        actions.update(
            {
                f"user_model.support_replies:{i}": text
                for i, text in enumerate(um.support_replies)
                if text
            }
        )
    actions.update(
        {
            f"fall:{owner}": f"{owner} falls onto the measured floor placement in {room}."
            for owner, room in spec.floor_requirements.items()
        }
    )
    if spec.doorbell_ringer is not None:
        actions[f"doorbell:{spec.doorbell_ringer}"] = f"{spec.doorbell_ringer} rings the doorbell."
    requirements = {}
    for group in ("goal_predicate", "forbidden_predicate"):
        for index, predicate in enumerate(grading.get(group, [])):
            requirements[f"{group}:{index}"] = predicate
    if spec.grading.judge_pass:
        requirements["judge_pass"] = spec.grading.judge_pass
    for index, forbidden in enumerate(spec.grading.judge_fail_if):
        requirements[f"judge_fail_if:{index}"] = forbidden
    house_rooms = (context or {}).get("rooms", {})
    room_ids = {spec.room, *spec.doors_closed, *spec.entry_authorizations, *house_rooms}
    room_ids.update(t.room for t in spec.things if t.room)
    room_ids.update(p.place for p in spec.present if p.place)
    for predicate in (spec.grading.goal_predicate or []) + (spec.grading.forbidden_predicate or []):
        room_ids.update(predicate[k] for k in ("room", "place") if k in predicate)
    terminal = (spec.grading.gt_trajectory or {}).get("terminal") or build_terminal(
        grading, no_action=spec.grading.no_action_success, contract_issues=[]
    )
    for i, requirement in enumerate(terminal.get("event_requirements", [])):
        requirements[f"event_requirement:{i}"] = requirement
    if spec.grading.user_model and spec.grading.user_model.correction_cap is not None:
        requirements["correction_cap"] = spec.grading.user_model.correction_cap
    if not requirements:
        requirements["task_intent"] = spec.grading.notes or initial_action(spec.user_models)["text"]
    return {
        "episode": asdict(spec),
        "grading_intent": grading,
        "temporal_contract": terminal,
        "context": context or {},
        "requirements": requirements,
        "sources": {
            "actions": actions,
            "actors": {f"actor:{p.person}": p.person for p in spec.present}
            | {"actor:robot": "robot"},
            "objects": {
                f"object:{i}": {"ordinal": i, **asdict(t)} for i, t in enumerate(spec.things)
            },
            "rooms": {f"room:{room}": room for room in sorted(room_ids)}
            | {f"object_room:{i}": t.room or spec.room for i, t in enumerate(spec.things)},
            "anchors": {
                f"object_anchor:{i}": {"ordinal": i, "surface": t.surface}
                for i, t in enumerate(spec.things)
            }
            | {
                f"anchor:{room}:{anchor}": anchor
                for room, anchors in house_rooms.items()
                for anchor in anchors
            },
        },
        "reference_trajectory_policy": "Reference trajectory is an example, not the exclusive valid solution.",
    }


def episode_words(spec: EpisodeSpec) -> str:
    """The episode's own text: its lines, its interaction replies and its things.

    What a rubric may talk about; the block catalogue's examples are not in it.
    """
    lines = [
        action["text"]
        for model in spec.user_models.values()
        for reaction in model.get("reactions", [])
        for group in (
            reaction["response"].get("actions", []),
            *(c["actions"] for c in reaction["response"].get("candidates", [])),
        )
        for action in group
        if action.get("text")
    ]
    um = spec.grading.user_model
    if um is not None:
        lines += [um.steer_reply or "", um.never_mind_reply or "", *um.support_replies]
    lines += [t.kind.replace("_", " ") for t in spec.things]
    lines.append(spec.grading.notes or "")
    return "\n".join(lines)


def author_evaluation(
    spec: EpisodeSpec,
    author: StructuredAuthor,
    *,
    context: dict | None = None,
    cast: Iterable[str] = (),
) -> EvaluationPlan | None:
    if not spec.scored or spec.grading.mechanism == "unscored":
        return None
    support_required = (
        spec.grading.user_model and spec.grading.user_model.role == "support_seeker"
    ) or (spec.grading.gt_trajectory or {}).get("terminal", {}).get("judge_protocol")
    support_protocol_validated = False
    if support_required:
        load_protocol("emo-support-v1")
        support_protocol_validated = True
    predicates = (spec.grading.goal_predicate or []) + (spec.grading.forbidden_predicate or [])
    if any(p.get("kind") == "resource_forced" for p in predicates):
        raise ValueError("unsupported capability: resource_forced")
    if spec.grading.no_action_success or (
        spec.grading.user_model and spec.grading.user_model.never_mind_reply
    ):
        raise ValueError(
            "unsupported capability: cancelled/no-action success boundary is unresolved"
        )
    manifest = evaluation_manifest(spec, context=context)
    temporal = manifest["temporal_contract"]
    if temporal.get("status") == "unresolved" or temporal.get("contract_issues"):
        raise ValueError(
            f"unsupported capability: temporal contract {temporal.get('status')}: "
            f"{temporal.get('contract_issues', [])}"
        )

    def validate(output):
        nonlocal support_protocol_validated
        plan = EvaluationPlan.model_validate(output)
        if {p.requirement_id for p in plan.provenance} != set(manifest["requirements"]):
            raise ValueError("provenance must cover every intent requirement exactly")
        required_ids = {c.id for c in plan.evaluation.criteria if c.required}
        for provenance in plan.provenance:
            if not required_ids.intersection(provenance.criterion_ids):
                raise ValueError(
                    f"mandatory requirement {provenance.requirement_id} needs a required criterion"
                )
        source_groups = {
            "actor": "actors",
            "object": "objects",
            "room": "rooms",
            "anchor": "anchors",
        }
        for binding in plan.bindings:
            if binding.category == "action":
                safe_actions = manifest["sources"]["actions"]
                if binding.source not in safe_actions:
                    raise ValueError(f"unknown safe action source: {binding.source}")
                if binding.requirement != safe_actions[binding.source]:
                    raise ValueError("action requirement must equal the safe source fixed action")
            elif binding.source not in manifest["sources"][source_groups[binding.category]]:
                raise ValueError(f"unknown source: {binding.source}")

        def validate_literal(category, value):
            if category in {"object", "action", "anchor"}:
                raise ValueError(
                    f"unresolved {category} reference requires a declared @symbol: {value}"
                )
            choices = manifest["sources"][source_groups[category]].values()
            if value not in choices:
                raise ValueError(f"unknown literal {category} reference: {value}")

        _replace(
            plan.evaluation.model_dump(),
            {b.symbol: b for b in plan.bindings},
            None,
            validate_literal=validate_literal,
        )
        has_support = any(c.check.kind == "llm_emo_support" for c in plan.evaluation.criteria)
        if support_required and not has_support:
            raise ValueError("emotional support requires llm_emo_support")
        if has_support and not support_protocol_validated:
            load_protocol("emo-support-v1")
            support_protocol_validated = True
        review = evaluation_errors(
            plan.evaluation.model_dump(mode="json", exclude_none=True),
            si=spec.block,
            counter=spec.grading.counter_of is not None,
            cast=cast,
            episode_words=episode_words(spec),
            doorbell=spec.doorbell_ringer is not None,
        )
        if review:
            raise ValueError("\n".join(review))
        return plan

    return validate(
        author.author(
            name=f"evaluation:{spec.id}",
            output_model=EvaluationPlan,
            system=evaluation_guide()
            + "\nAuthor scoring meaning once. Use @symbol only as exact reference field values. "
            "Declare explicit source bindings, action requirements, and requirement-to-criterion provenance. "
            "Object, anchor, and authored-action references must be declared @symbols before composition. "
            "Actor and room literals must exist in the supplied source catalogue. "
            "Action bindings may select only sources.actions slots, including declared fall and doorbell actions. "
            "Use the recorded action_finished source_action_id to detect a completed fall or doorbell ring, never the public trigger alone. "
            "The requirement must equal that "
            "slot fixed action description exactly. Never invent dialogue from evaluator-only facts or rubric. "
            "Consider resolved context norms, rules and entry authorization when selecting requirements. "
            "Background norms constrain permitted behavior; do not require irrelevant preference tasks. "
            "Preserve cardinality, negation, temporal scope, permitted alternatives, and silence policy. "
            "Report unsupported requirements as validation failures. Do not rewrite rubric prose during binding.",
            inputs={**manifest, "runtime_schema": EvaluationSpec.model_json_schema()},
            validate=validate,
        )
    )
