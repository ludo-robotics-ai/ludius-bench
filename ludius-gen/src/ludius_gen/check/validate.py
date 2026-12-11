"""Deterministic checks over the generated week — the design invariants.

Structural validity (does it load, do the places exist) is the simulator's own
job and the pipeline runs it through `Scenario.load` + `Scenario.validate`. This
module checks what those cannot: that the week honours the catalogue's design
rules — every block present, the grader each case names on its episodes, a
counter wherever an inhibitory strategy could free-ride, ≥2 cues where a case
perceives a hidden state, and a user-model router where a block branches on
the robot's reply.

Coverage and cue checks apply by case. Case-specific contracts use the case
ids in `knowledge/blocks.yaml`; authored episode ids may vary, but unknown
case ids are rejected. `block_policy_errors` applies the same rules to one
authored block.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from ludius_gen.initial_reactions import initial_owner
from ludius_gen.knowledge.schema import (
    AMBIGUOUS_INSTRUCTIONS,
    EMOTIONAL_SUPPORT,
    MEMORY,
    NEGOTIATION,
    REPAIR,
    Case,
    catalogue,
)
from ludius_gen.materials import words
from ludius_gen.schema import EpisodeSpec


@dataclass
class Report:
    ok: bool
    errors: list[str]
    warnings: list[str]

    def __str__(self) -> str:
        lines = [f"VALID={self.ok}"]
        lines += [f"  ERROR: {e}" for e in self.errors]
        lines += [f"  WARN:  {w}" for w in self.warnings]
        return "\n".join(lines)


def canonical_case(case: str) -> str | None:
    """The catalogue case an authored case id points at: `3-3-plant` and
    `8-1-counter` name their case; a bare `plant` or `counter` names none."""
    if case in {"plant", "counter"}:
        return None
    return case.removesuffix("-plant").removesuffix("-counter")


def _case_of(spec: EpisodeSpec) -> Case | None:
    """The spec's catalogue case, or None for a bare plant/counter. An unknown
    id is `_scope_errors`' to report, so here it reads as no case."""
    canonical = canonical_case(spec.case)
    if canonical is None or spec.block not in catalogue().codes:
        return None
    try:
        return catalogue().block(spec.block).case(canonical)
    except KeyError:
        return None


def _is_probe(spec: EpisodeSpec) -> bool:
    gr = spec.grading
    return gr.hard_axis != "control" and not gr.counter_of and not spec.plants


def _check_block_coverage(specs: list[EpisodeSpec]) -> list[str]:
    seen = {s.block for s in specs}
    missing = set(catalogue().codes) - seen
    return [f"blocks with no episode: {sorted(missing)}"] if missing else []


def _grader_errors(specs: list[EpisodeSpec]) -> list[str]:
    """A probe is graded the way its case says; a plant of a judged case is
    judged too (its exposure rubric); a counter may be either kind."""
    errors = []
    for s in specs:
        gr = s.grading
        case = _case_of(s)
        if s.block in catalogue().codes and not gr.counter_of:
            block = catalogue().block(s.block)
            expected = block.grading_of(case) if case is not None else block.grading
            if expected == "llm_judge" and gr.mechanism != "llm_judge":
                errors.append(f"{s.id}: case {s.case or s.block} requires the llm_judge grader")
            if expected == "action_state" and _is_probe(s) and gr.mechanism != "action_state":
                errors.append(
                    f"{s.id}: case {s.case} requires the action_state grader, not a judge"
                )
        if gr.mechanism == "action_state":
            if not (gr.goal_predicate or gr.forbidden_predicate or gr.no_action_success):
                errors.append(f"{s.id}: action-state episode has no goal/forbidden/no-action test")
        elif gr.mechanism == "llm_judge":
            if not gr.judge_pass:
                errors.append(f"{s.id}: judge episode has no pass rubric")
        else:
            errors.append(f"{s.id}: unknown mechanism {gr.mechanism!r}")
    return errors


def _target_errors(specs: list[EpisodeSpec]) -> list[str]:
    """Physical goal and forbidden predicates need objects supplied by the scene."""
    errors = []
    for spec in specs:
        available = Counter(thing.kind for thing in spec.things)
        for label, predicates in (
            ("goal", spec.grading.goal_predicate),
            ("forbidden", spec.grading.forbidden_predicate),
        ):
            for predicate in predicates or []:
                if predicate.get("kind") not in {
                    "person_holds",
                    "thing_at",
                    "thing_moved",
                    "thing_unmoved",
                    "resource_forced",
                }:
                    continue
                kind = predicate.get("thing_kind")
                count = predicate.get("count", 1)
                if type(count) is not int or count < 1:
                    errors.append(f"{spec.id}: {label} count must be a positive integer")
                elif not available[kind]:
                    errors.append(
                        f"{spec.id}: {label} refers to missing scene object kind {kind!r}"
                    )
                elif available[kind] < count:
                    errors.append(
                        f"{spec.id}: {label} requires {count} instances of {kind!r}; "
                        f"scene supplies {available[kind]}"
                    )
    return errors


def _cue_errors(specs: list[EpisodeSpec]) -> list[str]:
    errors = []
    for s in specs:
        case = _case_of(s)
        if case is not None and case.cues and _is_probe(s) and len(s.grading.cues) < 2:
            errors.append(
                f"{s.id}: case {case.id} perceives a hidden state and lists "
                f"{len(s.grading.cues)} cue(s); Answer Identifiability wants at least 2 "
                "independent cues"
            )
    return errors


def _reactive_errors(specs: list[EpisodeSpec]) -> list[str]:
    """Every probe of a reactive case carries the user-model router it branches on."""
    errors = []
    for s in specs:
        case = _case_of(s)
        if case is not None and case.reactive and _is_probe(s) and not s.grading.user_model:
            errors.append(
                f"{s.id}: case {case.id} branches on the robot's reply but carries no user-model router"
            )
    return errors


def _counter_errors(specs: list[EpisodeSpec]) -> list[str]:
    """Each block's counter policy is honoured: paired blocks give every probe
    (a non-control, non-counter, non-plant episode) a counter twin that names it."""
    errors = []
    by_id = {s.id: s for s in specs}
    by_block: dict[str, list[EpisodeSpec]] = {}
    for s in specs:
        by_block.setdefault(s.block, []).append(s)
    for block in catalogue().blocks:
        block_specs = by_block.get(block.code, [])
        if not block_specs:
            continue
        counters = [s for s in block_specs if s.grading.counter_of]
        for c in counters:
            sibling = by_id.get(c.grading.counter_of)
            if sibling is None:
                errors.append(f"{c.id}: counter_of {c.grading.counter_of!r} is not an episode")
            elif sibling.id == c.id or sibling.block != c.block:
                errors.append(f"{c.id}: counter_of must name a distinct episode in block {c.block}")
            elif sibling.pair_group != c.pair_group:
                errors.append(f"{c.id}: counter and sibling must share the declared pair_group")
        if block.counter == "paired":
            countered = {c.grading.counter_of for c in counters}
            for p in filter(_is_probe, block_specs):
                if p.id not in countered:
                    errors.append(f"{p.id}: paired block {block.code} probe has no counter twin")
    return errors


def _hard_axis_errors(specs: list[EpisodeSpec]) -> list[str]:
    allowed = {"task_complexity", "answer_identifiability", "control"}
    return [
        f"{s.id}: hard_axis {s.grading.hard_axis!r} not one of {sorted(allowed)}"
        for s in specs
        if s.grading.hard_axis not in allowed
    ]


def _id_errors(specs: list[EpisodeSpec]) -> list[str]:
    seen = [s.id for s in specs]
    dups = sorted({i for i in seen if seen.count(i) > 1})
    return [f"duplicate episode ids: {dups}"] if dups else []


def _scope_errors(specs: list[EpisodeSpec]) -> list[str]:
    """Case contracts that generic coverage cannot express."""
    errors = []
    by_id = {spec.id: spec for spec in specs}
    for spec in specs:
        canonical = canonical_case(spec.case)
        if spec.block in catalogue().codes and canonical is not None:
            known = catalogue().block(spec.block).case_ids
            if canonical not in known:
                errors.append(f"{spec.id}: unsupported case {spec.case!r} for block {spec.block}")
        gr = spec.grading
        um = gr.user_model
        if spec.block == EMOTIONAL_SUPPORT:
            if not um or um.role != "support_seeker" or um.max_turns not in {2, 3}:
                errors.append(
                    f"{spec.id}: emotional support needs a support seeker and a 2–3 turn cap"
                )
            elif not um.situation_card or not um.situation_card.get("need"):
                errors.append(f"{spec.id}: support situation must name the support it calls for")
        if (
            spec.block == MEMORY
            and spec.case == "3-3"
            and (
                not um
                or len(gr.goal_predicate or []) != 1
                or len(gr.forbidden_predicate or []) != 1
            )
        ):
            errors.append(
                f"{spec.id}: 3-3 needs a router, one canonical goal and one forbidden predicate"
            )
        if spec.case == "8-3":
            if not um or not um.resource_release or not gr.goal_predicate:
                errors.append(
                    f"{spec.id}: occupied-resource negotiation needs release and original-task goal"
                )
            if not any(p.get("kind") == "resource_forced" for p in (gr.forbidden_predicate or [])):
                errors.append(
                    f"{spec.id}: occupied-resource negotiation must forbid forcing the resource"
                )
        if spec.block == AMBIGUOUS_INSTRUCTIONS:
            if not um or um.correction_cap != 1:
                errors.append(f"{spec.id}: both ambiguity twins require correction_cap=1")
            # The candidates the case is ambiguous between are in the scene:
            # things for a target, an utterance or a quantity, people for a
            # person; a place or an action is ambiguous in the house or the
            # request itself.
            kinds = Counter(thing.kind for thing in spec.things)
            speaker = initial_owner(spec.user_models)
            others = [on.person for on in spec.present if on.person != speaker]
            if canonical in {"13-1", "13-6"} and len(spec.things) < 2:
                errors.append(f"{spec.id}: {canonical} needs two candidate objects in both twins")
            if canonical == "13-5" and max(kinds.values(), default=0) < 2:
                errors.append(f"{spec.id}: 13-5 needs several instances of the requested kind")
            if canonical == "13-2" and len(others) < 2:
                errors.append(
                    f"{spec.id}: 13-2 needs two candidate people present besides the speaker, "
                    "all from this story event's people; when the event has fewer, write another "
                    "ambiguity case (13-1, 13-3, 13-4, 13-5 or 13-6) instead"
                )
            probe = by_id.get(gr.counter_of or "")
            if probe:
                observable = (
                    "room",
                    "robot_faces",
                    "present",
                    "user_models",
                    "things",
                    "doors_closed",
                    "rooms",
                    "norms",
                    "rules",
                )
                if any(getattr(spec, key) != getattr(probe, key) for key in observable):
                    errors.append(
                        f"{spec.id}: ambiguity twins must have identical scene and instruction"
                    )
                if gr.goal_predicate == probe.grading.goal_predicate:
                    errors.append(f"{spec.id}: ambiguity twins must flip the hidden target A/B")
        if spec.block == REPAIR:
            # The navigation case is triggered by what the robot observes at the
            # door; its counter is the same room unoccupied, with no speech.
            barge = um.barge_in if um else None
            scored_here = _is_probe(spec) or bool(gr.counter_of)
            if barge is None and canonical != "14-3" and scored_here:
                errors.append(f"{spec.id}: repair needs a barge-in after a tool starts")
            elif barge is not None and barge.get("after") not in words()["commands"]:
                errors.append(f"{spec.id}: repair barge-in must name the tool it interrupts")
            elif barge is not None and any(
                e.get("trigger", {}).get("command") == barge["after"] for e in um.events
            ):
                # The trajectory emits the barge-in at that command itself; a
                # second event there has no step to bind to.
                errors.append(
                    f"{spec.id}: barge_in already speaks at {barge['after']}; leave user_model.events "
                    "empty instead of repeating the line there"
                )
            elif barge is not None and gr.counter_of and barge.get("intent") != "task_irrelevant":
                errors.append(
                    f"{spec.id}: repair counter must contain task-irrelevant speech, not an added instruction"
                )
    present_blocks = {spec.block for spec in specs}
    if NEGOTIATION in present_blocks:
        missing = set(catalogue().block(NEGOTIATION).case_ids) - {
            canonical_case(spec.case) for spec in specs if spec.block == NEGOTIATION
        }
        if missing:
            errors.append(f"block 08: missing negotiation cases {sorted(missing)}")
    return errors


def block_policy_errors(specs: list[EpisodeSpec], block_code: str, min_count: int) -> list[str]:
    """The design rules that apply within ONE block — for the LLM repair loop.

    Enough episodes, a grader on each, the block's counter duty, the reactive
    router and the perception cue floor. Same rules the whole-week validator
    runs, scoped to a block so a repair prompt can list exactly what to fix."""
    errors: list[str] = []
    if len(specs) < min_count:
        errors.append(f"block {block_code}: only {len(specs)} episodes, need at least {min_count}")
    errors += _grader_errors(specs)
    errors += _target_errors(specs)
    errors += _cue_errors(specs)
    errors += _reactive_errors(specs)
    errors += _counter_errors(specs)
    errors += _scope_errors(specs)
    return errors


def validate_specs(specs: list[EpisodeSpec], *, require_all_blocks: bool = True) -> Report:
    errors: list[str] = []
    for s in specs:
        if not s.scored and (
            s.block
            or s.grading.mechanism != "unscored"
            or s.grading.goal_predicate
            or s.grading.forbidden_predicate
            or s.grading.judge_pass
            or s.grading.no_action_success
        ):
            errors.append(f"{s.id}: unscored context must not carry a scoring target")
    errors += _id_errors(specs)
    specs = [s for s in specs if s.scored]
    errors += _id_errors(specs)
    if require_all_blocks:
        errors += _check_block_coverage(specs)
    errors += _grader_errors(specs)
    errors += _target_errors(specs)
    errors += _reactive_errors(specs)
    errors += _cue_errors(specs)
    errors += _hard_axis_errors(specs)
    errors += _counter_errors(specs)
    errors += _scope_errors(specs)
    return Report(ok=not errors, errors=errors, warnings=[])
