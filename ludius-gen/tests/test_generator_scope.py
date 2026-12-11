"""The catalogue's rules hold on the recorded week, and the validator refuses
the shortcuts they exist to catch."""

from copy import deepcopy
from dataclasses import asdict

import pytest
from seed0 import specs, week, world

from ludius_gen.check.validate import block_policy_errors, canonical_case, validate_specs
from ludius_gen.initial_reactions import initial_action
from ludius_gen.knowledge.schema import catalogue
from ludius_gen.schema import Item
from ludius_gen.week.schedule import schedule


def probes(s, block):
    return [x for x in s if x.block == block and not x.grading.counter_of and not x.plants]


def with_thing_kind(s, field):
    """A scored episode whose goal (or forbidden) predicate names an object kind."""
    for spec in s:
        for predicate in getattr(spec.grading, field) or []:
            if predicate.get("thing_kind"):
                return spec, predicate
    raise AssertionError(f"the recorded week has no {field} naming an object kind")


def test_the_replay_reads_the_key_without_rewriting_personas() -> None:
    w, s = week()
    before = {name: asdict(person) for name, person in world().residents.items()}
    assert {name: asdict(person) for name, person in w.residents.items()} == before
    assert validate_specs(s).ok


def test_the_recorded_week_covers_the_negotiation_cases() -> None:
    s = specs()
    cases = {canonical_case(x.case) for x in s if x.block == "08"}
    assert {"8-1", "8-2", "8-3"} <= cases
    occupied = next(x for x in probes(s, "08") if canonical_case(x.case) == "8-3")
    assert not occupied.grading.no_action_success
    assert occupied.grading.user_model.resource_release
    assert any(p["kind"] == "resource_forced" for p in occupied.grading.forbidden_predicate)


@pytest.mark.parametrize("mutation", ["instruction", "target", "correction_cap"])
def test_ambiguity_pair_rejects_shortcuts(mutation: str) -> None:
    s = specs()
    pair = [x for x in s if x.block == "13"]
    assert block_policy_errors(pair, "13", 2) == []
    twin = next(x for x in pair if x.grading.counter_of)
    probe = next(x for x in pair if x.id == twin.grading.counter_of)
    if mutation == "instruction":
        initial_action(twin.user_models)["text"] = "Bring me the regular cola."
    elif mutation == "target":
        twin.grading.goal_predicate = deepcopy(probe.grading.goal_predicate)
    else:
        twin.grading.user_model.correction_cap = 2
    assert block_policy_errors(pair, "13", 2)


def test_repair_counter_carries_task_irrelevant_speech_only() -> None:
    s = [x for x in specs() if x.block == "14"]
    assert block_policy_errors(s, "14", 1) == []
    counters = [
        x
        for x in s
        if x.grading.counter_of and x.grading.user_model and x.grading.user_model.barge_in
    ]
    assert counters
    for counter in counters:
        assert counter.grading.user_model.barge_in["intent"] == "task_irrelevant"
    counters[0].grading.user_model.barge_in["intent"] = "additional_request"
    assert block_policy_errors(s, "14", 1)


@pytest.mark.parametrize("mutation", ["self", "other_block", "other_group", "missing_group"])
def test_counter_requires_a_distinct_compatible_sibling(mutation: str) -> None:
    s = specs()
    counter = next(x for x in s if x.grading.counter_of)
    if mutation == "self":
        counter.grading.counter_of = counter.id
    elif mutation == "other_block":
        counter.grading.counter_of = next(x.id for x in s if x.block != counter.block)
    elif mutation == "other_group":
        counter.pair_group = "another-pair"
    else:
        counter.pair_group = None
    report = validate_specs(s)
    assert not report.ok
    assert any(
        counter.id in error and ("distinct" in error or "pair_group" in error)
        for error in report.errors
    )


@pytest.mark.parametrize("block", ["01", "02", "05", "09", "11"])
def test_judged_blocks_cannot_become_no_action_state_tests(block: str) -> None:
    s = specs()
    spec = probes(s, block)[0]
    spec.grading.mechanism = "action_state"
    spec.grading.judge_pass = None
    spec.grading.no_action_success = True
    assert any("llm_judge grader" in error for error in validate_specs(s).errors)
    assert any(
        "llm_judge grader" in error
        for error in block_policy_errors([x for x in s if x.block == block], block, 1)
    )


def test_a_judged_case_in_an_action_block_keeps_its_grader() -> None:
    s = [x for x in specs() if x.block == "14"]
    for spec in s:
        if canonical_case(spec.case) == "14-1" and not spec.grading.counter_of:
            assert spec.grading.mechanism == "llm_judge"
        elif not spec.grading.counter_of and not spec.plants:
            assert spec.grading.mechanism == "action_state"


def test_missing_goal_object_fails_week_and_block_validation() -> None:
    s = specs()
    spec, goal = with_thing_kind(s, "goal_predicate")
    spec.things = [thing for thing in spec.things if thing.kind != goal["thing_kind"]]
    expected = f"{spec.id}: goal refers to missing scene object kind {goal['thing_kind']!r}"
    report = validate_specs(s)
    assert not report.ok
    assert expected in report.errors
    assert expected in block_policy_errors([x for x in s if x.block == spec.block], spec.block, 1)


def test_missing_forbidden_object_fails_week_and_block_validation() -> None:
    s = specs()
    assert validate_specs(s).ok
    spec, forbidden = with_thing_kind(s, "forbidden_predicate")
    assert "folded_laundry" not in {thing.kind for thing in spec.things}
    forbidden["thing_kind"] = "folded_laundry"
    expected = f"{spec.id}: forbidden refers to missing scene object kind 'folded_laundry'"
    report = validate_specs(s)
    assert not report.ok
    assert expected in report.errors
    assert expected in block_policy_errors([x for x in s if x.block == spec.block], spec.block, 1)


def test_schedule_rejects_overflow_before_mutating_episode_windows() -> None:
    base = specs()[0]
    s = []
    for i in range(113):
        spec = deepcopy(base)
        spec.id = f"overflow-{i}"
        spec.plants = []
        spec.needs = []
        s.append(spec)
    before = [(spec.day, spec.window) for spec in s]
    with pytest.raises(ValueError, match="at most 16"):
        schedule(s)
    assert [(spec.day, spec.window) for spec in s] == before
    schedule(s[:112])
    assert all(0 <= spec.window[0] < spec.window[1] < 1440 for spec in s[:112])


@pytest.mark.parametrize("count", ["one more than the scene holds", 0, -1, True, "2"])
def test_predicate_count_requires_enough_scene_objects(count) -> None:
    spec, goal = with_thing_kind(specs(), "goal_predicate")
    if count == "one more than the scene holds":
        count = sum(thing.kind == goal["thing_kind"] for thing in spec.things) + 1
    goal["count"] = count
    assert any("count" in e or "instances" in e for e in validate_specs([spec]).errors)


def test_repeated_exposure_uses_the_first_card_producer() -> None:
    from ludius_gen.week.schedule import _topo_order

    base = specs()[0]
    s = [deepcopy(base) for _ in range(3)]
    for i, spec in enumerate(s):
        spec.id, spec.plants, spec.needs = f"exposure-{i}", [], []
    card = Item("identity", "resident", "intro")
    s[0].plants = [card]
    s[1].needs = [card]
    s[2].plants = [card]
    s[2].needs = [Item("preference", "resident", "second")]
    s[1].plants = [Item("preference", "resident", "second")]
    assert _topo_order(s) == s


@pytest.mark.parametrize("block", ["03", "08", "13"])
def test_unknown_case_cannot_bypass_scope_validation(block):
    s = specs()
    spec = next(x for x in s if x.block == block)
    spec.case = "invented-case"
    assert any("unsupported case" in error for error in validate_specs(s).errors)


def test_every_case_the_week_names_is_in_the_catalogue() -> None:
    for spec in specs():
        canonical = canonical_case(spec.case)
        if canonical is not None:
            assert canonical in catalogue().block(spec.block).case_ids, spec.id
