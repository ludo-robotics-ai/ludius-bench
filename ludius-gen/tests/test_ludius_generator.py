"""The recorded seed-0 week: every block present, validated, loadable, and the
same on every replay."""

from __future__ import annotations

import os
from copy import deepcopy
from pathlib import Path

import pytest
from ludius.component import CATALOGUES
from ludius.hours import WEEKDAYS
from ludius.house import HouseStore
from ludius.scenarios import Scenario
from seed0 import FIXTURE, preparation, specs, surfaces, synthetic_doors, week, world

from ludius_gen._pipeline import generate
from ludius_gen.check.validate import canonical_case, validate_specs
from ludius_gen.emit.write import write_scenario
from ludius_gen.initial_reactions import initial_owner
from ludius_gen.knowledge.schema import catalogue
from ludius_gen.schema import Item
from ludius_gen.week.schedule import schedule


def test_every_in_scope_block_has_an_episode_and_validates() -> None:
    s = specs()
    report = validate_specs(s)
    assert report.ok, report.errors
    assert {x.block for x in s} == set(catalogue().codes)


def test_the_replay_is_deterministic() -> None:
    a = [(s.id, s.day, s.window) for s in specs()]
    b = [(s.id, s.day, s.window) for s in specs()]
    assert a == b


def test_paired_blocks_carry_their_counters() -> None:
    s = specs()
    by_id = {x.id: x for x in s}
    for block in catalogue().blocks:
        block_specs = [x for x in s if x.block == block.code]
        counters = [x for x in block_specs if x.grading.counter_of]
        if block.counter == "paired":
            assert counters, f"block {block.code} needs a counter and has none"
        for c in counters:
            assert c.grading.counter_of in by_id


def test_perception_cases_have_at_least_two_cues() -> None:
    for s in specs():
        case = next(
            (c for c in catalogue().block(s.block).cases if c.id == canonical_case(s.case)), None
        )
        if case is not None and case.cues and not s.plants and not s.grading.counter_of:
            # A probe of a perception case is making an Answer-Identifiability
            # claim; the validator requires two cues there, so a thin set would
            # be a bug the validator already caught. A plant or a counter
            # exposes rather than perceives.
            assert len(s.grading.cues) >= 2, s.id


def test_plants_land_before_payoffs_in_the_run_order() -> None:
    s = specs()
    order = {x.id: (WEEKDAYS.index(x.day), x.window[0]) for x in s}
    planted: dict[tuple, tuple] = {}
    for x in s:
        for item in x.plants:
            key = (item.kind, item.person, item.id)
            planted[key] = min(planted.get(key, order[x.id]), order[x.id])
    for x in s:
        for item in x.needs:
            key = (item.kind, item.person, item.id)
            assert key in planted, f"{x.id} needs {key} with no planter"
            assert planted[key] < order[x.id], f"{x.id} needs {key} planted no earlier"


def test_the_week_loads_as_a_scenario(tmp_path: Path) -> None:
    w, s = week()
    out = write_scenario(tmp_path / "gen", "gen", w, s, surfaces(), synthetic_doors())
    # No house needed: load validates the calendar, catalogue names, preference
    # definitions and placement order. Place existence is `validate_places`'s job.
    scenario = Scenario.load(out, CATALOGUES)
    assert len(scenario.episodes) == len(s)
    for spec in s:
        assert scenario.episodes[spec.id].setup.doors_closed == tuple(
            sorted(f"door-{room}" for room in spec.doors_closed)
        )
    assert all(episode.user_models for episode in scenario.episodes.values())
    assert (out / "grading.json").is_file()


def test_end_to_end_places_on_the_baked_house(tmp_path: Path) -> None:
    house = world().house
    if not HouseStore().is_baked(house):
        pytest.skip(f"house {house.key} is not baked on this machine")
    if not os.environ.get("OPENAI_API_KEY"):
        pytest.skip("the runtime authoring calls the provider; no OPENAI_API_KEY")
    # The week replays offline with the recording's budgets; only the runtime
    # authoring reaches the provider.
    p = preparation()
    out_dir, report = generate(
        seed=0,
        name="scope-week-test",
        out_root=tmp_path,
        per_block=p["per_block"],
        retries=p["retries"],
        records=FIXTURE / "llm",
        offline=True,
    )
    assert report.ok, report.errors
    assert (out_dir / "scenario.yaml").is_file()


@pytest.mark.parametrize("cards", ["plants", "needs"])
@pytest.mark.parametrize("offset", ["+0d", "+2d"])
def test_situation_cards_fail_before_the_scheduler_changes_the_week(
    cards: str, offset: str
) -> None:
    s = specs()
    before = [(spec.day, spec.window) for spec in s]
    spec = s[0]
    getattr(spec, cards).append(Item("situation", initial_owner(spec.user_models), "exam", offset))
    with pytest.raises(ValueError, match="supports only identity/preference cards"):
        schedule(s)
    assert [(spec.day, spec.window) for spec in s] == before


@pytest.mark.parametrize("wrong_house", [False, True])
def test_compilation_rejects_unbound_doors_before_writing(tmp_path, wrong_house):
    w, s = week()
    if not any(spec.doors_closed for spec in s):
        closed = deepcopy(s[0])
        closed.doors_closed = (next(r for r in surfaces() if r != closed.room),)
        s[0] = closed
    doors = synthetic_doors().model_copy(
        update={"house_key": "other"} if wrong_house else {"leaves": ()}
    )
    target = tmp_path / "invalid"
    with pytest.raises(ValueError, match=r"another house|no physical door"):
        write_scenario(target, "invalid", w, s, surfaces(), doors)
    assert not target.exists()
