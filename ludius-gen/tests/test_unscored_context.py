import json

import pytest
from ludius.component import CATALOGUES
from ludius.scenarios import Scenario
from seed0 import surfaces, synthetic_doors, week, world

from ludius_gen._pipeline import stage_answers
from ludius_gen.check.validate import validate_specs
from ludius_gen.emit.write import write_scenario
from ludius_gen.initial_reactions import initial_action, initial_owner
from ludius_gen.week.context_episodes import introduction


def test_unboxing_is_first_at_home_and_has_no_scoring_contract(tmp_path):
    w, scored = week()
    intro = introduction(w)
    specs = [intro, *scored]
    stage_answers(specs)
    assert validate_specs(specs).ok
    assert intro.day == "mon" and 360 <= intro.window[0] < 720
    assert all(s.day != "mon" or s.window[0] >= intro.window[1] for s in specs[1:])
    person = w.residents[initial_owner(intro.user_models)]
    for fact in (person.name.title(), str(person.age), person.occupation):
        assert fact in initial_action(intro.user_models)["text"]
    out = write_scenario(
        tmp_path / "week",
        "week",
        w,
        specs,
        surfaces(),
        synthetic_doors(),
    )
    scenario = Scenario.load(out, CATALOGUES)
    assert scenario.file.week[0].episode == intro.id
    rows = json.loads((out / "grading.json").read_text())["episodes"]
    row = next(r for r in rows if r["episode"] == intro.id)
    assert row["scored"] is False and row["block"] is None
    assert (
        not {"gt_trajectory", "judge_rubric", "goal_predicate", "forbidden_predicate"} & row.keys()
    )
    assert row["reason"].strip()


def test_unscored_cannot_hide_a_scoring_target():
    w, scored = week()
    intro = introduction(w)
    intro.grading.judge_pass = "must greet politely"
    assert any("unscored" in e for e in validate_specs([intro, *scored]).errors)


def test_no_monday_morning_host_fails_instead_of_overriding_sleep():
    w = world()
    for p in w.residents.values():
        if not p.is_outsider:
            for entry in p.routine:
                if "mon" in entry["days"]:
                    entry["occupation"] = "asleep"
    with pytest.raises(ValueError, match="Monday morning"):
        introduction(w)
