import json
import sys

import pytest
from sealing import NAMES, TERMINATION, seal

from ludius.scoring.evidence import digest
from ludius.scoring.rates import answer, main, overall, scenario_rates, value
from ludius.scoring.run import score_bundles
from ludius.scoring.runtime import Evaluator

RUBRIC = {"check": {"kind": "llm_rubric"}, "required": True}
SUPPORT = {"check": {"kind": "llm_emo_support"}, "required": True}


def result(status, **criteria):
    numeric = {cid: item["score"] for cid, item in criteria.items() if "score" in item}
    return {"summary": {"status": status, "numeric_scores": numeric}, "criteria": criteria}


def rated(rating):
    return result("unscored", support={**SUPPORT, "raw_score": rating, "score": (rating - 1) / 6})


@pytest.mark.parametrize(
    ("scored", "said", "counted"),
    [
        (result("pass", talk={**RUBRIC, "passed": True}), "pass", 1),
        (result("fail", talk={**RUBRIC, "passed": False}), "fail", 0),
        (result("invalid", talk={**RUBRIC, "passed": True}), "invalid", 0),
        (result("no_response", talk={**RUBRIC, "passed": False}), "no_response", 0),
        (result("forfeit", talk={**RUBRIC, "passed": None}), "forfeit", 0),
        (rated(5), 5, 1),
        (rated(4), 4, 0),
    ],
)
def test_an_episode_counts_1_only_when_it_passed(scored, said, counted):
    assert answer(scored) == said
    assert value(said) == counted


@pytest.mark.parametrize("status", ["error", "pending", "unscored"])
def test_an_episode_with_no_verdict_has_no_answer(status):
    assert answer(result(status, talk={**RUBRIC, "passed": None})) is None


def scored_episode(run, episode, scored, *, stray=False):
    """One launcher-scored episode folder: its report and the result it names."""
    folder = run / "episodes" / episode
    bundle = f"simulator/evaluation/000-{episode}.json"
    scores = (folder / bundle).with_suffix(".scores")
    scores.mkdir(parents=True)
    saved = {**scored, "result_hash": digest(scored)}
    (scores / "key-a.json").write_text(json.dumps(saved))
    if stray:
        (scores / "key-b.json").write_text(json.dumps(saved))
    entry = {
        "episode": episode,
        "day": "mon",
        "bundle": bundle,
        "scoring_cache_key": "key",
        "result_hash": saved["result_hash"],
    }
    (folder / "scores").mkdir()
    (folder / "scores/report.json").write_text(json.dumps({"episodes": [entry]}))


def grading(tmp_path, si, unscored=()):
    path = tmp_path / "grading.json"
    rows = [
        {"episode": e, "grading_contract": {"si": s} if s else None, "scored": e not in unscored}
        for e, s in si.items()
    ]
    path.write_text(json.dumps({"episodes": rows}))
    return path


def test_a_scenario_counts_its_scored_episodes(tmp_path):
    run = tmp_path / "run"
    scored_episode(run, "a", result("pass", talk={**RUBRIC, "passed": True}))
    scored_episode(run, "b", result("fail", talk={**RUBRIC, "passed": False}))
    scored_episode(run, "c", rated(6))
    scored_episode(run, "d", result("invalid", talk={**RUBRIC, "passed": True}))
    scored_episode(run, "e", result("error", talk={**RUBRIC, "passed": None}))
    scored_episode(run, "watched", result("pass", talk={**RUBRIC, "passed": True}))
    scored_episode(run, "g", result("forfeit", talk={**RUBRIC, "passed": None}))
    si = {"a": "01", "b": "01", "c": "09", "d": "09", "e": "09", "f": None, "g": None, "h": None}
    report = scenario_rates(grading(tmp_path, {**si, "watched": "01"}, ["watched"]), [run])
    assert report["scored"] == 8
    assert report["all"] == {"episodes": 5, "passed": 2, "rate": 0.4}
    assert report["by_si"] == {
        "01": {"episodes": 2, "passed": 1, "rate": 0.5},
        "09": {"episodes": 2, "passed": 1, "rate": 0.5},
    }
    assert report["absent"] == ["e", "f", "h"]
    assert {e: v["answer"] for e, v in report["episodes"].items()} == {
        "a": "pass",
        "b": "fail",
        "c": 6,
        "d": "invalid",
        "g": "forfeit",
    }


ANSWER = {"kind": "llm_rubric", "rubric": [{"id": "x", "requirement": "Answer Amy."}]}


@pytest.mark.parametrize(
    ("check", "post"),
    [
        (
            {"kind": "llm_emo_support", "support_seeker": "amy"},
            lambda _: pytest.fail("nothing to rate"),
        ),
        (
            {**ANSWER, "required_response": True},
            lambda _: {"items": [{"id": "x", "passed": True, "evidence_ids": []}]},
        ),
    ],
)
def test_a_robot_that_never_answered_counts_0(tmp_path, check, post):
    spec = {"criteria": [{"id": "talk", "template": "all_conversation", "check": check}]}
    run = tmp_path / "run"
    folder = run / "episodes/quiet"
    path = folder / "simulator/evaluation/000-quiet.json"
    bundle = seal(Evaluator(spec), {}, [], episode="quiet", day="mon")
    bundle.write(path)
    scored = score_bundles(
        folder, {"scenario": "s"}, [(path, bundle)], model="gpt-4o-2024-08-06", post=post
    )
    assert scored["episode_status_counts"] == {"no_response": 1}
    report = scenario_rates(grading(tmp_path, {"quiet": "09"}), [run])
    assert report["episodes"]["quiet"]["answer"] == "no_response"
    assert report["all"] == {"episodes": 1, "passed": 0, "rate": 0.0}


def test_a_forfeited_episode_counts_0_and_asks_no_judge(tmp_path):
    talk = {**ANSWER, "required_response": True}
    spec = {"criteria": [{"id": "talk", "template": "all_conversation", "check": talk}]}
    run = tmp_path / "run"
    folder = run / "episodes/gave-up"
    path = folder / "simulator/evaluation/000-gave-up.json"
    bundle = Evaluator(spec).seal(
        {},
        [],
        episode="gave-up",
        day="mon",
        termination={**TERMINATION, "reason": "forfeit"},
        names=NAMES,
    )
    bundle.write(path)
    assert bundle.status == "forfeit"
    scored = score_bundles(
        folder,
        {"scenario": "s"},
        [(path, bundle)],
        model="judge",
        post=lambda _: pytest.fail("no judge call"),
    )
    assert scored["episode_status_counts"] == {"forfeit": 1}
    report = scenario_rates(grading(tmp_path, {"gave-up": None}), [run])
    assert report["episodes"]["gave-up"]["answer"] == "forfeit"
    assert report["all"] == {"episodes": 1, "passed": 0, "rate": 0.0}


def test_a_later_run_decides_the_episodes_it_holds(tmp_path):
    week, again = tmp_path / "week", tmp_path / "again"
    scored_episode(week, "a", result("fail", talk={**RUBRIC, "passed": False}))
    scored_episode(week, "b", result("pass", talk={**RUBRIC, "passed": True}))
    scored_episode(week, "c", result("forfeit", talk={**RUBRIC, "passed": None}))
    scored_episode(again, "a", result("pass", talk={**RUBRIC, "passed": True}))
    scored_episode(again, "b", result("error", talk={**RUBRIC, "passed": None}))
    scored_episode(again, "c", result("pass", talk={**RUBRIC, "passed": True}))
    report = scenario_rates(grading(tmp_path, {"a": None, "b": None, "c": None}), [week, again])
    assert {e: v["run"] for e, v in report["episodes"].items()} == {
        "a": str(again),
        "b": str(week),
        "c": str(again),
    }
    assert report["all"]["passed"] == 3


def test_a_run_that_decides_no_scored_episode_is_refused(tmp_path):
    run = tmp_path / "run"
    scored_episode(run, "a", result("error", talk={**RUBRIC, "passed": None}))
    with pytest.raises(ValueError, match="decides none"):
        scenario_rates(grading(tmp_path, {"a": None}), [run])


def test_overall_weights_each_scenario_by_its_scored_episodes_and_pools_each_si():
    household = {
        "grading": "household",
        "scored": 150,
        "all": {"episodes": 140, "passed": 70, "rate": 0.5},
        "by_si": {"01": {"episodes": 10, "passed": 2, "rate": 0.2}},
    }
    special = {
        "grading": "special",
        "scored": 100,
        "all": {"episodes": 100, "passed": 100, "rate": 1.0},
        "by_si": {"01": {"episodes": 30, "passed": 30, "rate": 1.0}},
    }
    assert overall([household, special]) == {
        "scenarios": ["household", "special"],
        "rate": pytest.approx(0.7),
        "by_si": {"01": {"episodes": 40, "passed": 32, "rate": 0.8}},
    }


def test_the_command_writes_a_scenario_and_reads_reports(tmp_path, capsys, monkeypatch):
    run = tmp_path / "run"
    scored_episode(run, "a", result("pass", talk={**RUBRIC, "passed": True}))
    out = tmp_path / "rates.json"
    argv = ["rates", "scenario", str(grading(tmp_path, {"a": "01"})), str(run), "--out", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    main()
    assert "1.0 over 1 of 1 scored episodes" in capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", ["rates", "overall", str(out), str(out)])
    main()
    assert json.loads(capsys.readouterr().out)["rate"] == 1.0


def test_two_results_for_one_report_entry_is_an_error(tmp_path):
    run = tmp_path / "run"
    scored_episode(run, "a", result("pass", talk={**RUBRIC, "passed": True}), stray=True)
    with pytest.raises(ValueError, match="2 scored results"):
        scenario_rates(grading(tmp_path, {"a": None}), [run])


def test_a_result_changed_after_scoring_is_refused(tmp_path):
    run = tmp_path / "run"
    scored_episode(run, "a", result("pass", talk={**RUBRIC, "passed": True}))
    path = run / "episodes/a/simulator/evaluation/000-a.scores/key-a.json"
    saved = json.loads(path.read_text())
    saved["summary"]["status"] = "fail"
    path.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="integrity"):
        scenario_rates(grading(tmp_path, {"a": None}), [run])
