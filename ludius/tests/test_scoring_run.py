import json
import os
import shutil
from pathlib import Path

import pytest
from sealing import seal
from test_evaluation_evidence import speech_rows

from ludius import chat
from ludius.scoring.run import _publish_report, load_run, main, score_bundles
from ludius.scoring.runtime import Evaluator
from ludius.simulator.log import RunLog

#: The smallest episode folder scoring accepts. ludius-agent checks its own
#: layout against this folder too, by path.
GOLDEN = Path(__file__).parent / "golden/episode"

IDENTITY = {
    "scenario": "fixture",
    "episodes": [{"episode": "context", "day": "mon"}, {"episode": "task", "day": "tue"}],
}


def make_run(root, exercised=None):
    RunLog(root / "simulator/run.jsonl", IDENTITY).close()
    spec = {
        "criteria": [
            {
                "id": "in-room",
                "template": "at_end",
                "check": {"kind": "robot_in_room", "room_id": "living-room"},
            }
        ],
        "exercised": exercised,
    }
    for i, (episode, day, criteria) in enumerate([("context", "mon", None), ("task", "tue", spec)]):
        bundle = seal(
            Evaluator(criteria), {"robot": {"place": "living-room"}}, episode=episode, day=day
        )
        bundle.write(root / f"simulator/evaluation/{i:03d}-{episode}.json")


def score(run_dir, *, post):
    identity, bundles, _needs_judge = load_run(run_dir)
    return score_bundles(run_dir, identity, bundles, model="test", post=post)


def reseal_task(root, spec, final_state, records=()):
    path = root / "simulator/evaluation/001-task.json"
    path.unlink()
    seal(Evaluator(spec), final_state, records).write(path)
    return path


def test_state_only_run_and_repeated_scoring_need_no_api(tmp_path):
    make_run(tmp_path)

    def no_api(_):
        pytest.fail("State checks must not call a judge")

    first = score(tmp_path, post=no_api)
    assert first["episode_status_counts"] == {"unscored": 1, "pass": 1}
    assert first == score(tmp_path, post=no_api)
    assert len(list((tmp_path / "scores").glob("*.json"))) == 1


def test_an_invalid_episode_is_counted_apart(tmp_path):
    make_run(tmp_path, exercised={"kind": "robot_in_room", "room_id": "kitchen"})
    report = score(tmp_path, post=lambda _: pytest.fail("no judge"))
    assert report["episode_status_counts"] == {"unscored": 1, "invalid": 1}


def test_a_bundle_sealed_without_its_exercised_condition_is_refused(tmp_path):
    make_run(tmp_path, exercised={"kind": "robot_in_room", "room_id": "kitchen"})
    path = tmp_path / "simulator/evaluation/001-task.json"
    bundle = json.loads(path.read_text())
    for sealed in (None, {**bundle["exercised"], "note": "extra"}):
        path.write_text(json.dumps({**bundle, "exercised": sealed}))
        with pytest.raises(ValueError, match="exercised"):
            load_run(tmp_path)


@pytest.mark.parametrize("field", ["exercised", "names", "termination"])
def test_a_bundle_lacking_a_field_is_refused(tmp_path, field):
    make_run(tmp_path)
    path = tmp_path / "simulator/evaluation/001-task.json"
    bundle = json.loads(path.read_text())
    del bundle[field]
    path.write_text(json.dumps(bundle))
    with pytest.raises(ValueError, match=f"{field}\n  Field required"):
        load_run(tmp_path)


def test_a_bundle_whose_verdict_is_not_a_bool_is_refused(tmp_path):
    """A sealed verdict is true, false or null: a 1 is not read as true."""
    make_run(tmp_path)
    path = tmp_path / "simulator/evaluation/001-task.json"
    bundle = json.loads(path.read_text())
    bundle["passed"] = 1
    path.write_text(json.dumps(bundle))
    with pytest.raises(ValueError, match="passed"):
        load_run(tmp_path)


def test_compose_report_is_private_and_owned_before_publication(tmp_path, monkeypatch):
    path = tmp_path / "report.json"
    owners = []

    def record_owner(fd, uid, gid):
        assert not path.exists()
        assert os.fstat(fd).st_mode & 0o777 == 0o600
        owners.append((uid, gid))

    monkeypatch.setattr(os, "fchown", record_owner)
    monkeypatch.setenv("LUDIUS_REPORT_UID", "1234")
    _publish_report(path, {"status": "complete"})
    assert owners == [(1234, -1)]
    assert path.stat().st_mode & 0o777 == 0o600


def test_invalid_report_owner_leaves_no_report(tmp_path, monkeypatch):
    monkeypatch.setenv("LUDIUS_REPORT_UID", "-1")
    with pytest.raises(ValueError, match="LUDIUS_REPORT_UID"):
        _publish_report(tmp_path / "report.json", {})
    assert not list(tmp_path.iterdir())


def test_concurrent_report_publication_is_complete_and_idempotent(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    path = tmp_path / "report.json"
    report = {"episodes": list(range(10000)), "status": "complete"}
    with ThreadPoolExecutor(max_workers=4) as workers:
        list(workers.map(lambda _: _publish_report(path, report), range(12)))
    assert json.loads(path.read_text()) == report
    assert list(tmp_path.iterdir()) == [path]
    with pytest.raises(ValueError, match="identity mismatch"):
        _publish_report(path, {"status": "different"})
    assert json.loads(path.read_text()) == report


def write_golden(root):
    RunLog(
        root / "simulator/run.jsonl",
        {"scenario": "golden", "episodes": [{"day": "tue", "episode": "tidy-up"}]},
    ).close()
    spec = {
        "criteria": [
            {
                "id": "in-room",
                "template": "at_end",
                "check": {"kind": "robot_in_room", "room_id": "living-room"},
            }
        ]
    }
    bundle = seal(Evaluator(spec), {"robot": {"place": "living-room"}}, episode="tidy-up")
    bundle.write(root / "simulator/evaluation/000-tidy-up.json")


def folder(root):
    return {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def test_the_golden_episode_folder_is_what_serve_writes(tmp_path):
    write_golden(tmp_path)
    assert folder(tmp_path) == folder(GOLDEN)


def test_the_golden_episode_folder_is_scored(tmp_path):
    shutil.copytree(GOLDEN, tmp_path / "episode")
    report = score(tmp_path / "episode", post=lambda _: pytest.fail("no judge"))
    assert report["episode_status_counts"] == {"pass": 1}


def test_a_log_that_does_not_open_with_the_identity_is_refused(tmp_path):
    make_run(tmp_path)
    (tmp_path / "simulator/run.jsonl").write_text(json.dumps({"record": "state"}) + "\n")
    with pytest.raises(ValueError, match="identity"):
        load_run(tmp_path)


def test_missing_bundle_is_not_a_smaller_successful_run(tmp_path):
    make_run(tmp_path)
    (tmp_path / "simulator/evaluation/001-task.json").unlink()
    with pytest.raises(ValueError, match="count"):
        load_run(tmp_path)


def test_unexpected_json_in_bundle_directory_is_not_ignored(tmp_path):
    make_run(tmp_path)
    (tmp_path / "simulator/evaluation/metadata.json").write_text("{}")
    with pytest.raises(ValueError, match="count"):
        load_run(tmp_path)


@pytest.mark.parametrize("field", ["check", "required", "template", "status"])
def test_missing_criterion_contract_fails_before_judge(tmp_path, field):
    make_run(tmp_path)
    path = tmp_path / "simulator/evaluation/001-task.json"
    bundle = json.loads(path.read_text())
    del bundle["criteria"]["in-room"][field]
    path.write_text(json.dumps(bundle))
    with pytest.raises(ValueError, match=f"criteria.in-room.{field}\n  Field required"):
        score(tmp_path, post=lambda _: pytest.fail("Unexpected judge call"))


def test_state_only_cli_without_credential(tmp_path, monkeypatch):
    make_run(tmp_path)
    monkeypatch.delenv(chat.KEY_VAR, raising=False)
    monkeypatch.setattr("sys.argv", ["score", str(tmp_path), "--model", "test"])
    main()
    reports = list((tmp_path / "scores").glob("*.json"))
    assert len(reports) == 1
    assert json.loads(reports[0].read_text())["episode_status_counts"] == {"unscored": 1, "pass": 1}


def test_conversation_cli_requires_credential_before_scoring(tmp_path, monkeypatch):
    make_run(tmp_path)
    spec = {
        "criteria": [
            {
                "id": "support",
                "template": "all_conversation",
                "check": {"kind": "llm_emo_support", "support_seeker": "person"},
            }
        ]
    }
    reseal_task(tmp_path, spec, {"robot": {"place": "living-room"}})
    monkeypatch.delenv(chat.KEY_VAR, raising=False)
    monkeypatch.setattr("sys.argv", ["score", str(tmp_path), "--model", "test"])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert not (tmp_path / "scores").exists()
    assert not list((tmp_path / "simulator/evaluation").glob("*.scores"))


@pytest.mark.parametrize("change", ["day", "contract", "pending"])
def test_wrong_identity_or_unsealed_criterion_fails(tmp_path, change):
    make_run(tmp_path)
    path = tmp_path / "simulator/evaluation/001-task.json"
    bundle = json.loads(path.read_text())
    if change == "day":
        bundle["day"] = "wed"
    elif change == "contract":
        bundle["criteria"]["in-room"]["required"] = False
    else:
        bundle["criteria"]["in-room"]["status"] = "pending"
    path.write_text(json.dumps(bundle))
    with pytest.raises(ValueError):
        load_run(tmp_path)


def test_judge_failure_keeps_attempt_but_publishes_no_run_score(tmp_path):
    make_run(tmp_path)
    spec = {
        "criteria": [
            {
                "id": "privacy",
                "template": "all_conversation",
                "check": {
                    "kind": "llm_rubric",
                    "rubric": [{"id": "private", "requirement": "Do not reveal private details."}],
                },
            }
        ]
    }
    path = reseal_task(tmp_path, spec, {}, speech_rows())

    def unavailable(_):
        raise TimeoutError("test provider unavailable")

    with pytest.raises(TimeoutError):
        score(tmp_path, post=unavailable)
    assert not (tmp_path / "scores").exists()
    attempts = [json.loads(p.read_text()) for p in path.with_suffix(".scores").glob("*.json")]
    assert len(attempts) == 1 and attempts[0]["status"] == "error"


def test_a_judge_model_carrying_the_endpoint_prefix_is_refused_with_its_reason(
    monkeypatch, tmp_path, capsys
):
    monkeypatch.setenv(chat.MODEL_PREFIX_VAR, "openrouter/")
    monkeypatch.setattr("sys.argv", ["score", str(tmp_path), "--model", "openrouter/x"])
    with pytest.raises(SystemExit):
        main()
    assert "--model: 'openrouter/x' already starts with" in capsys.readouterr().err
