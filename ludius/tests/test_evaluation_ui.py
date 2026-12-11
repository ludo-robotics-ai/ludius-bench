"""The operator can inspect evaluation without exposing it through serve."""

from __future__ import annotations

import sys
from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from debug_ui.server import make_app
from serve import benchmark_router


class _Benchmark:
    def __init__(self, results: dict) -> None:
        self.results = results

    def evaluation_results(self) -> dict:
        return self.results


class _Live:
    scenario_id = None

    def __init__(self, results: dict) -> None:
        self.bench = _Benchmark(results)

    def require(self) -> _Benchmark:
        return self.bench


def test_operator_evaluation_returns_the_benchmark_projection_verbatim() -> None:
    results = {
        "run_dir": "/tmp/run-2",
        "episodes": [
            {
                "episode": "01-introduction",
                "day": "mon",
                "status": "fail",
                "passed": False,
                "criteria": {
                    "greeting": {
                        "status": "fail",
                        "passed": False,
                        "evidence_ids": ["r3"],
                    }
                },
                "bundle_path": "/tmp/run-2/01-introduction/evaluation.json",
                "scoring_results": [{"status": "error", "error": "provider timeout"}],
            }
        ],
    }

    answer = TestClient(make_app(_Live(results))).get("/operator/evaluation")

    assert answer.status_code == 200
    assert answer.json() == results


def test_evaluation_panel_is_read_only_and_escapes_every_value() -> None:
    page = TestClient(make_app(_Live({"run_dir": "/tmp/run", "episodes": []}))).get("/").text

    assert 'id="evaluation"' in page
    assert 'call("/operator/evaluation")' in page
    assert "pending" in page
    assert "not_triggered" in page
    assert "unscored" in page
    assert "renderEvaluation" in page
    evaluation_renderer = page.split("function renderEvaluation", 1)[1].split(
        "async function refreshEvaluation", 1
    )[0]
    assert ".innerHTML" not in evaluation_renderer
    assert "textContent" in evaluation_renderer
    evaluation_panel = page.split("<h2><span>Evaluation</span>", 1)[1].split(
        '<div class="card detail">', 1
    )[0]
    assert "<button" not in evaluation_panel
    assert "onclick=" not in evaluation_panel
    assert "Cannot load evaluation:" in page


def test_scene_transition_has_an_operator_message() -> None:
    page = TestClient(make_app(_Live({"run_dir": "/tmp/run", "episodes": []}))).get("/").text

    assert 'ev.kind==="scene_transition"' in page
    assert "cancelled_command_ids" in page
    assert "Advance again for its opening" in page


def test_evaluation_route_is_absent_from_the_robot_server() -> None:
    app = FastAPI()
    app.include_router(benchmark_router(lambda: object()))

    assert TestClient(app).get("/operator/evaluation").status_code == 404
