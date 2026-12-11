"""`build()` is the one door: a scenario is a name under the one root.

Shipped scenarios are tracked under `scenarios/`, generated and fetched ones
sit beside them untracked, and a caller owns nothing but the name.
These tests run against a temporary scenarios root — a copy of the real
`emily-alone` — so nothing here writes into the checkout; the house is the
real baked one, skipped where it is absent, like every test that runs the
shipped scenario.
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import pytest
import yaml
from aim import point_at
from baked import house_of

from ludius import component
from ludius.capabilities import build, load_scenario, scenario_dirs

REAL = Path(component.SCENARIOS)


def _root_with(tmp_path, ids: list[str]) -> Path:
    """A scenarios root holding copies of emily-alone under the given ids."""
    root = tmp_path / "scenarios"
    root.mkdir()
    for scenario_id in ids:
        dest = root / scenario_id
        shutil.copytree(REAL / "emily-alone", dest)
        file = yaml.safe_load((dest / "scenario.yaml").read_text())
        file["id"] = scenario_id
        (dest / "scenario.yaml").write_text(yaml.safe_dump(file))
    return root


def test_a_shipped_name_builds(tmp_path, monkeypatch) -> None:
    house_of("emily-alone")
    point_at(monkeypatch, _root_with(tmp_path, ["emily-alone"]))
    b = build("emily-alone", tmp_path / "run", with_renderer=False)
    assert b.scenario.file.id == "emily-alone"


def test_fresh_preserves_selector_and_clears_runtime_history(tmp_path, monkeypatch) -> None:
    house_of("emily-alone")
    point_at(monkeypatch, _root_with(tmp_path, ["emily-alone"]))
    payloads = []

    def selector(payload):
        payloads.append(payload)
        return {"choices": [{"message": {"content": json.dumps({"choice_id": "acknowledge"})}}]}

    b = build(
        "emily-alone",
        tmp_path / "run",
        with_renderer=False,
        first_episode="introduction",
        last_episode="introduction",
        human_post=selector,
    )
    b.advance(until=b.sim.speech.active["emily"].ends_at)
    b.issue({"command": "say", "arguments": {"text": "Hi Emily, nice to meet you."}})
    assert b.advance()["command"] == "say"

    context = json.loads(payloads[0]["messages"][1]["content"])
    assert "mid-thirties" in context["character"]["profile"]["identity"]
    assert [p["id"] for p in context["character"]["profile"]["preferences"]] == [
        "prefers-a-warning",
        "prefers-coke-over-pepsi",
    ]

    fresh = b.fresh(tmp_path / "again")
    assert fresh._human_post is selector
    assert all(row.get("source_id") != "c1" for row in fresh.sim.reactions.history["emily"])


def test_a_second_name_under_the_root_builds(tmp_path, monkeypatch) -> None:
    house_of("emily-alone")
    point_at(monkeypatch, _root_with(tmp_path, ["emily-away"]))
    b = build("emily-away", tmp_path / "run", with_renderer=False)
    assert b.scenario.file.id == "emily-away"


def test_a_name_nowhere_names_the_root(tmp_path, monkeypatch) -> None:
    root = _root_with(tmp_path, [])
    point_at(monkeypatch, root)
    with pytest.raises(LookupError, match=re.escape(str(root))):
        build("nosuch", tmp_path / "run", with_renderer=False)


def test_the_listing_walks_the_same_root_as_the_resolver(tmp_path, monkeypatch) -> None:
    root = _root_with(tmp_path, ["emily-alone", "emily-away"])
    # Emit's dot-named staging dirs are possibly torn, never a scenario to list.
    staging = root / ".writing-x-1"
    staging.mkdir()
    (staging / "scenario.yaml").write_text("")
    point_at(monkeypatch, root)
    dirs = scenario_dirs()
    assert dirs == {"emily-alone": root / "emily-alone", "emily-away": root / "emily-away"}


def test_a_scenario_can_be_read_without_assembling_a_run(tmp_path, monkeypatch) -> None:
    # No house guard: reading the files never touches the house store.
    point_at(monkeypatch, _root_with(tmp_path, ["emily-away"]))
    assert load_scenario("emily-away").file.id == "emily-away"
    with pytest.raises(LookupError, match="nosuch"):
        load_scenario("nosuch")
