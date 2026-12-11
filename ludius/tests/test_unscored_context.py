"""An unscored episode reads as unscored on the page, and only with its reason."""

import json
import sys
from pathlib import Path

import pytest
from aim import build_module
from fastapi import HTTPException

# debug_ui/ sits beside src/, not inside the installed package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from debug_ui.server import ground_truth, week_structure


def test_an_unscored_row_is_shown_with_or_without_a_reason_and_needs_a_readable_artifact(tmp_path):
    scenario = build_module.load_scenario("emily-alone").model_copy(update={"root": tmp_path})
    first = scenario.file.week[0].episode
    row = {"episode": first, "scored": False, "block": None, "reason": "The robot is unboxed."}
    (tmp_path / "grading.json").write_text(json.dumps({"episodes": [row]}))
    assert ground_truth(scenario, first)["status"] == "unscored"
    assert week_structure(scenario)["episodes"][0]["scored"] is False
    # Published weeks leave many unscored rows without a reason.
    del row["reason"]
    (tmp_path / "grading.json").write_text(json.dumps({"episodes": [row]}))
    shown = ground_truth(scenario, first)
    assert (shown["status"], shown["reason"]) == ("unscored", None)
    for malformed in ("{", "{}", '{"episodes": [null]}'):
        (tmp_path / "grading.json").write_text(malformed)
        with pytest.raises(HTTPException) as invalid:
            week_structure(scenario)
        assert invalid.value.status_code == 409


def test_unscored_style_keeps_dashed_border_when_selected():
    html = (Path(__file__).resolve().parents[1] / "debug_ui/static/index.html").read_text()
    assert ".epline.unscored{" in html
    assert ".epline.unscored.live{" in html
    assert "border-style:dashed" in html
