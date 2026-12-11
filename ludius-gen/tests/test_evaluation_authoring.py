"""The authoring guide's examples are accepted by the shipped vocabulary."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml
from ludius.episodes.evaluation import EvaluationSpec, validate_references
from pydantic import ValidationError

GUIDE = (
    Path(__file__).resolve().parents[1]
    / "src"
    / "ludius_gen"
    / "knowledge"
    / "evaluation-authoring.md"
)


def _example(block: str) -> dict:
    text = GUIDE.read_text()
    match = re.search(rf"Block {re.escape(block)}\b.*?```yaml\n(.*?)```", text, re.DOTALL)
    assert match, f"missing Block {block} YAML example"
    return yaml.safe_load(match.group(1))["evaluation"]


STATE = {
    "robot": {"place": "hall", "holding": {}},
    "people": {"emily": {"place": "hall", "holding": {}}},
    "things": {"mug-0": {"place": "kitchen", "at": "counter-0"}},
    "rooms": {
        "hall": {
            "curtains": "open",
            "lights": "on",
            "tv": "off",
            "speaker": "off",
            "climate": "off",
            "spills": [],
        },
        "bedroom": {
            "curtains": None,
            "lights": "on",
            "tv": None,
            "speaker": "off",
            "climate": "off",
            "spills": [],
        },
    },
}
ROOMS = {"hall": {"floor-0"}, "bedroom": {"floor-0"}, "kitchen": {"counter-0"}}


@pytest.mark.parametrize("block", ["01", "02-2", "09", "13", "14", "15"])
def test_documented_examples_validate_against_real_schema_and_keys(block: str) -> None:
    spec = EvaluationSpec.model_validate(_example(block))

    validate_references(
        spec, state=STATE, rooms=ROOMS, authored_refs={"conversation-closing", "correction-stop"}
    )


def test_guide_exports_schema_and_rejects_unsupported_device_state() -> None:
    text = GUIDE.read_text()
    assert "EvaluationSpec.model_json_schema()" in text
    assert "validate_references(...)" in text
    assert "source_reaction_id" not in text
    assert "response.actions[].id" in text
    assert "response.actions[].id" in text

    with pytest.raises(ValidationError):
        EvaluationSpec.model_validate(
            {
                "criteria": [
                    {
                        "id": "tv-off",
                        "template": "at_end",
                        "check": {
                            "kind": "device_state",
                            "device_id": "tv",
                            "field": "power",
                            "value": False,
                        },
                    }
                ]
            }
        )
