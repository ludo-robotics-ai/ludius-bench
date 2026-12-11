"""The maintained user-model guide stays executable and routed to authors."""

from __future__ import annotations

import re
from pathlib import Path
from typing import get_args

import yaml
from ludius.episodes.reactions import CHARACTER_ACTIONS, UserModel

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "src" / "ludius_gen" / "knowledge" / "user-model-authoring.md"


def _example(name: str) -> dict:
    text = GUIDE.read_text()
    match = re.search(rf"### {re.escape(name)}\n.*?```yaml\n(.*?)```", text, re.DOTALL)
    assert match, f"missing {name!r} YAML example"
    return yaml.safe_load(match.group(1))


def test_fixed_scenario_response_example_loads() -> None:
    model = UserModel.model_validate(_example("Fixed scenario-critical response"))

    response = model.reactions[0].response
    assert response.mode == "fixed"
    assert response.actions[0].text == "I asked for cola, not water."


def test_unexpected_input_example_lists_only_candidates_that_act() -> None:
    # Silence is the runtime's `none`, so the guide's example authors none.
    model = UserModel.model_validate(_example("LLM-selected unexpected input"))

    response = model.reactions[0].response
    assert response.mode == "llm_select"
    assert [candidate.id for candidate in response.candidates] == ["clarify", "redirect"]
    assert all(candidate.actions for candidate in response.candidates)


def test_guide_names_every_character_action_kind() -> None:
    guide = GUIDE.read_text()
    kinds = [get_args(cls.model_fields["kind"].annotation)[0] for cls in CHARACTER_ACTIONS]

    assert len(kinds) == 8
    for kind in kinds:
        assert f"`{kind}`" in guide, kind


def test_character_action_example_loads() -> None:
    model = UserModel.model_validate(_example("Character actions in one response"))

    kinds = [action.kind for action in model.reactions[0].response.actions]
    assert kinds == ["stand", "put_down", "look", "say", "leave"]


def test_guide_names_the_supported_event_functions_and_authoring_route() -> None:
    guide = GUIDE.read_text()
    assert "`robot_knock_finished`" in guide
    assert "`speech_finished`" in guide
    assert "`character_received_object`" in guide
    assert "Do not use `speech_finished` for interrupted or unheard speech" in guide

    generator_guide = (ROOT / "README.md").read_text()
    assert "knowledge/user-model-authoring.md" in generator_guide
    assert "explicit input" in generator_guide
