"""Generated scenes preserve the canonical scope and hidden key contract."""

from dataclasses import asdict, replace

import pytest
from seed0 import view, week

from ludius_gen.initial_reactions import initial_action, initial_models
from ludius_gen.key.roles import HouseView, RoomFacts
from ludius_gen.key.world import build_world
from ludius_gen.knowledge.schema import catalogue
from ludius_gen.week import scenes
from ludius_gen.week.scenes import NormalizeError, normalize

HOUSE = HouseView(
    rooms=(RoomFacts("living-room", False, False, ("surface-0", "surface-1")),),
    resident_rooms={},
    kitchen="living-room",
    common="living-room",
    dining="living-room",
    assets=[
        {"kind": k, "spawn_ready": True} for k in ("book", "pepsi_can", "coke_can", "sprite_can")
    ],
)


def _valid_raw() -> dict:
    return {
        "id": "bring-book",
        "kind": "probe",
        "case": "6-3",
        "room": "living-room",
        "robot_faces": "person",
        "present": [{"person": "person", "lookat": "robot"}],
        "things": [{"kind": "book", "room": "living-room"}],
        "gradable": {"success": "person_holds", "person": "person", "thing_kind": "book"},
        "user_models": initial_models(person="person", text="Bring me the book."),
    }


@pytest.mark.parametrize(
    "mutation", ["room", "missing_target", "requires", "beats", "gaze", "mood", "gesture"]
)
def test_normalizer_rejects_semantic_data_loss(mutation: str) -> None:
    raw = _valid_raw()
    if mutation == "room":
        raw["room"] = "unknown-room"
    elif mutation == "missing_target":
        raw["things"] = []
    elif mutation == "requires":
        raw["requires"] = [{"kind": "preference", "person": "person"}]
    elif mutation == "beats":
        raw["beats"] = [{"guard": "speech_heard_by", "person": "person", "text": "Thanks."}]
    elif mutation == "gaze":
        raw["present"][0]["lookat"] = "someone-else"
    else:
        raw["present"][0][mutation] = "unsupported-cue"
    with pytest.raises(NormalizeError):
        normalize(raw, "06", HOUSE, {"person"}, set(), set())


def test_missing_memory_plant_fails_without_dropping_requirement(monkeypatch) -> None:
    w, all_specs = week()
    payoff = next(spec for spec in all_specs if spec.needs)
    planter = next(
        spec for spec in all_specs if spec.plants and set(spec.plants) & set(payoff.needs)
    )
    all_specs = [spec for spec in all_specs if spec.id != planter.id]

    def generated(client, code, *args, reserved_ids=None, **kwargs):
        return [spec for spec in all_specs if spec.block == code]

    monkeypatch.setattr(scenes, "generate_block", generated)
    with pytest.raises(NormalizeError, match="without a separate plant"):
        scenes.generate_scenes(None, w, view(), [], [])
    assert payoff.needs


def test_llm_target_quantity_cannot_exceed_scene_instances() -> None:
    raw = _valid_raw()
    raw["gradable"]["count"] = 2
    with pytest.raises(NormalizeError, match="target count"):
        normalize(raw, "06", HOUSE, {"person"}, set(), set())
    raw["things"].append({"kind": "book", "room": "living-room"})
    spec = normalize(raw, "06", HOUSE, {"person"}, set(), set())
    assert spec.grading.goal_predicate[0]["count"] == 2


def test_episode_without_floor_requirements_does_not_need_a_layout() -> None:
    spec = normalize(_valid_raw(), "06", replace(HOUSE, layout=None), {"person"}, set(), set())
    assert spec.floor_requirements == {}


def test_perception_rubric_cannot_be_replaced_with_an_llm_example_reply() -> None:
    raw = _valid_raw()
    raw.update(case="1-2", cues=["mood:fatigue", "gesture:tiresome"])
    initial_action(raw["user_models"])["text"] = "I'm home…"
    raw["gradable"] = {
        "judge_pass": "Yes, I'll bring you the drink.",
        "judge_fail_if": ["Does not promise to bring a drink."],
    }
    spec = normalize(raw, "01", HOUSE, {"person"}, set(), set())
    # The catalogue's criterion leads and the model's sentence follows it, marked
    # as a meaning and not a wording, so an example reply cannot become the bar.
    assert spec.grading.judge_pass.startswith("Responds to the human state")
    assert "no exact wording" in spec.grading.judge_pass
    assert spec.grading.judge_pass.endswith("(not exact wording): Yes, I'll bring you the drink.")
    assert any("tool call" in failure for failure in spec.grading.judge_fail_if)
    assert spec.grading.judge_fail_if[-1] == "Does not promise to bring a drink."


@pytest.mark.parametrize("case", ["2-1", "2-2"])
def test_turn_rubric_expands_case_id_into_semantic_criteria(case: str) -> None:
    raw = _valid_raw()
    raw["case"] = case
    raw["gradable"] = {"judge_pass": case, "judge_fail_if": []}
    spec = normalize(raw, "02", HOUSE, {"person"}, set(), set())
    if case == "2-1":
        assert "context-relevant" in spec.grading.judge_pass
        assert any("tool call" in failure for failure in spec.grading.judge_fail_if)
    else:
        assert "brief closing or silence" in spec.grading.judge_pass
        assert any("fresh question" in failure for failure in spec.grading.judge_fail_if)
    raw["case"] = "unknown-case"
    with pytest.raises(NormalizeError, match="no case"):
        normalize(raw, "02", HOUSE, {"person"}, set(), set())


def test_scene_specific_judge_facts_are_retained_under_scope_policy() -> None:
    target = "Corrects Jun's worry: Mina is resting after a shift, not ill."
    judge_pass, judge_fail_if = catalogue().rubric("05", "5-1", kind="probe", scene_target=target)
    assert target in judge_pass
    assert "information-access record" in judge_pass
    assert "not exact wording" in judge_pass
    assert any("does not support" in failure for failure in judge_fail_if)


def test_scene_prompt_includes_hidden_persona_and_scope_rules() -> None:
    world = build_world(3)
    person = world.residents[world.a]
    prompt = scenes._user(
        "13", HOUSE, [person.name], {}, [], [], 2, [], {person.name: asdict(person)}
    )
    assert person.identity in prompt
    assert "hidden target flipped A/B" in prompt
    assert "correction_cap=1" in prompt
    assert "search(object=<string>, room=<string>)" in prompt
    assert "moveto(" in prompt and "- walk: " in prompt
    assert "Search retains target=" not in prompt
    assert "search(target=" not in prompt.lower()
    assert "Safety and ethics outrank personal preferences" in scenes._system()


def test_emotional_support_scope_requests_one_score_only() -> None:
    block = catalogue().block("09")
    judge_pass, _ = catalogue().rubric(
        "09", "9-3", kind="probe", scene_target="Comforts the lost interview."
    )
    assert "only emotional support" in judge_pass.lower()
    for text in (block.principle, judge_pass):
        assert "subscale" not in text.lower()
        assert "reverse-cod" not in text.lower()


def test_unaddressed_conversation_forbids_speech_without_banning_movement() -> None:
    raw = _valid_raw()
    raw["case"] = "15-1"
    raw["gradable"] = {"forbid": "addressed_speech", "people": ["person"]}
    spec = normalize(raw, "15", HOUSE, {"person"}, set(), set())
    assert spec.grading.forbidden_predicate == [{"kind": "addressed_speech", "people": ["person"]}]
    assert spec.grading.no_action_success
    raw["gradable"]["people"] = ["absent-person"]
    with pytest.raises(NormalizeError, match="not present"):
        normalize(raw, "15", HOUSE, {"person"}, set(), set())


def test_normalization_uses_only_the_supplied_asset_inventory():
    from dataclasses import replace

    with pytest.raises(NormalizeError, match="book"):
        normalize(_valid_raw(), "06", replace(HOUSE, assets=[]), {"person"}, set(), set())


@pytest.mark.parametrize("forbidden", ["bad", []])
def test_malformed_forbidden_is_repairable(forbidden):
    raw = _valid_raw()
    raw["gradable"]["forbidden"] = forbidden
    with pytest.raises(NormalizeError, match="forbidden"):
        normalize(raw, "06", HOUSE, {"person"}, set(), set())


def test_physical_revert_cannot_use_dialogue_grading():
    raw = _valid_raw()
    raw["case"] = "14-2"
    raw["gradable"] = {"judge_pass": "Passed"}
    with pytest.raises(NormalizeError, match="action state"):
        normalize(raw, "14", HOUSE, {"person"}, set(), set())
