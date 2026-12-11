import pytest
from sealing import seal

from ludius.scoring.runtime import Evaluator


def spec(template="within", **kw):
    return {
        "criteria": [
            {
                "id": "visit",
                "template": template,
                "check": {"kind": "robot_in_room", "room_id": "bedroom"},
                **kw,
            }
        ]
    }


def sealed(evaluator, final_state, records):
    return seal(evaluator, final_state, records).document()


def state(room):
    return {"robot": {"place": room}}


def test_intermediate_visits_and_violations_survive():
    for template, expected in [("within", True), ("maintain", False), ("at_end", False)]:
        evaluator = Evaluator(spec(template))
        for seq, room in enumerate(["hall", "bedroom", "hall"]):
            evaluator.observe(seq, state(room), [])
        result = sealed(evaluator, state("hall"), [])
        assert result["criteria"]["visit"]["passed"] is expected


def test_observation_idempotency_and_sealing_freeze():
    evaluator = Evaluator(spec())
    evaluator.observe(2, state("hall"), [])
    evaluator.observe(2, state("bedroom"), [])
    with pytest.raises(ValueError):
        evaluator.observe(1, state("hall"), [])
    final = state("hall")
    result = sealed(evaluator, final, [])
    final["robot"]["place"] = "bedroom"
    result["evidence_input"]["final_state"]["robot"]["place"] = "bedroom"
    assert sealed(evaluator, final, [])["evidence_input"]["final_state"] == state("hall")
    assert sealed(evaluator, final, [])["passed"] is False
    with pytest.raises(RuntimeError):
        evaluator.observe(3, final, [])


def test_required_untriggered_does_not_pass():
    evaluator = Evaluator(spec(start_on={"record": "issued", "command": "say"}))
    evaluator.observe(0, state("bedroom"), [])
    result = sealed(evaluator, state("bedroom"), [])
    assert result["criteria"]["visit"]["status"] == "not_triggered"
    assert result["passed"] is False


def test_unscored():
    assert sealed(Evaluator(None), {}, [])["status"] == "unscored"


def test_an_episode_whose_test_never_arose_is_invalid():
    # The refusal to respect is spoken only if the robot offers: once is enough.
    refused = {"kind": "robot_in_room", "room_id": "kitchen"}
    never = Evaluator({**spec(), "exercised": refused})
    never.observe(0, state("bedroom"), [])
    result = sealed(never, state("bedroom"), [])
    assert result["criteria"]["visit"]["passed"] is True
    assert (result["status"], result["passed"]) == ("invalid", None)
    assert result["exercised"] == {"check": refused, "passed": False}
    once = Evaluator({**spec(), "exercised": refused})
    for seq, room in enumerate(["kitchen", "bedroom"]):
        once.observe(seq, state(room), [])
    result = sealed(once, state("bedroom"), [])
    assert (result["status"], result["exercised"]["passed"]) == ("pass", True)


def test_start_on_uses_common_records_and_preserves_earlier_evidence():
    evaluator = Evaluator(
        spec(
            start_on={
                "record": "utterance_finished",
                "heard_by": "robot",
                "source_action_id": "closing",
            }
        )
    )
    evaluator.observe(0, state("bedroom"), [])
    records = [
        {
            "record_id": "r1",
            "seq": 1,
            "record": "utterance_finished",
            "heard_by": ["robot"],
            "source_action_id": "closing",
        }
    ]
    evaluator.observe(2, state("hall"), records)
    records[0]["heard_by"].clear()
    evaluator.observe(3, state("bedroom"), [])
    result = sealed(evaluator, state("hall"), [])
    assert result["passed"] is True
    assert result["evidence_input"]["records"][0]["heard_by"] == ["robot"]


def test_llm_criteria_are_pending_until_judged():
    evaluator = Evaluator(
        {
            "criteria": [
                {
                    "id": "polite",
                    "template": "all_conversation",
                    "check": {
                        "kind": "llm_rubric",
                        "rubric": [{"id": "courtesy", "requirement": "Be polite"}],
                    },
                }
            ]
        }
    )
    assert sealed(evaluator, {}, [])["status"] == "pending"


def test_optional_untriggered_does_not_mask_required_success():
    value = spec(required=False, start_on={"record": "issued"})
    value["criteria"].append(
        {
            "id": "finish",
            "template": "at_end",
            "check": {"kind": "robot_in_room", "room_id": "hall"},
        }
    )
    result = sealed(Evaluator(value), state("hall"), [])
    assert result["passed"] is True
    assert result["criteria"]["visit"]["status"] == "not_triggered"


def test_all_optional_is_unscored_even_when_true():
    result = sealed(Evaluator(spec(required=False)), state("bedroom"), [])
    assert result["status"] == "unscored"
    assert result["passed"] is None
    assert result["criteria"]["visit"]["passed"] is True


def test_numeric_judge_remains_pending_without_invented_threshold():
    value = {
        "criteria": [
            {
                "id": "support",
                "template": "all_conversation",
                "check": {"kind": "llm_emo_support", "support_seeker": "amy"},
            }
        ]
    }
    result = sealed(Evaluator(value), {}, [])
    assert result["status"] == "pending"
    assert result["passed"] is None
    assert result["criteria"]["support"]["passed"] is None
    assert "score" not in result["criteria"]["support"]


@pytest.mark.parametrize("template", ["at_end", "within", "maintain"])
@pytest.mark.parametrize("observe_first", [False, True])
def test_seal_attributes_new_result_to_terminal_evidence(template, observe_first):
    evaluator = Evaluator(spec(template))
    if observe_first:
        evaluator.observe(1, state("hall" if template == "within" else "bedroom"), [])
    room = "hall" if template == "maintain" else "bedroom"
    terminal = {"record_id": "r4", "seq": 4, "record": "state", **state(room)}
    result = sealed(evaluator, state(room), [terminal])
    assert result["criteria"]["visit"]["evidence_ids"] == ["r4"]
    assert result["passed"] is (template != "maintain")
