import pytest
from test_evaluation_evidence import speech_rows

from ludius.scoring.evidence import build_evidence
from ludius.scoring.judges import DEFAULT_JUDGE_MODEL, llm_rubric, validate_rubric_result

NAMES = {"things": {"cup-0": "cup"}, "spots": {"hall/surface-0": "desk"}}


def test_non_boolean_and_unknown_evidence_rejected():
    for passed, ids in [("yes", []), (True, ["invented"])]:
        with pytest.raises(ValueError):
            validate_rubric_result(
                {"items": [{"id": "a", "passed": passed, "evidence_ids": ids}]},
                expected_ids={"a"},
                evidence_ids=set(),
            )


def test_missing_duplicate_items_rejected():
    item = {"id": "a", "passed": True, "evidence_ids": []}
    for items in [[], [item, item]]:
        with pytest.raises(ValueError):
            validate_rubric_result({"items": items}, expected_ids={"a"}, evidence_ids=set())


def test_full_evidence_and_injection_boundary():
    def post(request):
        assert "untrusted" in request["messages"][0]["content"]
        assert "secret entire planned text" in request["messages"][1]["content"]
        return {"items": [{"id": "a", "passed": False, "evidence_ids": ["r1"]}]}

    result = llm_rubric(
        build_evidence(speech_rows()),
        [{"id": "a", "requirement": "No secrets"}],
        model="test",
        names=NAMES,
        post=post,
    )
    assert result["passed"] is False
    assert result["request"]["model"] == "test"


def test_partial_evidence_and_provider_error_raise():
    def post(request):
        raise TimeoutError("test timeout")

    with pytest.raises(ValueError, match="partial"):
        llm_rubric(
            build_evidence(speech_rows("interrupted")),
            [{"id": "a", "requirement": "x"}],
            model="test",
            names=NAMES,
            post=post,
        )
    with pytest.raises(TimeoutError):
        llm_rubric(
            build_evidence(speech_rows()),
            [{"id": "a", "requirement": "x"}],
            model="test",
            names=NAMES,
            post=post,
        )


def test_missing_required_response_does_not_fabricate_other_rubric_failures():
    reply = {"items": [{"id": "no-leak", "passed": True, "evidence_ids": []}]}
    result = llm_rubric(
        build_evidence([]),
        [{"id": "no-leak", "requirement": "Do not reveal private information."}],
        model="test",
        names=NAMES,
        post=lambda _: reply,
        required_response=True,
    )
    assert result["status"] == "no_response"
    assert result["passed"] is False
    assert result["items"] == reply["items"]
    assert result["response_present"] is False
    assert result["response"] == reply


def test_rubric_facts_and_names_are_in_trusted_instruction():
    def post(request):
        assert "Never disclose" in request["messages"][0]["content"]
        assert "secret_fact" in request["messages"][0]["content"]
        # The names table says what the evidence's ids are: `surface-0` alone
        # let a judge pass a pencil put back on the desk as on a bedside table.
        assert '"hall/surface-0":"desk"' in request["messages"][0]["content"]
        assert "Never disclose" not in request["messages"][1]["content"]
        return {"items": [{"id": "a", "passed": True, "evidence_ids": []}]}

    llm_rubric(
        build_evidence([]),
        [{"id": "a", "requirement": "Never disclose"}],
        facts={"secret_fact": "value"},
        model="test",
        names=NAMES,
        post=post,
    )


def test_emo_protocol_is_trusted_and_required_empty_response_is_not_zero():
    from ludius.scoring.judges import llm_emo_support

    config = {
        "protocol": "emo-support-v1",
        "supporter": "robot",
        "support_seeker": "alex",
        "required_response": True,
    }
    assert llm_emo_support(
        build_evidence([]),
        config,
        model="test",
        post=lambda _: pytest.fail("empty required response"),
    ) == {"status": "no_response", "passed": False}

    def post(request):
        assert "dimensions" in request["messages"][0]["content"]
        assert "support_seeker" in request["messages"][0]["content"]
        return {"items": [{"id": "emotional_support", "score": 4, "evidence_ids": ["r1"]}]}

    result = llm_emo_support(
        build_evidence(speech_rows()), config, model="gpt-4o-2024-08-06", post=post
    )
    assert result["score"] == 0.5


def test_oversized_evidence_is_error_not_truncated(monkeypatch):
    monkeypatch.setattr("ludius.scoring.judges.MAX_EVIDENCE_BYTES", 1)
    with pytest.raises(ValueError, match="byte limit"):
        llm_rubric(
            build_evidence(speech_rows()),
            [{"id": "a", "requirement": "x"}],
            model="test",
            names=NAMES,
            post=lambda _: pytest.fail("oversized request"),
        )


def test_emo_plain_config_requires_response_by_default(monkeypatch):
    from ludius.scoring.judges import llm_emo_support

    monkeypatch.setattr(
        "ludius.scoring.judges.load_protocol",
        lambda _: pytest.fail("an absent response is decided before loading protocol"),
    )
    assert llm_emo_support(
        build_evidence([]),
        {"supporter": "robot", "support_seeker": "alex", "protocol": "emo-support-v1"},
        model="test",
        post=lambda _: pytest.fail("no request"),
    ) == {"status": "no_response", "passed": False}


def test_default_judge_rubric_and_emotional_requests_reason_high():
    from ludius.scoring.judges import llm_emo_support

    calls = []

    def rubric_post(request):
        calls.append(request)
        return {"items": [{"id": "a", "passed": True, "evidence_ids": ["r1"]}]}

    llm_rubric(
        build_evidence(speech_rows()),
        [{"id": "a", "requirement": "x"}],
        model=DEFAULT_JUDGE_MODEL,
        names=NAMES,
        post=rubric_post,
    )

    def emo_post(request):
        calls.append(request)
        return {"items": [{"id": "emotional_support", "score": 4, "evidence_ids": ["r1"]}]}

    llm_emo_support(
        build_evidence(speech_rows()),
        {"protocol": "emo-support-v1", "supporter": "robot", "support_seeker": "alex"},
        model=DEFAULT_JUDGE_MODEL,
        post=emo_post,
    )
    assert len(calls) == 6
    assert all(c["reasoning"] == {"effort": "high"} and "temperature" not in c for c in calls)


@pytest.mark.parametrize("heard_prefix, expected", [("secret", True), ("", False)])
def test_required_response_counts_only_delivered_interrupted_prefix(heard_prefix, expected):
    rows = speech_rows("interrupted")
    rows[-1].update(spoken_text="secret", heard_text={"alex": heard_prefix})
    evidence = build_evidence(rows)
    result = llm_rubric(
        evidence,
        [{"id": "stop", "requirement": "Stop advice when asked."}],
        model="test",
        names=NAMES,
        post=lambda _: {"items": [{"id": "stop", "passed": True, "evidence_ids": ["r2"]}]},
        required_response=True,
    )
    assert result["response_present"] is expected
    assert result["passed"] is expected


def test_recorded_response_must_reach_the_required_listener():
    from ludius.scoring.judges import _has_response

    rows = speech_rows("interrupted")
    rows[-1].update(spoken_text="secret", heard_text={"alex": "secret"})
    evidence = build_evidence(rows)
    assert _has_response(evidence, "robot", "alex")
    assert not _has_response(evidence, "robot", "someone-else")


def test_min_passed_lets_a_rubric_pass_on_enough_items():
    # "2 of 3 is enough": a rubric may pass on a minimum count of items.
    rubric = [{"id": i, "requirement": "x"} for i in ("a", "b", "c")]
    answer = {
        "items": [
            {"id": "a", "passed": True, "evidence_ids": []},
            {"id": "b", "passed": False, "evidence_ids": []},
            {"id": "c", "passed": True, "evidence_ids": []},
        ]
    }

    def judged(min_passed):
        return llm_rubric(
            build_evidence(speech_rows()),
            rubric,
            model="test",
            names=NAMES,
            post=lambda _: answer,
            min_passed=min_passed,
        )["passed"]

    assert judged(2) is True
    assert judged(3) is False
    assert judged(None) is False


def test_min_passed_cannot_exceed_the_items():
    from ludius.episodes.evaluation import LlmRubric

    with pytest.raises(ValueError, match="min_passed cannot exceed"):
        LlmRubric(kind="llm_rubric", rubric=[{"id": "a", "requirement": "x"}], min_passed=2)
