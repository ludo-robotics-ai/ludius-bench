import json
from copy import deepcopy

import httpx
import pytest
from sealing import seal
from test_evaluation_evidence import speech_rows

from ludius import chat
from ludius.scoring.evidence import build_evidence
from ludius.scoring.judges import llm_emo_support
from ludius.scoring.protocol import load_protocol, validate_protocol
from ludius.scoring.provider import OpenAIJudge
from ludius.scoring.results import rescore_bundle
from ludius.scoring.runtime import Evaluator

MODEL = "gpt-4o-2024-08-06"
CONFIG = {"supporter": "robot", "support_seeker": "alex", "protocol": "emo-support-v1"}


@pytest.fixture(autouse=True)
def endpoint(monkeypatch):
    monkeypatch.setenv(chat.BASE_URL_VAR, "https://llm.test/v1")
    monkeypatch.setenv(chat.KEY_VAR, "private")


def answer(score):
    return {"items": [{"id": "emotional_support", "score": score, "evidence_ids": ["r1"]}]}


def bundle():
    spec = {
        "criteria": [
            {
                "id": "support",
                "template": "all_conversation",
                "check": {"kind": "llm_emo_support", **CONFIG},
            }
        ]
    }
    return seal(Evaluator(spec), {}, speech_rows())


@pytest.mark.parametrize(
    "scores,raw,normalized", [([1] * 5, 1, 0), ([7] * 5, 7, 1), ([7, 1, 4, 6, 2], 4, 0.5)]
)
def test_five_independent_scores_use_median_and_normalize(scores, raw, normalized):
    requests = []

    def post(request):
        requests.append(deepcopy(request))
        return answer(scores[len(requests) - 1])

    result = llm_emo_support(build_evidence(speech_rows()), CONFIG, model=MODEL, post=post)
    assert result["raw_score"] == raw
    assert result["score"] == normalized
    assert result["sampling"]["normalization"] == "protocol_min_max"
    assert [sample["raw_score"] for sample in result["samples"]] == scores
    assert len(requests) == 5 and all(r == requests[0] for r in requests)
    request = requests[0]
    assert request["temperature"] == 0 and request["model"] == MODEL
    assert len(request["messages"]) == 2
    schema = request["response_format"]["json_schema"]
    assert schema["strict"] is True
    fields = schema["schema"]["properties"]["items"]["items"]["properties"]
    assert fields["id"]["enum"] == ["emotional_support"]
    assert fields["score"] == {"type": "integer", "minimum": 1, "maximum": 7}
    assert fields["evidence_ids"]["items"]["enum"] == ["r1", "r2"]


def test_failure_after_successful_samples_preserves_all_exchanges(tmp_path):
    responses = [answer(4), answer(5)]
    calls = []

    def respond(request):
        calls.append(json.loads(request.content))
        if len(calls) == 3:
            return httpx.Response(500, json={"error": {"message": "provider failed"}})
        return httpx.Response(
            200,
            json={
                "model": MODEL,
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": json.dumps(responses[len(calls) - 1])},
                    }
                ],
            },
        )

    with (
        httpx.Client(transport=httpx.MockTransport(respond)) as client,
        pytest.raises(httpx.HTTPStatusError),
    ):
        rescore_bundle(
            bundle(),
            model=MODEL,
            post=OpenAIJudge(client=client),
            output_dir=tmp_path,
        )
    saved = json.loads(next(tmp_path.glob("*.json")).read_text())
    failed = saved["criteria"]["support"]
    assert saved["status"] == "error" and "score" not in failed
    assert saved["summary"]["numeric_scores"] == {}
    assert len(failed["exchanges"]) == 3
    assert failed["exchanges"][0]["response"] == responses[0]
    assert failed["exchanges"][1]["response"] == responses[1]
    assert "response" not in failed["exchanges"][2]
    assert failed["exchanges"][2]["provider_response"]["error"]["message"] == "provider failed"


def test_completed_five_sample_result_is_reused(tmp_path):
    first = rescore_bundle(bundle(), model=MODEL, post=lambda _: answer(4), output_dir=tmp_path)
    again = rescore_bundle(
        bundle(), model=MODEL, post=lambda _: pytest.fail("cache miss"), output_dir=tmp_path
    )
    assert again == first
    assert first["summary"]["numeric_scores"] == {"support": 0.5}
    criterion = first["criteria"]["support"]
    assert len(criterion["exchanges"]) == 5
    assert criterion["request"] == criterion["exchanges"][0]["request"]
    assert "response" not in criterion and "provider_response" not in criterion


@pytest.mark.parametrize("bad", [True, 0, 8, 4.5])
def test_invalid_sample_never_produces_a_median(bad):
    scores = iter([4, bad, 5, 5, 5])
    with pytest.raises(ValueError, match="scale"):
        llm_emo_support(
            build_evidence(speech_rows()), CONFIG, model=MODEL, post=lambda _: answer(next(scores))
        )


@pytest.mark.parametrize("model", [chat.DEEPSEEK, "openrouter/" + chat.DEEPSEEK])
def test_deepseek_is_sampled_five_times_on_its_providers_with_a_proxy_cache_off(model):
    requests = []

    def post(request):
        requests.append(deepcopy(request))
        return answer([6, 7, 6, 5, 6][len(requests) - 1])

    result = llm_emo_support(build_evidence(speech_rows()), CONFIG, model=model, post=post)
    assert result["raw_score"] == 6 and len(requests) == 5
    request = requests[0]
    assert "temperature" not in request and "reasoning_effort" not in request
    assert request["reasoning"] == {"effort": "high"}
    assert request["provider"] == chat.OPENROUTER[chat.DEEPSEEK][1]
    # Five identical calls on a caching proxy would be one cached answer.
    assert request["cache"] == {"no-cache": True}
    assert result["sampling"]["repetitions"] == 5 and result["sampling"]["model"] == model


def test_unverified_model_is_rejected_before_protocol_or_provider(monkeypatch):
    monkeypatch.setattr(
        "ludius.scoring.judges.load_protocol", lambda _: pytest.fail("protocol loaded")
    )
    with pytest.raises(ValueError, match="gpt-4o-2024-08-06"):
        llm_emo_support(
            build_evidence(speech_rows()),
            CONFIG,
            model="other",
            post=lambda _: pytest.fail("wrong model"),
        )


def test_protocol_rejects_additional_dimension_and_tampered_examples():
    protocol = load_protocol("emo-support-v1")
    extra = deepcopy(protocol)
    extra["dimensions"].append({**extra["dimensions"][0], "id": "advice_giving"})
    with pytest.raises(ValueError, match="emotional_support"):
        validate_protocol(extra)
    protocol["dimensions"][0]["examples"][0]["text"] += "tampered"
    with pytest.raises(ValueError, match="integrity"):
        validate_protocol(protocol)


def test_protocol_records_response_column_and_source_rights():
    protocol = load_protocol("emo-support-v1")
    assert protocol["response_field"] == "Human.response"
    assert protocol["source_repository_license"] == "MIT; Copyright (c) 2025 Aakriti Kumar"
    assert protocol["response_source_rights"] == (
        "No project license declared in OSF metadata; public content used under the OSF Terms of Use."
    )


def test_protocol_is_validated_once_before_five_samples(monkeypatch):
    import ludius.scoring.protocol as protocol_module

    original = protocol_module.validate_protocol
    calls = []

    def counted(protocol):
        calls.append(protocol)
        return original(protocol)

    monkeypatch.setattr(protocol_module, "validate_protocol", counted)
    llm_emo_support(build_evidence(speech_rows()), CONFIG, model=MODEL, post=lambda _: answer(4))
    assert len(calls) == 1


def test_request_schema_and_normalization_use_loaded_dimension(monkeypatch):
    protocol = load_protocol("emo-support-v1")
    protocol["dimensions"][0]["minimum"] = 2
    protocol["dimensions"][0]["maximum"] = 6
    monkeypatch.setattr("ludius.scoring.judges.load_protocol", lambda _: protocol)

    def post(request):
        fields = request["response_format"]["json_schema"]["schema"]["properties"]["items"][
            "items"
        ]["properties"]
        assert fields["id"]["enum"] == [protocol["dimensions"][0]["id"]]
        assert fields["score"] == {"type": "integer", "minimum": 2, "maximum": 6}
        return answer(3)

    result = llm_emo_support(build_evidence(speech_rows()), CONFIG, model=MODEL, post=post)
    assert result["raw_score"] == 3
    assert result["score"] == 0.25
    assert all(sample["score"] == 0.25 for sample in result["samples"])
