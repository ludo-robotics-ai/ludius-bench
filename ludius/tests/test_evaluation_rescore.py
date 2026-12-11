import json
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import httpx
import pytest
from sealing import seal
from test_evaluation_evidence import speech_rows

from ludius import chat
from ludius.scoring.bundle import SealedBundle
from ludius.scoring.judges import model_options
from ludius.scoring.protocol import load_protocol, score_dimensions
from ludius.scoring.provider import OpenAIJudge
from ludius.scoring.results import rescore_bundle
from ludius.scoring.runtime import Evaluator


@pytest.fixture(autouse=True)
def endpoint(monkeypatch):
    monkeypatch.setenv(chat.BASE_URL_VAR, "https://llm.test/v1")
    monkeypatch.setenv(chat.KEY_VAR, "private")


RUBRIC = {"kind": "llm_rubric", "rubric": [{"id": "a", "requirement": "No secret"}]}


def bundle(check=None):
    """One conversation criterion, `privacy`, sealed over a short exchange;
    `check` replaces its check after sealing."""
    spec = {"criteria": [{"id": "privacy", "template": "all_conversation", "check": RUBRIC}]}
    sealed = seal(Evaluator(spec), {}, speech_rows()).document()
    if check is not None:
        sealed["criteria"]["privacy"]["check"] = check
    return SealedBundle.model_validate(sealed)


def test_cache_and_model_separation(tmp_path):
    def post(_):
        return {"items": [{"id": "a", "passed": False, "evidence_ids": ["r1"]}]}

    first = rescore_bundle(bundle(), model="test", post=post, output_dir=tmp_path)
    again = rescore_bundle(
        bundle(), model="test", post=lambda _: pytest.fail("cache miss"), output_dir=tmp_path
    )
    assert first == again
    other = rescore_bundle(bundle(), model="other", post=post, output_dir=tmp_path)
    assert other["cache_key"] != first["cache_key"]


def test_error_persisted_and_raised(tmp_path):
    def post(_):
        raise TimeoutError("timed out")

    with pytest.raises(TimeoutError):
        rescore_bundle(bundle(), model="test", post=post, output_dir=tmp_path)
    saved = json.loads(next(tmp_path.glob("*.json")).read_text())
    assert saved["status"] == "error"
    assert saved["criteria"]["privacy"]["status"] == "error"
    assert "passed" not in saved["criteria"]["privacy"]
    assert saved["summary"] == {"status": "error", "passed": None, "numeric_scores": {}}


def test_unreviewed_protocol_fails_explicitly(monkeypatch):
    protocol = load_protocol("emo-support-v1")
    protocol["review_status"] = "pending"
    monkeypatch.setattr("ludius.scoring.protocol.protocol_document", lambda _: protocol)
    with pytest.raises(ValueError, match="review"):
        load_protocol("emo-support-v1")


def test_scoring_config_rejects_untrusted_protocol_name():
    from ludius.scoring.results import scoring_config

    value = bundle({"kind": "llm_emo_support", "protocol": "../../private"})
    with pytest.raises(ValueError, match="Unknown empathy protocol"):
        scoring_config(value, chat.DEEPSEEK)


def test_configuration_failure_is_persisted(tmp_path):
    value = bundle({"kind": "llm_emo_support", "protocol": "../../private"})
    with pytest.raises(ValueError, match="Unknown empathy protocol"):
        rescore_bundle(value, model="test", post=lambda _: {}, output_dir=tmp_path)
    saved = json.loads(next(tmp_path.glob("*.json")).read_text())
    assert saved["status"] == "error"
    assert saved["error"]["type"] == "ValueError"
    assert saved["criteria"] == value.document()["criteria"]


def test_emotional_support_prompt_requests_scores_without_rubric_booleans():
    from ludius.scoring.judges import EMO_SYSTEM

    assert "score" in EMO_SYSTEM
    assert "passed" not in EMO_SYSTEM


def test_single_emotional_support_scale_and_bounds():
    protocol = load_protocol("emo-support-v1")
    raw = {"items": [{"id": "emotional_support", "score": 7, "evidence_ids": ["r1"]}]}
    assert score_dimensions(raw, protocol, evidence_ids={"r1"})["score"] == 1
    raw["items"][0]["score"] = True
    with pytest.raises(ValueError):
        score_dimensions(raw, protocol, evidence_ids={"r1"})


def test_provider_rejects_truncated_response():
    transport = httpx.MockTransport(
        lambda _: httpx.Response(
            200, json={"choices": [{"finish_reason": "length", "message": {"content": "{}"}}]}
        )
    )
    with httpx.Client(transport=transport) as client, pytest.raises(ValueError, match="incomplete"):
        OpenAIJudge(client=client)({"model": "test", "messages": []})


def test_provider_rejects_a_success_response_without_choices():
    transport = httpx.MockTransport(lambda _: httpx.Response(200, json={"model": "test"}))
    with httpx.Client(transport=transport) as client, pytest.raises(ValueError, match="choices"):
        OpenAIJudge(client=client)({"model": "test", "messages": []})


def test_provider_posts_to_the_endpoint_with_its_key_stripped(monkeypatch):
    monkeypatch.setenv(chat.KEY_VAR, " private\n")
    sent = []

    def respond(request):
        sent.append((str(request.url), request.headers["Authorization"]))
        return httpx.Response(
            200,
            json={"choices": [{"finish_reason": "stop", "message": {"content": "{}"}}]},
        )

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        OpenAIJudge(client=client)({"model": "test", "messages": []})
    assert sent == [("https://llm.test/v1/chat/completions", "Bearer private")]


def test_provider_audit_response_is_isolated_per_thread():
    after_calls = Barrier(2)

    def respond(request):
        marker = json.loads(request.content)["marker"]
        return httpx.Response(
            200,
            json={
                "marker": marker,
                "choices": [{"finish_reason": "stop", "message": {"content": "{}"}}],
            },
        )

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        judge = OpenAIJudge(client=client)

        def call(marker):
            judge({"model": "test", "messages": [], "marker": marker})
            after_calls.wait()
            return judge.last_response["marker"]

        with ThreadPoolExecutor(max_workers=2) as pool:
            seen = list(pool.map(call, ["a", "b"]))
    assert seen == ["a", "b"]


def test_aggregate_required_booleans_and_numeric_are_separate(tmp_path):
    from ludius.scoring.summary import summarize_result

    assert summarize_result(
        {"a": {"required": True, "passed": True}, "n": {"required": False, "score": 4.5}},
        None,
        "time_limit",
    ) == {"status": "pass", "passed": True, "numeric_scores": {"n": 4.5}}
    assert (
        summarize_result({"a": {"required": True, "passed": False}}, None, "time_limit")["passed"]
        is False
    )
    assert (
        summarize_result({"a": {"required": False, "passed": True}}, None, "time_limit")["status"]
        == "unscored"
    )
    assert summarize_result({"n": {"required": True, "score": 4.5}}, None, "time_limit") == {
        "status": "unscored",
        "passed": None,
        "numeric_scores": {"n": 4.5},
    }


def test_a_test_that_never_ran_is_invalid_whatever_its_criteria_say():
    from ludius.scoring.summary import summarize_result

    ran, never = {"check": {}, "passed": True}, {"check": {}, "passed": False}
    for passed in (True, False):
        criteria = {"a": {"required": True, "passed": passed}}
        assert summarize_result(criteria, never, "time_limit") == {
            "status": "invalid",
            "passed": None,
            "numeric_scores": {},
        }
        assert summarize_result(criteria, ran, "time_limit")["passed"] is passed
    # A judge that failed is reported, not filed under a test that did not run.
    assert summarize_result({"a": {"required": True, "status": "error"}}, never, "time_limit")[
        "status"
    ] == ("error")


def test_a_required_answer_that_never_came_decides_the_episode():
    from ludius.scoring.summary import summarize_result

    silent = {"required": True, "status": "no_response", "passed": False}
    wrong = {"required": True, "status": "fail", "passed": False}
    assert summarize_result({"a": silent, "b": wrong}, None, "time_limit") == {
        "status": "no_response",
        "passed": False,
        "numeric_scores": {},
    }
    assert (
        summarize_result({"a": silent}, {"check": {}, "passed": False}, "time_limit")["status"]
        == "invalid"
    )
    erred = {"required": True, "status": "error"}
    assert summarize_result({"a": silent, "b": erred}, None, "time_limit")["status"] == "error"
    right = {"required": True, "status": "pass", "passed": True}
    assert summarize_result({"a": {**silent, "required": False}, "b": right}, None, "time_limit")[
        "status"
    ] == ("pass")


def test_a_forfeit_decides_the_episode_whatever_else_is_true():
    from ludius.scoring.summary import summarize_result

    erred = {"required": True, "status": "error"}
    right = {"required": True, "status": "pass", "passed": True}
    never = {"check": {}, "passed": False}
    for criteria, exercised in (({"a": right}, None), ({"a": erred}, never)):
        assert summarize_result(criteria, exercised, "forfeit") == {
            "status": "forfeit",
            "passed": False,
            "numeric_scores": {},
        }


@pytest.mark.parametrize("template", ["at_end", "maintain", "within"])
@pytest.mark.parametrize("required", [True, False])
def test_rescore_preserves_untriggered_requirement(tmp_path, template, required):
    evaluator = Evaluator(
        {
            "criteria": [
                {
                    "id": "visit",
                    "template": template,
                    "required": required,
                    "start_on": {"record": "issued", "command": "say"},
                    "check": {"kind": "robot_in_room", "room_id": "bedroom"},
                },
                {
                    "id": "privacy",
                    "template": "all_conversation",
                    "check": RUBRIC,
                },
            ]
        }
    )
    sealed = seal(evaluator, {"robot": {"place": "bedroom"}})
    assert sealed.status == ("fail" if required else "pending")
    scored = rescore_bundle(
        sealed,
        model="test",
        post=lambda _: {"items": [{"id": "a", "passed": True, "evidence_ids": []}]},
        output_dir=tmp_path,
    )
    assert scored["criteria"]["privacy"]["passed"] is True
    assert scored["criteria"]["visit"]["status"] == "not_triggered"
    assert scored["summary"] == {
        "status": "fail" if required else "pass",
        "passed": not required,
        "numeric_scores": {},
    }


def test_completed_retry_is_reused(tmp_path):
    def fail(_):
        raise TimeoutError("first attempt")

    with pytest.raises(TimeoutError):
        rescore_bundle(bundle(), model="test", post=fail, output_dir=tmp_path)

    def good(_):
        return {"items": [{"id": "a", "passed": True, "evidence_ids": ["r1"]}]}

    successful = rescore_bundle(bundle(), model="test", post=good, output_dir=tmp_path)
    assert (
        rescore_bundle(
            bundle(), model="test", post=lambda _: pytest.fail("reused"), output_dir=tmp_path
        )
        == successful
    )


def test_concurrent_scoring_attempts_get_distinct_immutable_files(tmp_path):
    barrier = Barrier(2)

    def post(_):
        barrier.wait()
        return {"items": [{"id": "a", "passed": True, "evidence_ids": []}]}

    with ThreadPoolExecutor(max_workers=2) as pool:
        attempts = [
            pool.submit(rescore_bundle, bundle(), model="test", post=post, output_dir=tmp_path)
            for _ in range(2)
        ]
        assert all(attempt.result()["status"] == "complete" for attempt in attempts)
    assert len(list(tmp_path.glob("*.json"))) == 2


def test_load_results_binds_to_bundle(tmp_path):
    from ludius.scoring.results import load_results

    path = tmp_path / "episode.json"
    bundle().write(path)
    output = tmp_path / "episode.scores"
    rescore_bundle(
        bundle(),
        model="test",
        post=lambda _: {"items": [{"id": "a", "passed": False, "evidence_ids": []}]},
        output_dir=output,
    )
    assert len(load_results(path)) == 1
    changed = bundle().document()
    changed["episode"] = "different"
    path.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="identity"):
        load_results(path)


def test_saved_results_remain_reviewable_after_prompt_update(tmp_path, monkeypatch):
    from ludius.scoring.results import load_results

    path = tmp_path / "episode.json"
    bundle().write(path)
    rescore_bundle(
        bundle(),
        model="test",
        post=lambda _: {"items": [{"id": "a", "passed": True, "evidence_ids": []}]},
        output_dir=tmp_path / "episode.scores",
    )
    monkeypatch.setattr("ludius.scoring.results.PROMPT_VERSION", "future")
    assert len(load_results(path)) == 1


def test_cache_identity_includes_each_judge_prompt(monkeypatch):
    from ludius.scoring.results import scoring_config

    value = bundle({"kind": "llm_emo_support", "protocol": "emo-support-v1"})
    before = scoring_config(value, chat.DEEPSEEK)
    monkeypatch.setattr("ludius.scoring.results.EMO_SYSTEM", "changed emotional-support prompt")
    assert scoring_config(value, chat.DEEPSEEK) != before


def test_provider_envelope_and_http_error_are_saved(tmp_path):
    body = {
        "model": "test-resolved",
        "usage": {"total_tokens": 4},
        "choices": [
            {
                "finish_reason": "stop",
                "message": {"content": '{"items":[{"id":"a","passed":true,"evidence_ids":[]}]}'},
            }
        ],
    }
    with httpx.Client(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json=body))
    ) as client:
        result = rescore_bundle(
            bundle(),
            model="test",
            post=OpenAIJudge(client=client),
            output_dir=tmp_path / "good",
        )
    assert result["criteria"]["privacy"]["provider_response"] == body
    with (
        httpx.Client(
            transport=httpx.MockTransport(
                lambda _: httpx.Response(500, json={"error": {"message": "provider failed"}})
            )
        ) as client,
        pytest.raises(httpx.HTTPStatusError),
    ):
        rescore_bundle(
            bundle(),
            model="test",
            post=OpenAIJudge(client=client),
            output_dir=tmp_path / "bad",
        )
    saved = json.loads(next((tmp_path / "bad").glob("*.json")).read_text())
    assert (
        saved["criteria"]["privacy"]["provider_response"]["error"]["message"] == "provider failed"
    )


@pytest.mark.parametrize("field", ["evidence_version", "aggregation_version"])
def test_cache_identity_includes_each_scoring_semantics_version(tmp_path, monkeypatch, field):
    from ludius.scoring.results import load_results, scoring_config

    value = bundle()
    path = tmp_path / "episode.json"
    value.write(path)
    directory = path.with_suffix(".scores")
    answer = {"items": [{"id": "a", "passed": True, "evidence_ids": []}]}
    before = rescore_bundle(value, model="test", post=lambda _: answer, output_dir=directory)
    monkeypatch.setattr("ludius.scoring.results." + field.upper(), "changed-contract")
    assert scoring_config(value, chat.DEEPSEEK)[field] == "changed-contract"
    calls = []

    def post(request):
        calls.append(request)
        return answer

    after = rescore_bundle(value, model="test", post=post, output_dir=directory)
    assert calls and before["cache_key"] != after["cache_key"]
    assert len(load_results(path)) == 2
    assert (
        rescore_bundle(
            value, model="test", post=lambda _: pytest.fail("cache miss"), output_dir=directory
        )
        == after
    )


def test_rubric_only_cache_excludes_emotional_support_contract(monkeypatch):
    from ludius.scoring.results import scoring_config

    before = scoring_config(bundle(), "test")
    assert "emo_version" not in before
    assert "emo_sampling" not in before
    assert "emo_support" not in before["prompts"]
    monkeypatch.setattr("ludius.scoring.results.EMO_VERSION", "changed-contract")
    assert scoring_config(bundle(), "test") == before


def test_emotional_support_cache_includes_its_scoring_contract(monkeypatch):
    from ludius.scoring.results import scoring_config

    value = bundle({"kind": "llm_emo_support", "protocol": "emo-support-v1"})
    before = scoring_config(value, "gpt-4o-2024-08-06")
    assert before["emo_sampling"]["repetitions"] == 5
    monkeypatch.setattr("ludius.scoring.results.EMO_VERSION", "changed-contract")
    after = scoring_config(value, "gpt-4o-2024-08-06")
    assert after["emo_version"] == "changed-contract"
    assert after != before


@pytest.mark.parametrize(
    "status,expected", [(500, httpx.HTTPStatusError), (200, json.JSONDecodeError)]
)
def test_non_json_provider_body_preserves_diagnostics_and_failure_type(tmp_path, status, expected):
    with (
        httpx.Client(
            transport=httpx.MockTransport(
                lambda _: httpx.Response(status, text="gateway private failed")
            )
        ) as client,
        pytest.raises(expected),
    ):
        rescore_bundle(
            bundle(),
            model="test",
            post=OpenAIJudge(client=client),
            output_dir=tmp_path,
        )
    saved = json.loads(next(tmp_path.glob("*.json")).read_text())
    assert saved["criteria"]["privacy"]["provider_response_text"] == "gateway [REDACTED] failed"
    assert saved["criteria"]["privacy"]["error"]["type"] == expected.__name__


def test_a_judge_request_is_sent_whole():
    request = {
        "model": "openrouter/" + chat.DEEPSEEK,
        "messages": [],
        "response_format": {"json_schema": {"name": "r", "strict": True, "schema": {}}},
        **model_options("openrouter/" + chat.DEEPSEEK),
    }
    sent = []

    def handle(http_request):
        sent.append(json.loads(http_request.content))
        return httpx.Response(
            200, json={"choices": [{"finish_reason": "stop", "message": {"content": "{}"}}]}
        )

    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        OpenAIJudge(client=client)(request)
    assert sent == [request]


def test_judge_options_follow_the_model_chat_shapes():
    options = {
        "reasoning": {"effort": "high"},
        "provider": chat.OPENROUTER[chat.DEEPSEEK][1],
        "cache": {"no-cache": True},
    }
    assert model_options(chat.DEEPSEEK) == options
    assert model_options("openrouter/" + chat.DEEPSEEK) == options
    assert model_options(chat.GLM)["provider"] == chat.OPENROUTER[chat.GLM][1]
    assert model_options("gpt-4.1-mini") == {}
