"""The one transport and the one envelope reading, on their own.

Four callers read the envelope through `content` and two keep what `exchange`
came back with, so what each refuses and in which order is pinned here rather
than in the callers' suites.
"""

from __future__ import annotations

import json

import httpx
import pytest

from ludius import chat


def envelope(**choice) -> dict:
    return {"choices": [{"message": {"content": '{"ok": 1}'}, **choice}]}


CLOCK = [0.0]


@pytest.fixture(autouse=True)
def waits(monkeypatch) -> list:
    """The waits `exchange` sleeps on a busy gateway, recorded and added to a fake clock
    instead of slept."""
    slept, CLOCK[0] = [], 0.0

    def sleep(wait: float) -> None:
        slept.append(wait)
        CLOCK[0] += wait

    monkeypatch.setattr(chat.time, "sleep", sleep)
    monkeypatch.setattr(chat.time, "monotonic", lambda: CLOCK[0])
    return slept


@pytest.fixture(autouse=True)
def endpoint(monkeypatch) -> None:
    monkeypatch.setenv(chat.BASE_URL_VAR, "https://llm.test/api/v1/")
    monkeypatch.setenv(chat.KEY_VAR, " private\n")
    monkeypatch.delenv(chat.MODEL_PREFIX_VAR, raising=False)


# -- the reading -------------------------------------------------------------------


def test_the_message_comes_out_stripped_and_a_missing_finish_reason_is_stop() -> None:
    # The stubs the shipped runs replay say no finish_reason; the API says "stop".
    assert chat.content({"choices": [{"message": {"content": "  a cup  "}}]}) == "a cup"
    assert chat.content(envelope(finish_reason="stop")) == '{"ok": 1}'


def test_no_choices_is_no_answer() -> None:
    with pytest.raises(ValueError, match=r"no answer.*choices"):
        chat.content({"choices": []})
    with pytest.raises(ValueError, match=r"no answer.*choices"):
        chat.content({"model": "x"})


def test_a_choice_cut_short_is_incomplete() -> None:
    with pytest.raises(ValueError, match=r"incomplete.*length"):
        chat.content(envelope(finish_reason="length"))


def test_a_refusal_and_a_null_content_are_refusals_named_as_empty() -> None:
    with pytest.raises(ValueError, match=r"refused|empty"):
        chat.content({"choices": [{"message": {"content": None}}]})
    with pytest.raises(ValueError, match=r"refused|empty"):
        chat.content({"choices": [{"message": {"content": "x", "refusal": "no"}}]})


# -- the transport -----------------------------------------------------------------


def reply(status: int, body: str | dict) -> chat.Reply:
    def respond(request: httpx.Request) -> httpx.Response:
        # The base URL's trailing slash and the key's whitespace are not sent.
        assert str(request.url) == "https://llm.test/api/v1/chat/completions"
        assert request.headers["Authorization"] == "Bearer private"
        if isinstance(body, dict):
            return httpx.Response(status, json=body)
        return httpx.Response(status, text=body)

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        return chat.exchange({"model": "m", "messages": []}, client=client)


def test_a_good_answer_is_the_envelope_and_its_text() -> None:
    got = reply(200, envelope(finish_reason="stop"))
    assert got.json() == envelope(finish_reason="stop")
    assert json.loads(got.text) == got.envelope


def test_the_key_never_reaches_the_kept_text() -> None:
    got = reply(200, "gateway private failed")
    assert got.text == "gateway [REDACTED] failed"


def test_an_http_failure_reads_as_itself_even_with_a_body_that_is_not_json() -> None:
    got = reply(503, "gateway private failed")
    assert got.envelope is None and got.text == "gateway [REDACTED] failed"
    with pytest.raises(httpx.HTTPStatusError):
        got.json()


def test_an_http_failure_keeps_its_json_body_for_the_artifact() -> None:
    got = reply(429, {"error": {"message": "rate limit"}})
    assert got.envelope == {"error": {"message": "rate limit"}}
    with pytest.raises(httpx.HTTPStatusError):
        got.json()


def test_a_success_that_is_not_json_is_a_decode_error() -> None:
    with pytest.raises(json.JSONDecodeError):
        reply(200, "not json").json()


def test_a_success_that_is_json_but_not_an_envelope_is_named() -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="[1, 2]")

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        got = chat.exchange({"model": "m", "messages": []}, client=client)
    assert got.envelope is None
    with pytest.raises(ValueError, match="not an envelope"):
        got.json()


def answers(statuses: list[int], seconds: float = 0) -> tuple[chat.Reply, int]:
    """`exchange` against a gateway answering `statuses` in turn, each `seconds` after it was
    asked, and how often it was asked."""
    asked = []

    def respond(request: httpx.Request) -> httpx.Response:
        asked.append(request)
        CLOCK[0] += seconds
        return httpx.Response(statuses[len(asked) - 1], json=envelope())

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        got = chat.exchange({"model": "m", "messages": []}, client=client)
    return got, len(asked)


def test_a_busy_gateway_is_asked_again_until_it_answers(waits) -> None:
    got, asked = answers([503, 429, 502, 504, 200])
    assert got.response.status_code == 200 and got.json() == envelope()
    assert asked == 5 and waits == [2, 4, 8, 16]


def test_a_gateway_busy_past_every_wait_is_the_answer(waits) -> None:
    got, asked = answers([503] * 9)
    assert got.response.status_code == 503 and asked == 9 and waits == list(chat.WAITS_S)


def test_no_wait_ends_past_the_budget_however_slow_the_busy_answers(waits) -> None:
    # 504s a minute apart: the fifth comes at 330 s, past the 300 s budget, so it is the answer.
    got, asked = answers([504] * 9, seconds=60)
    assert got.response.status_code == 504 and asked == 5 and waits == [2, 4, 8, 16]


def test_any_other_failure_is_the_answer_at_once(waits) -> None:
    got, asked = answers([500])
    assert got.response.status_code == 500 and asked == 1 and waits == []


@pytest.mark.parametrize("var", [chat.BASE_URL_VAR, chat.KEY_VAR])
def test_without_the_endpoint_nothing_is_sent(monkeypatch, var) -> None:
    monkeypatch.setenv(var, "  ")

    def respond(request: httpx.Request) -> httpx.Response:
        pytest.fail("nothing is sent without the endpoint")

    with (
        httpx.Client(transport=httpx.MockTransport(respond)) as client,
        pytest.raises(RuntimeError, match=var),
    ):
        chat.post({"model": chat.GLM, "max_tokens": 10, "messages": []}, client=client)
    with pytest.raises(RuntimeError, match=var):
        chat.client()
    assert chat.missing() == [var]


def test_each_model_gets_its_own_shape_under_any_prefix() -> None:
    sent = []

    def respond(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return httpx.Response(200, json=envelope(finish_reason="stop"))

    gateway_glm = "openrouter/" + chat.GLM
    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        for model in (chat.GLM, chat.DEEPSEEK, gateway_glm):
            chat.post({"model": model, "max_tokens": 300, "messages": []}, client=client)
        for model in ("gpt-4.1-mini", "x" + chat.GLM, chat.GLM + "/x"):
            with pytest.raises(ValueError, match="no model"):
                chat.post({"model": model, "max_tokens": 300, "messages": []}, client=client)
    glm, deepseek, gateway = sent
    assert glm == {
        "model": chat.GLM,
        "max_tokens": chat.MIN_COMPLETION_TOKENS,
        "messages": [],
        "reasoning": {"effort": chat.REASONING_EFFORT},
        "provider": {"require_parameters": True, "quantizations": ["fp8", "bf16"]},
    }
    assert deepseek == {
        "model": chat.DEEPSEEK,
        "max_tokens": 8000,
        "messages": [],
        "reasoning": {"effort": chat.REASONING_EFFORT},
        "provider": {
            "require_parameters": True,
            "quantizations": ["fp8"],
            "ignore": ["DigitalOcean"],
        },
    }
    assert gateway == glm | {"model": gateway_glm}
    assert chat.model_id(gateway_glm) == chat.GLM and chat.model_id("glm-5.3-flash") is None


def test_the_endpoint_prefix_rides_on_the_request_only(monkeypatch) -> None:
    sent = []

    def respond(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content)["model"])
        return httpx.Response(200, json=envelope(finish_reason="stop"))

    payload = {"model": chat.GLM, "messages": []}
    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        chat.exchange(payload, client=client)
        monkeypatch.setenv(chat.MODEL_PREFIX_VAR, "openrouter/")
        chat.exchange(payload, client=client)
    assert sent == [chat.GLM, "openrouter/" + chat.GLM]
    assert payload["model"] == chat.GLM


def test_a_model_already_carrying_the_endpoint_prefix_is_refused(monkeypatch) -> None:
    monkeypatch.setenv(chat.MODEL_PREFIX_VAR, "openrouter/")
    with (
        httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(500))) as client,
        pytest.raises(ValueError, match="already starts with"),
    ):
        chat.exchange({"model": "openrouter/" + chat.GLM, "messages": []}, client=client)


def test_a_prefixed_name_is_refused_where_a_run_names_it(monkeypatch) -> None:
    monkeypatch.setenv(chat.MODEL_PREFIX_VAR, " openrouter/ ")
    assert chat.shaped_model(chat.GLM) == chat.GLM
    for check in (chat.shaped_model, chat.unprefixed):
        with pytest.raises(ValueError, match="already starts with"):
            check("openrouter/" + chat.GLM)


def test_a_prefix_not_ending_in_a_slash_is_refused(monkeypatch) -> None:
    monkeypatch.setenv(chat.MODEL_PREFIX_VAR, "openrouter")
    with pytest.raises(ValueError, match="does not end in"):
        chat.unprefixed(chat.GLM)
