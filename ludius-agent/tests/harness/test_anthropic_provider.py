"""The Anthropic Messages transport speaks the shared turn options in its own words."""

from __future__ import annotations

from typing import Any

import pytest

from ludius_agent.harness.providers import anthropic
from ludius_agent.harness.providers.anthropic import AnthropicProvider
from ludius_agent.harness.providers.base import ProviderCompleteOptions, ProviderToolSchema

TOOL = ProviderToolSchema("say", "Say it.", {"type": "object", "properties": {}})
CALL = {"type": "tool_use", "id": "toolu_1", "name": "say", "input": {}}


class Reply:
    status_code = 200

    def __init__(self, content: list[dict[str, Any]]) -> None:
        self._content = content

    def json(self) -> dict[str, Any]:
        return {
            "content": self._content,
            "stop_reason": "tool_use",
            "usage": {"input_tokens": 1, "output_tokens": 1},
        }


@pytest.fixture
def sent(monkeypatch):
    bodies: list[dict[str, Any]] = []
    replies: list[list[dict[str, Any]]] = []

    def post(url, *, headers, json, timeout):
        bodies.append({**json, "url": url, "headers": headers})
        return Reply(replies.pop(0))

    monkeypatch.setattr(anthropic.requests, "post", post)
    return bodies, replies


def provider(**changes):
    settings = dict(
        api_key="k", base_url="https://api.anthropic.com/v1", timeout=30, reasoning_effort=None
    )
    return AnthropicProvider(**(settings | changes))


def complete(provider, **changes):
    opts = dict(model="claude-test", messages=[], system="", tools=[TOOL], max_tokens=10)
    return provider.complete(ProviderCompleteOptions(**(opts | changes)))


@pytest.mark.parametrize(
    ("choice", "parallel", "wire"),
    [
        ("auto", True, {"type": "auto", "disable_parallel_tool_use": False}),
        ("required", False, {"type": "any", "disable_parallel_tool_use": True}),
        ("none", False, {"type": "none"}),
        (None, False, {"type": "auto", "disable_parallel_tool_use": True}),
    ],
)
def test_tool_choice_and_parallel_calls_reach_the_wire(sent, choice, parallel, wire):
    bodies, replies = sent
    replies.append([CALL] if choice == "required" else [])
    complete(provider(), tool_choice=choice, parallel_tool_calls=parallel)
    assert bodies[0]["tool_choice"] == wire


@pytest.mark.parametrize(
    ("root", "url"),
    [
        ("https://api.anthropic.com/v1", "https://api.anthropic.com/v1/messages"),
        ("https://gateway.test/v1/", "https://gateway.test/v1/messages"),
    ],
)
def test_the_base_url_is_the_api_root(sent, root, url):
    bodies, replies = sent
    replies.append([])
    complete(provider(base_url=root))
    assert bodies[0]["url"] == url


def test_a_call_without_tools_sends_no_tool_choice(sent):
    bodies, replies = sent
    replies.append([])
    complete(provider(), tools=None, tool_choice="auto")
    assert "tools" not in bodies[0] and "tool_choice" not in bodies[0]


@pytest.mark.parametrize(
    ("effort", "wire"), [(None, None), ("none", None), ("low", {"effort": "low"})]
)
def test_an_effort_other_than_none_is_output_config(sent, effort, wire):
    bodies, replies = sent
    replies.append([])
    complete(provider(reasoning_effort=effort))
    assert bodies[0].get("output_config") == wire
    assert "thinking" not in bodies[0]


def test_a_turn_breaking_its_call_count_raises(sent):
    _, replies = sent
    replies.extend([[CALL, {**CALL, "id": "toolu_2"}], []])
    one = provider()
    with pytest.raises(ValueError, match="at most one"):
        complete(one, tool_choice="auto", parallel_tool_calls=False)
    with pytest.raises(ValueError, match="expected a function call"):
        complete(one, tool_choice="required")


def test_thinking_goes_back_as_it_came(sent):
    bodies, replies = sent
    replies.append([])
    thought = {"type": "thinking", "thinking": "Wave first.", "signature": "sig"}
    complete(
        provider(),
        messages=[
            {"role": "user", "content": [{"type": "text", "text": "hi"}]},
            {"role": "assistant", "content": [thought, CALL]},
        ],
    )
    assert bodies[0]["messages"][1]["content"] == [thought, CALL]


def test_an_empty_key_sends_no_key_and_reads_no_environment(sent, monkeypatch):
    bodies, replies = sent
    monkeypatch.setenv("ANTHROPIC_API_KEY", "ambient")
    replies.extend([[], []])
    complete(provider(api_key=""))
    complete(provider())
    assert "x-api-key" not in bodies[0]["headers"]
    assert bodies[1]["headers"]["x-api-key"] == "k"


def test_a_response_without_usage_raises():
    from ludius_agent.harness.providers.anthropic import map_usage
    from ludius_agent.harness.providers.openai_compat import map_usage as chat_usage

    with pytest.raises(ValueError, match="no usage"):
        map_usage(None)
    with pytest.raises(ValueError, match="no usage"):
        chat_usage(None)


def test_partial_usage_names_the_missing_field():
    from ludius_agent.harness.providers.anthropic import map_usage
    from ludius_agent.harness.providers.openai_compat import map_usage as chat_usage

    with pytest.raises(ValueError, match="lacks output_tokens"):
        map_usage({"input_tokens": 1})
    with pytest.raises(ValueError, match="lacks prompt_tokens"):
        chat_usage({"completion_tokens": 1})
