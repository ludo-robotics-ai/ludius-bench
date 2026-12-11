"""The caller decides how many tool calls a turn may carry. Unless it allows
more, a turn carries one call (the Responses transport raises on more); the
tests are the contract a caller gets when it says otherwise."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest

from ludius_agent.harness.providers.base import ProviderCompleteOptions, ProviderToolSchema
from ludius_agent.harness.providers.openai_compat import (
    OpenAICompatibleProvider,
    translate_messages_to_openai,
)
from ludius_agent.harness.providers.openai_responses import OpenAIResponsesProvider
from ludius_agent.harness.providers.responses_dialect import provider_to_responses

_TOOL = ProviderToolSchema(
    "say",
    "say",
    {
        "type": "object",
        "properties": {"text": {"type": "string"}},
        "required": ["text"],
    },
)


def _call(call_id: str, text: str) -> dict[str, Any]:
    return {
        "type": "function_call",
        "call_id": call_id,
        "name": "say",
        "arguments": json.dumps({"text": text}),
    }


class _Responses:
    """The slice of the OpenAI SDK the provider touches."""

    def __init__(self, output: list[dict[str, Any]], text: str = "") -> None:
        self.output = output
        self.text = text
        self.kwargs: dict[str, Any] = {}
        self.responses = SimpleNamespace(create=self._create)

    def _create(self, **kwargs: Any) -> SimpleNamespace:
        self.kwargs = kwargs
        return SimpleNamespace(
            status="completed",
            output=self.output,
            output_text=self.text,
            usage={
                "input_tokens": 9,
                "input_tokens_details": {"cached_tokens": 4},
                "output_tokens": 2,
            },
        )


def _opts(*, tool_choice: str | None, parallel: bool) -> ProviderCompleteOptions:
    return ProviderCompleteOptions(
        model="gpt-5.1",
        messages=[{"role": "user", "content": [{"type": "text", "text": "hi"}]}],
        system="",
        tools=[_TOOL],
        tool_choice=tool_choice,
        parallel_tool_calls=parallel,
    )


# ── Responses transport ─────────────────────────────────────────────────────


def test_responses_forwards_the_callers_parallel_choice() -> None:
    client = _Responses([_call("c1", "a")])
    OpenAIResponsesProvider(client, reasoning_effort="high", replay_reasoning=True).complete(
        _opts(tool_choice="auto", parallel=True)
    )
    assert client.kwargs["parallel_tool_calls"] is True
    assert client.kwargs["tool_choice"] == "auto"


def test_responses_returns_every_call_in_order_when_parallel() -> None:
    reasoning = {"type": "reasoning", "id": "r1", "summary": []}
    client = _Responses([reasoning, _call("c1", "a"), _call("c2", "b")], text="Both.")
    response = OpenAIResponsesProvider(
        client, reasoning_effort="high", replay_reasoning=True
    ).complete(_opts(tool_choice="auto", parallel=True))
    calls = [block for block in response.content if block["type"] == "tool_use"]
    assert [(c["id"], c["input"]["text"]) for c in calls] == [("c1", "a"), ("c2", "b")]
    # The native items ride exactly one block, so a replay sends them once.
    assert calls[0]["responses_items"] == [
        reasoning,
        _call("c1", "a"),
        _call("c2", "b"),
    ]
    assert "responses_items" not in calls[1]
    assert response.content[0] == {"type": "text", "text": "Both."}
    assert response.stop_reason == "tool_use"


def test_responses_refuses_calls_that_share_an_id() -> None:
    client = _Responses([_call("c1", "a"), _call("c1", "b")])
    with pytest.raises(ValueError, match="repeat a call_id"):
        OpenAIResponsesProvider(client, reasoning_effort="high", replay_reasoning=True).complete(
            _opts(tool_choice="auto", parallel=True)
        )


def test_responses_refuses_a_second_call_the_caller_did_not_allow() -> None:
    client = _Responses([_call("c1", "a"), _call("c2", "b")])
    with pytest.raises(ValueError, match="at most one function call, got 2"):
        OpenAIResponsesProvider(client, reasoning_effort="high", replay_reasoning=True).complete(
            _opts(tool_choice="required", parallel=False)
        )


def test_responses_no_call_is_a_text_turn_under_auto() -> None:
    items = [
        {"type": "reasoning", "id": "r1", "summary": []},
        {"type": "message", "id": "m1"},
    ]
    client = _Responses(items, text="Waiting for her reply.")
    response = OpenAIResponsesProvider(
        client, reasoning_effort="high", replay_reasoning=True
    ).complete(_opts(tool_choice="auto", parallel=True))
    assert response.content == [
        {"type": "text", "text": "Waiting for her reply.", "responses_items": items}
    ]
    assert response.stop_reason == "end_turn"


def test_responses_nothing_at_all_is_an_empty_text_turn() -> None:
    # Reasoning and then nothing: the model chose to do nothing. Under auto
    # that is an answer, and its native items still ride the (empty) text.
    items = [{"type": "reasoning", "id": "r1", "summary": []}]
    client = _Responses(items, text="")
    response = OpenAIResponsesProvider(
        client, reasoning_effort="high", replay_reasoning=True
    ).complete(_opts(tool_choice="auto", parallel=True))
    assert response.content == [{"type": "text", "text": "", "responses_items": items}]
    assert response.stop_reason == "end_turn"
    assert (
        provider_to_responses(
            [{"role": "assistant", "content": response.content}], replay_reasoning=True
        )
        == items
    )


def test_responses_no_call_under_required_is_the_transports_fault() -> None:
    client = _Responses([], text="I would rather not.")
    with pytest.raises(ValueError, match="expected a function call, got none"):
        OpenAIResponsesProvider(client, reasoning_effort="high", replay_reasoning=True).complete(
            _opts(tool_choice="required", parallel=False)
        )


# ── Responses history ───────────────────────────────────────────────────────


def test_a_parallel_turn_replays_as_one_item_per_block() -> None:
    history = [
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "Two things."},
                {"type": "tool_use", "id": "c1", "name": "say", "input": {"text": "a"}},
                {"type": "tool_use", "id": "c2", "name": "say", "input": {"text": "b"}},
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "c1", "content": "started"},
                {
                    "type": "tool_result",
                    "tool_use_id": "c2",
                    "content": "busy",
                    "is_error": True,
                },
                {"type": "text", "text": "Oh — hello."},
                {"type": "image", "source": {"type": "url", "url": "http://x/v.png"}},
            ],
        },
    ]
    items = provider_to_responses(history, replay_reasoning=True)
    assert [item.get("type", item.get("role")) for item in items] == [
        "assistant",
        "function_call",
        "function_call",
        "function_call_output",
        "function_call_output",
        "user",
    ]
    assert items[0]["content"] == [{"type": "output_text", "text": "Two things."}]
    # Arguments are the JSON string the API wants, not the dict the block holds.
    assert items[1]["arguments"] == '{"text": "a"}'
    assert items[4]["output"] == "Error: busy"
    assert items[5]["content"][0] == {"type": "input_text", "text": "Oh — hello."}


def test_an_error_result_with_no_content_is_the_prefix_alone() -> None:
    history = [
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "c1",
                    "is_error": True,
                    "content": None,
                }
            ],
        }
    ]
    (item,) = provider_to_responses(history, replay_reasoning=True)
    assert item["output"] == "Error: "


def test_an_error_result_with_parts_prefixes_its_first_text() -> None:
    history = [
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "c1",
                    "is_error": True,
                    "content": [
                        {
                            "type": "image",
                            "source": {"type": "url", "url": "http://x/v.png"},
                        },
                        {"type": "text", "text": "no room"},
                    ],
                }
            ],
        }
    ]
    (item,) = provider_to_responses(history, replay_reasoning=True)
    assert item["output"][1] == {"type": "input_text", "text": "Error: no room"}


# ── chat-completions transport ──────────────────────────────────────────────


def chat(**overrides: Any) -> OpenAICompatibleProvider:
    return OpenAICompatibleProvider(
        api_key="", base_url="http://local/v1", timeout=30, request_overrides=overrides
    )


@pytest.mark.parametrize("parallel", [True, False])
def test_chat_body_carries_the_callers_parallel_choice(parallel: bool) -> None:
    provider = chat()
    body = provider._build_body(_opts(tool_choice="auto", parallel=parallel))
    assert body["parallel_tool_calls"] is parallel


def test_chat_body_has_no_parallel_field_without_tools() -> None:
    provider = chat()
    opts = ProviderCompleteOptions(model="qwen", messages=[], system="", parallel_tool_calls=True)
    assert "parallel_tool_calls" not in provider._build_body(opts)


def test_chat_request_overrides_still_win() -> None:
    provider = chat(parallel_tool_calls=False)
    body = provider._build_body(_opts(tool_choice="auto", parallel=True))
    assert body["parallel_tool_calls"] is False


def test_chat_error_result_is_prefixed_in_the_tool_message() -> None:
    out = translate_messages_to_openai(
        "",
        [
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "c1",
                        "content": "busy",
                        "is_error": True,
                    }
                ],
            }
        ],
    )
    assert out == [{"role": "tool", "tool_call_id": "c1", "content": "Error: busy"}]


def test_chat_error_result_with_only_an_image_gets_a_chat_text_part() -> None:
    out = translate_messages_to_openai(
        "",
        [
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "c1",
                        "is_error": True,
                        "content": [
                            {
                                "type": "image",
                                "source": {"type": "url", "url": "http://x/v.png"},
                            }
                        ],
                    }
                ],
            }
        ],
    )
    parts = out[0]["content"]
    assert parts[0] == {"type": "text", "text": "Error:"}
    assert parts[1]["type"] == "image_url"


# ── model families ──────────────────────────────────────────────────────────


def test_gpt5_on_chat_gets_no_effort_the_caller_did_not_set() -> None:
    plain = chat()._build_body(_opts(tool_choice="required", parallel=False))
    assert "reasoning_effort" not in plain
    loud = chat(reasoning_effort="high")._build_body(_opts(tool_choice="auto", parallel=True))
    assert loud["reasoning_effort"] == "high"
