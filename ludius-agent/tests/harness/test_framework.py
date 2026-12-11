"""The chat-completions transport: image translation, request bodies and
response parsing. No network."""

from __future__ import annotations

from ludius_agent.harness.providers.base import ProviderCompleteOptions, ProviderToolSchema
from ludius_agent.harness.providers.openai_compat import (
    OpenAICompatibleProvider,
    openai_choice_to_blocks,
    translate_messages_to_openai,
)


def chat(**overrides):
    return OpenAICompatibleProvider(
        api_key="", base_url="http://local/v1", timeout=30, request_overrides=overrides
    )


def _img_block():
    return {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/png", "data": "QUJD"},
    }


def test_images_are_sent_as_image_url():
    msgs = [
        {
            "role": "user",
            "content": [{"type": "text", "text": "see this"}, _img_block()],
        }
    ]
    out = translate_messages_to_openai("", msgs)
    parts = out[0]["content"]
    img = [p for p in parts if p["type"] == "image_url"]
    assert len(img) == 1
    assert img[0]["image_url"]["url"].startswith("data:image/png;base64,QUJD")


def test_tool_result_image_is_an_image_url():
    msgs = [
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "t1",
                    "content": [{"type": "text", "text": "rendered"}, _img_block()],
                },
            ],
        }
    ]
    out = translate_messages_to_openai("", msgs)
    tool_msg = out[0]
    assert tool_msg["role"] == "tool"
    # mixed text+image → array form preserved with a real image_url
    assert any(p["type"] == "image_url" for p in tool_msg["content"])


def test_visible_text_precedes_native_tool_calls():
    choice = {
        "message": {
            "role": "assistant",
            "content": "Reason: inspect the scene first.",
            "tool_calls": [
                {
                    "id": "call_0",
                    "type": "function",
                    "function": {"name": "observe", "arguments": "{}"},
                }
            ],
        }
    }
    blocks = openai_choice_to_blocks(choice)
    assert blocks == [
        {"type": "text", "text": "Reason: inspect the scene first."},
        {"type": "tool_use", "id": "call_0", "name": "observe", "input": {}},
    ]


def test_openai_reasoning_models_use_max_completion_tokens():
    provider = chat()
    opts = ProviderCompleteOptions(
        model="gpt-5.6-sol",
        messages=[{"role": "user", "content": "look"}],
        system="",
        max_tokens=2048,
        tools=[ProviderToolSchema("look", "look", {"type": "object"})],
        tool_choice="required",
    )

    body = provider._build_body(opts)

    assert body["max_completion_tokens"] == 2048
    assert body["tool_choice"] == "required"
    assert "max_tokens" not in body


def test_openai_compatible_provider_reuses_and_closes_session(monkeypatch):
    sessions = []

    class FakeResponse:
        ok = True
        status_code = 200
        text = ""

        def json(self):
            return {
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1},
            }

    class FakeSession:
        def __init__(self):
            self.posts = 0
            self.closed = False
            sessions.append(self)

        def post(self, *args, **kwargs):
            self.posts += 1
            return FakeResponse()

        def close(self):
            self.closed = True

    monkeypatch.setattr(
        "ludius_agent.harness.providers.openai_compat.requests.Session", FakeSession
    )
    opts = ProviderCompleteOptions(model="fake", messages=[], system="")

    provider = chat()
    provider.complete(opts)
    provider.complete(opts)
    assert not sessions[0].closed
    provider.close()

    assert len(sessions) == 1
    assert sessions[0].posts == 2
    assert sessions[0].closed


def test_openai_compatible_request_overrides_enable_native_thinking():
    provider = chat(chat_template_kwargs={"enable_thinking": True})
    opts = ProviderCompleteOptions(model="qwen", messages=[], system="")

    body = provider._build_body(opts)

    assert body["chat_template_kwargs"] == {"enable_thinking": True}


def test_openai_compatible_drops_tool_overrides_without_tools():
    provider = chat(parallel_tool_calls=False, tool_choice="required")
    opts = ProviderCompleteOptions(model="gpt-5.6-terra", messages=[], system="")

    body = provider._build_body(opts)

    assert "parallel_tool_calls" not in body
    assert "tool_choice" not in body


def test_vllm_reasoning_field_is_read_as_the_thinking_text():
    blocks = openai_choice_to_blocks(
        {
            "message": {"reasoning": "inspect the left view", "content": "ok"},
            "finish_reason": "stop",
        }
    )
    assert blocks[0] == {"type": "thinking", "thinking": "inspect the left view"}


def test_openrouter_reasoning_string_beside_details_is_left_alone():
    details = [{"type": "reasoning.encrypted", "data": "opaque-token"}]
    blocks = openai_choice_to_blocks(
        {
            "message": {
                "reasoning": "summary",
                "reasoning_details": details,
                "content": "ok",
            },
            "finish_reason": "stop",
        }
    )
    assert blocks[0]["thinking"] == "" and blocks[0]["reasoning_details"] == details


def test_openrouter_reasoning_details_are_replayed_with_tool_history():
    details = [{"type": "reasoning.encrypted", "data": "opaque-token"}]
    blocks = openai_choice_to_blocks(
        {
            "message": {
                "reasoning_content": "private thought",
                "reasoning_details": details,
                "tool_calls": [
                    {
                        "id": "call-1",
                        "function": {"name": "look", "arguments": "{}"},
                    }
                ],
            },
            "finish_reason": "tool_calls",
        }
    )
    messages = [{"role": "assistant", "content": blocks}]

    wire = translate_messages_to_openai("system", messages)

    assistant = wire[-1]
    assert assistant["reasoning_details"] == details
    assert "reasoning_content" not in assistant


def test_served_reasoning_content_is_replayed():
    messages = [
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "inspect the left view"},
                {"type": "tool_use", "id": "call-1", "name": "look", "input": {}},
            ],
        },
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "call-1", "content": "done"}],
        },
    ]
    opts = ProviderCompleteOptions(model="qwen", messages=messages, system="system")

    body = chat()._build_body(opts)

    assert body["messages"][1]["reasoning_content"] == "inspect the left view"


def test_tool_translation_sends_strict_off():
    from ludius_agent.harness.providers.openai_compat import translate_tools_to_openai

    (tool,) = translate_tools_to_openai([ProviderToolSchema("wait", "end", {"type": "object"})])
    assert tool["function"]["strict"] is False
