"""Responses history replay, beside the code it covers."""

from __future__ import annotations

import json

from ludius_agent.harness.providers.responses_dialect import provider_to_responses

NATIVE = [
    {"type": "reasoning", "id": "reason-1", "summary": [], "encrypted_content": "opaque"},
    {
        "type": "function_call",
        "id": "item-1",
        "call_id": "call-1",
        "name": "lookup_keypoints",
        "arguments": json.dumps({}),
    },
]
HISTORY = [
    {"role": "user", "content": [{"type": "text", "text": "hello"}]},
    {
        "role": "assistant",
        "content": [
            {
                "type": "tool_use",
                "id": "call-1",
                "name": "lookup_keypoints",
                "input": {},
                "responses_items": NATIVE,
            }
        ],
    },
    {
        "role": "user",
        "content": [
            {
                "type": "tool_result",
                "tool_use_id": "call-1",
                "content": [
                    {"type": "text", "text": "result"},
                    {
                        "type": "image",
                        "source": {"type": "base64", "media_type": "image/jpeg", "data": "dHdv"},
                    },
                ],
            }
        ],
    },
]
REST = [
    {"role": "user", "content": [{"type": "input_text", "text": "hello"}]},
    {
        "type": "function_call_output",
        "call_id": "call-1",
        "output": [
            {"type": "input_text", "text": "result"},
            {"type": "input_image", "image_url": "data:image/jpeg;base64,dHdv"},
        ],
    },
]


def test_a_turns_native_items_replay_once_with_the_rest_translated() -> None:
    assert provider_to_responses(HISTORY, replay_reasoning=True) == [REST[0], *NATIVE, REST[1]]


def test_history_without_reasoning_replay_keeps_every_other_item() -> None:
    assert provider_to_responses(HISTORY, replay_reasoning=False) == [REST[0], NATIVE[1], REST[1]]
