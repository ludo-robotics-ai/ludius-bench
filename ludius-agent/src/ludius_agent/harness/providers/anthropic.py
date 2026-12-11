"""Anthropic Messages API provider.

This adapter speaks the same Anthropic-shaped block vocabulary used by the
runtime core, so most message/content blocks pass through unchanged.
"""

from __future__ import annotations

from typing import Any

import requests

from .base import (
    Provider,
    ProviderCompleteOptions,
    ProviderContentBlock,
    ProviderMessage,
    ProviderResponse,
    ProviderToolSchema,
)
from .types import TokenUsage

#: The shared ``tool_choice`` vocabulary in Anthropic's words.
TOOL_CHOICE = {"auto": "auto", "required": "any", "none": "none"}
VERSION = "2023-06-01"


class AnthropicProvider(Provider):
    def __init__(
        self, *, api_key: str, base_url: str, timeout: float, reasoning_effort: str | None
    ) -> None:
        # Empty sends no key header, which a gateway that takes none accepts.
        self.api_key = api_key
        #: The API root; a call POSTs to its `/messages`.
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        # "none", or no value, sends neither effort nor thinking: the model
        # answers without extended thinking. Any other value is
        # `output_config.effort`; a model that takes none refuses it.
        self.reasoning_effort = reasoning_effort

    def complete(self, opts: ProviderCompleteOptions) -> ProviderResponse:
        body: dict[str, Any] = {
            "model": opts.model,
            "system": opts.system,
            "messages": translate_messages_to_anthropic(opts.messages),
            "max_tokens": opts.max_tokens,
        }
        if opts.tools:
            body["tools"] = translate_tools_to_anthropic(opts.tools)
            # Unset is the API's own default, `auto`; sent anyway, so that
            # one call a turn is asked for whenever it is checked below.
            kind = opts.tool_choice or "auto"
            choice: dict[str, Any] = {"type": TOOL_CHOICE[kind]}
            if kind != "none":
                choice["disable_parallel_tool_use"] = not opts.parallel_tool_calls
            body["tool_choice"] = choice
        if self.reasoning_effort not in (None, "none"):
            body["output_config"] = {"effort": self.reasoning_effort}
        headers = {"anthropic-version": VERSION, "content-type": "application/json"}
        if self.api_key:
            headers["x-api-key"] = self.api_key

        r = requests.post(
            f"{self.base_url}/messages",
            headers=headers,
            json=body,
            timeout=self.timeout,
        )
        if r.status_code >= 400:
            raise RuntimeError(f"Anthropic API error {r.status_code}: {r.text[:1000]}")
        data = r.json()
        content = data.get("content", []) or []
        calls = [b for b in content if b.get("type") == "tool_use"]
        if not calls and opts.tool_choice == "required":
            raise ValueError("expected a function call, got none")
        if len(calls) > 1 and not opts.parallel_tool_calls:
            raise ValueError(f"expected at most one function call, got {len(calls)}")
        return ProviderResponse(
            content=content,
            stop_reason=map_stop_reason(data.get("stop_reason")),
            usage=map_usage(data.get("usage")),
        )


def translate_tools_to_anthropic(
    tools: list[ProviderToolSchema],
) -> list[dict[str, Any]]:
    return [
        {
            "name": t.name,
            "description": t.description,
            "input_schema": t.input_schema,
        }
        for t in tools
    ]


def translate_messages_to_anthropic(
    messages: list[ProviderMessage],
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for m in messages:
        role = m.get("role")
        content = m.get("content", "")
        if isinstance(content, str):
            blocks: list[ProviderContentBlock] = [{"type": "text", "text": content}]
        else:
            blocks = [translate_content_block(b) for b in (content or [])]
        out.append({"role": role, "content": blocks})
    return out


def translate_content_block(block: ProviderContentBlock) -> ProviderContentBlock:
    typ = block.get("type")
    # Thinking goes back as it came, signature and all: a turn after a tool
    # call must carry the thinking that made the call.
    if typ in {
        "text",
        "image",
        "document",
        "tool_use",
        "tool_result",
        "thinking",
        "redacted_thinking",
    }:
        return block
    return {"type": "text", "text": str(block)}


def map_stop_reason(reason: str | None) -> str:
    mapping = {
        "tool_use": "tool_use",
        "end_turn": "end_turn",
        "max_tokens": "max_tokens",
        "stop_sequence": "stop",
        None: "end_turn",
        "": "end_turn",
    }
    return mapping.get(reason, reason if reason else "end_turn")


def map_usage(u: dict[str, Any] | None) -> TokenUsage:
    """The response's token counts; a response without them raises."""
    if u is None:
        raise ValueError("Messages response reported no usage")
    missing = [key for key in ("input_tokens", "output_tokens") if u.get(key) is None]
    if missing:
        raise ValueError(f"Messages usage lacks {', '.join(missing)}")
    # The API sends null for a cache field when the request used no cache.
    return TokenUsage(
        input_tokens=int(u["input_tokens"]),
        output_tokens=int(u["output_tokens"]),
        cache_creation_input_tokens=u.get("cache_creation_input_tokens") or 0,
        cache_read_input_tokens=u.get("cache_read_input_tokens") or 0,
    )


__all__ = ["AnthropicProvider"]
