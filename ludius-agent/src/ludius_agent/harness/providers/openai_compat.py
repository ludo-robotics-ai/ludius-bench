"""The ``/v1/chat/completions`` transport, as a served model's endpoint speaks it
(SGLang, vLLM, or any OpenAI-compatible server).

Images go out as ``image_url`` data-URI parts. A response's ``reasoning_content``
(SGLang) or ``reasoning`` (vLLM) becomes a thinking block, and that text goes back
on the assistant turn as ``reasoning_content``, where a served template renders an
earlier turn's thinking. OpenRouter's opaque ``reasoning_details`` go back as they
came instead.

The provider produces the shared Anthropic-shaped block vocabulary.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

import requests

from .base import (
    Provider,
    ProviderCompleteOptions,
    ProviderContentBlock,
    ProviderMessage,
    ProviderResponse,
    ProviderToolSchema,
    error_output,
)
from .types import TokenUsage

_MAX_COMPLETION_TOKEN_PREFIXES = ("gpt-5", "o1", "o3", "o4")


class OpenAICompatibleProvider(Provider):
    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        timeout: float,
        request_overrides: Mapping[str, Any],
    ) -> None:
        self._api_key = api_key
        base_url = base_url.rstrip("/")
        self._url = (
            base_url if base_url.endswith("/chat/completions") else base_url + "/chat/completions"
        )
        self._timeout = timeout
        self._request_overrides = dict(request_overrides)
        self._session = requests.Session()

    def close(self) -> None:
        self._session.close()

    def _headers(self) -> dict[str, str]:
        h = {"content-type": "application/json"}
        if self._api_key:
            h["authorization"] = f"Bearer {self._api_key}"
        return h

    def complete(self, opts: ProviderCompleteOptions) -> ProviderResponse:
        resp = self._session.post(
            self._url,
            headers=self._headers(),
            data=json.dumps(self._build_body(opts)),
            timeout=(self._timeout, self._timeout),
        )
        if not resp.ok:
            raise RuntimeError(f"chat completions API {resp.status_code}: {resp.text}")
        data = resp.json()
        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError("chat completions API: response missing choices")
        choice = choices[0]
        return ProviderResponse(
            content=openai_choice_to_blocks(choice),
            stop_reason=map_stop_reason(choice.get("finish_reason")),
            usage=map_usage(data.get("usage")),
        )

    def _build_body(self, opts: ProviderCompleteOptions) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": opts.model,
            "messages": translate_messages_to_openai(opts.system, opts.messages),
        }
        token_parameter = (
            "max_completion_tokens"
            if opts.model.startswith(_MAX_COMPLETION_TOKEN_PREFIXES)
            else "max_tokens"
        )
        body[token_parameter] = opts.max_tokens
        if opts.tools:
            body["tools"] = translate_tools_to_openai(opts.tools)
        if opts.tool_choice is not None:
            body["tool_choice"] = opts.tool_choice
        if opts.tools:
            body["parallel_tool_calls"] = opts.parallel_tool_calls
        body.update(self._request_overrides)
        if not opts.tools:
            body.pop("tools", None)
            body.pop("tool_choice", None)
            body.pop("parallel_tool_calls", None)
        return body


# ─── shared translation helpers ───────────────────────────────────────────--


def map_stop_reason(reason: str | None) -> str:
    mapping = {
        "tool_calls": "tool_use",
        "stop": "end_turn",
        "length": "max_tokens",
        "content_filter": "stop",
        None: "end_turn",
        "": "end_turn",
    }
    return mapping.get(reason, reason if reason else "end_turn")


def map_usage(u: dict[str, Any] | None) -> TokenUsage:
    """The response's token counts; a response without them raises."""
    if u is None:
        raise ValueError("chat completions response reported no usage")
    missing = [key for key in ("prompt_tokens", "completion_tokens") if u.get(key) is None]
    if missing:
        raise ValueError(f"chat completions usage lacks {', '.join(missing)}")
    out = TokenUsage(
        input_tokens=int(u["prompt_tokens"]), output_tokens=int(u["completion_tokens"])
    )
    if u.get("prompt_cache_hit_tokens") is not None:
        out.cache_read_input_tokens = u["prompt_cache_hit_tokens"]
    return out


def _reasoning_text(message: dict[str, Any]) -> str | None:
    """The reasoning a complete message carries as text, or None.

    SGLang calls the field ``reasoning_content``; vLLM calls the same text ``reasoning``.
    OpenRouter also sends a ``reasoning`` string, beside ``reasoning_details``, and there the
    details are what is replayed: its string is left alone.
    """
    for key in ("reasoning_content", "reasoning"):
        text = message.get(key)
        if isinstance(text, str) and text:
            if key == "reasoning" and isinstance(message.get("reasoning_details"), list):
                return None
            return text
    return None


def openai_choice_to_blocks(choice: dict[str, Any]) -> list[ProviderContentBlock]:
    blocks: list[ProviderContentBlock] = []
    msg = choice.get("message") or {}
    reasoning = _reasoning_text(msg)
    details = msg.get("reasoning_details")
    if reasoning or isinstance(details, list):
        block: dict[str, Any] = {"type": "thinking", "thinking": reasoning or ""}
        if isinstance(details, list):
            block["reasoning_details"] = details
        blocks.append(block)
    content = msg.get("content")
    tcs = msg.get("tool_calls")
    if isinstance(content, str) and content:
        blocks.append({"type": "text", "text": content})
    if isinstance(tcs, list):
        for tc in tcs:
            fn = tc.get("function") or {}
            args = fn.get("arguments")
            parsed: dict[str, Any] = {}
            if args:
                try:
                    parsed = json.loads(args)
                except Exception:
                    parsed = {}
            blocks.append(
                {
                    "type": "tool_use",
                    "id": tc.get("id", ""),
                    "name": fn.get("name", ""),
                    "input": parsed,
                }
            )
    return blocks


def translate_tools_to_openai(tools: list[ProviderToolSchema]) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description,
                "parameters": t.input_schema,
                # Off: a schema the server enforces rejects any call it cannot
                # satisfy, where the tool's own refusal tells the model why.
                "strict": False,
            },
        }
        for t in tools
    ]


def _image_to_part(source: dict[str, Any]) -> dict[str, Any]:
    """An OpenAI ``image_url`` content part from an image source (base64 data URI or URL)."""
    if source.get("type") == "base64":
        media = source.get("media_type", "image/png")
        return {
            "type": "image_url",
            "image_url": {"url": f"data:{media};base64,{source.get('data', '')}"},
        }
    return {"type": "image_url", "image_url": {"url": source.get("url", "")}}


def translate_messages_to_openai(
    system: str, messages: list[ProviderMessage]
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if system:
        out.append({"role": "system", "content": system})
    for msg in messages:
        content = msg.get("content")
        role = msg.get("role")
        if isinstance(content, str):
            out.append({"role": role, "content": content})
            continue
        if role == "user":
            user_parts: list[dict[str, Any]] = []
            for block in content or []:
                bt = block.get("type")
                if bt == "text":
                    user_parts.append({"type": "text", "text": block.get("text", "")})
                elif bt == "image":
                    user_parts.append(_image_to_part(block.get("source", {})))
                elif bt == "document":
                    src = block.get("source", {})
                    data = src.get("data") or ""
                    user_parts.append(
                        {
                            "type": "text",
                            "text": f"[Document attached: {src.get('media_type')}, {len(data) * 3 // 4} bytes "
                            f"— extract text via Read or OCR.]",
                        }
                    )
                elif bt == "tool_result":
                    if user_parts:
                        out.append(
                            {
                                "role": "user",
                                "content": _condense_user_parts(user_parts),
                            }
                        )
                        user_parts = []
                    result = _tool_result_to_openai(block.get("content"))
                    if block.get("is_error"):
                        result = error_output(result, text_type="text")
                    out.append(
                        {
                            "role": "tool",
                            "tool_call_id": block.get("tool_use_id"),
                            "content": result,
                        }
                    )
            if user_parts:
                out.append({"role": "user", "content": _condense_user_parts(user_parts)})
            continue

        # assistant: text and tool_calls, with OpenRouter's opaque reasoning
        # details replayed for multi-turn tool use, or else the reasoning text.
        assistant_text = ""
        tool_calls: list[dict[str, Any]] = []
        reasoning_details: list[Any] = []
        reasoning_text = ""
        for block in content or []:
            bt = block.get("type")
            if bt == "text":
                assistant_text += (
                    ("\n" + block.get("text", "")) if assistant_text else block.get("text", "")
                )
            elif bt == "tool_use":
                tool_calls.append(
                    {
                        "id": block.get("id"),
                        "type": "function",
                        "function": {
                            "name": block.get("name"),
                            "arguments": json.dumps(block.get("input") or {}),
                        },
                    }
                )
            elif bt == "thinking" and isinstance(block.get("reasoning_details"), list):
                reasoning_details.extend(block["reasoning_details"])
            if bt == "thinking" and isinstance(block.get("thinking"), str):
                reasoning_text += block["thinking"]
        assistant_msg: dict[str, Any] = {"role": "assistant", "content": assistant_text}
        if tool_calls:
            assistant_msg["tool_calls"] = tool_calls
        if reasoning_details:
            assistant_msg["reasoning_details"] = reasoning_details
        elif reasoning_text:
            assistant_msg["reasoning_content"] = reasoning_text
        out.append(assistant_msg)
    return out


def _condense_user_parts(parts: list[dict[str, Any]]):
    if len(parts) == 1 and parts[0].get("type") == "text":
        return parts[0]["text"]
    return parts


def _tool_result_to_openai(content):
    if isinstance(content, str):
        return content
    parts: list[dict[str, Any]] = []
    for b in content or []:
        bt = b.get("type")
        if bt == "text":
            parts.append({"type": "text", "text": b.get("text", "")})
        elif bt == "image":
            parts.append(_image_to_part(b.get("source", {})))
        elif bt == "document":
            src = b.get("source", {})
            data = src.get("data") or ""
            parts.append(
                {
                    "type": "text",
                    "text": f"[document {src.get('media_type')} {len(data) * 3 // 4} bytes — extract text first.]",
                }
            )
    if all(p.get("type") == "text" for p in parts):
        return "\n".join(p["text"] for p in parts)
    return parts


__all__ = [
    "OpenAICompatibleProvider",
    "map_stop_reason",
    "map_usage",
    "openai_choice_to_blocks",
    "translate_messages_to_openai",
    "translate_tools_to_openai",
]
