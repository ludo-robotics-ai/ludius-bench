"""OpenAI Responses transport behind the shared one-turn Provider seam."""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping
from typing import Any

from openai import OpenAI

from .base import Provider, ProviderCompleteOptions, ProviderResponse
from .responses_dialect import provider_to_responses
from .types import TokenUsage


def _item_dict(item: Any) -> dict[str, Any]:
    if isinstance(item, Mapping):
        return copy.deepcopy(dict(item))
    model_dump = getattr(item, "model_dump", None)
    if not callable(model_dump):
        raise TypeError(f"unsupported Responses API output item {type(item).__name__}")
    return model_dump(mode="json", exclude_none=True)


def _usage(value: Any) -> TokenUsage:
    """The response's token counts; a response without them raises."""
    if value is None:
        raise ValueError("Responses operation reported no usage")
    payload = value if isinstance(value, Mapping) else _item_dict(value)
    cached = (payload.get("input_tokens_details") or {}).get("cached_tokens")
    if cached is None:
        raise ValueError("Responses usage lacks input_tokens_details.cached_tokens")
    return TokenUsage(
        input_tokens=int(payload["input_tokens"]),
        output_tokens=int(payload["output_tokens"]),
        cache_read_input_tokens=int(cached),
    )


def _call_fields(call: Mapping[str, Any]) -> dict[str, Any]:
    raw_arguments = call.get("arguments") or "{}"
    arguments = json.loads(raw_arguments) if isinstance(raw_arguments, str) else raw_arguments
    if not isinstance(arguments, dict):
        raise ValueError(f"tool arguments for {call.get('name')!r} are not an object")
    call_id = call.get("call_id")
    name = call.get("name")
    if not isinstance(call_id, str) or not call_id:
        raise ValueError("Responses function call has no call_id")
    if not isinstance(name, str) or not name:
        raise ValueError("Responses function call has no name")
    return {"id": call_id, "name": name, "input": arguments}


def responses_client(*, api_key: str, base_url: str, timeout: float) -> OpenAI:
    """The SDK client, with no retries: an operation has one deadline."""
    return OpenAI(base_url=base_url, api_key=api_key, timeout=timeout, max_retries=0)


class OpenAIResponsesProvider(Provider):
    """Translate canonical ProviderMessages to native Responses input items."""

    def __init__(self, client: Any, *, reasoning_effort: str, replay_reasoning: bool) -> None:
        self.client = client
        self.reasoning_effort = reasoning_effort
        # Whether a turn's reasoning items go back with the history; see
        # `provider_to_responses`.
        self.replay_reasoning = replay_reasoning

    def complete(self, opts: ProviderCompleteOptions) -> ProviderResponse:
        tools = [
            {
                "type": "function",
                "name": schema.name,
                "description": schema.description,
                "parameters": copy.deepcopy(schema.input_schema),
                # Off: a schema the server enforces rejects any call it cannot
                # satisfy, where the tool's own refusal tells the model why.
                "strict": False,
            }
            for schema in (opts.tools or [])
        ]
        limits = {} if opts.max_tokens is None else {"max_output_tokens": opts.max_tokens}
        response = self.client.responses.create(
            model=opts.model,
            instructions=opts.system,
            reasoning={"effort": self.reasoning_effort},
            input=provider_to_responses(opts.messages, replay_reasoning=self.replay_reasoning),
            tools=tools,
            tool_choice=opts.tool_choice,
            parallel_tool_calls=opts.parallel_tool_calls,
            **limits,
        )
        if response.status != "completed":
            raise ValueError(f"Responses operation did not complete: {response.status}")
        output_items = [_item_dict(item) for item in response.output]
        calls = [item for item in output_items if item.get("type") == "function_call"]
        if not calls and opts.tool_choice == "required":
            raise ValueError("expected a function call, got none")
        if len(calls) > 1 and not opts.parallel_tool_calls:
            raise ValueError(f"expected at most one function call, got {len(calls)}")
        content: list[dict[str, Any]] = []
        response_text = str(getattr(response, "output_text", "") or "").strip()
        if response_text:
            content.append({"type": "text", "text": response_text})
        fields = [_call_fields(call) for call in calls]
        if len({f["id"] for f in fields}) != len(fields):
            raise ValueError("Responses function calls repeat a call_id")
        content.extend({"type": "tool_use", **f} for f in fields)
        if not content:
            # A turn with neither text nor a call -- the model reasoned and
            # chose to do nothing -- is an empty text turn: a legitimate
            # answer under tool_choice auto, kept as a block so the turn's
            # native items still have a carrier and the history stays whole.
            content.append({"type": "text", "text": ""})
        # The turn's native items -- reasoning included -- ride one block so
        # the history replays them exactly once: the first call, as they
        # always have, or the text when the turn made none.
        carrier = next((b for b in content if b["type"] == "tool_use"), content[0])
        carrier["responses_items"] = output_items
        return ProviderResponse(
            content=content,
            stop_reason="tool_use" if calls else "end_turn",
            usage=_usage(getattr(response, "usage", None)),
        )

    def close(self) -> None:
        close = getattr(self.client, "close", None)
        if callable(close):
            close()


__all__ = ["OpenAIResponsesProvider", "responses_client"]
