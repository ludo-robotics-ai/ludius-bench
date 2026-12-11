"""ProviderMessages as Responses API input items.

The OpenAI Responses API speaks in "items" (function_call, function_call_output,
reasoning) where the rest of this package speaks in messages with typed content
blocks. A turn this provider answered carries its native items whole in a
``responses_items`` block and goes back as they came; anything else is
translated. It is one provider's wire format, so it lives beside the Responses
provider that calls it.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping, Sequence
from typing import Any

from .base import error_output


def provider_to_responses(
    messages: Sequence[Mapping[str, Any]], *, replay_reasoning: bool
) -> list[dict[str, Any]]:
    """The history as Responses input items.

    `replay_reasoning=False` leaves the reasoning items out. A model whose
    reasoning is bound to the conversation that produced it rejects the whole
    request when any earlier turn has been edited since -- and a caller that
    budgets images or folds old turns away edits them by design. Dropping the
    items costs that model its own earlier reasoning text and keeps the request
    answerable; it never changes what the other turns say.
    """

    items: list[dict[str, Any]] = []
    for message in messages:
        blocks = message.get("content")
        if not isinstance(blocks, list):
            raise TypeError("persisted Responses message content must be a block list")
        raw_items = next(
            (
                block.get("responses_items")
                for block in blocks
                if isinstance(block, Mapping) and isinstance(block.get("responses_items"), list)
            ),
            None,
        )
        if raw_items is not None:
            items.extend(copy.deepcopy(raw_items))
            continue
        # A message is several items when it holds several calls or results
        # (a parallel turn), and one `message` item for whatever text and
        # images sit between them, in the order they were written.
        role = str(message["role"])
        content: list[dict[str, Any]] = []
        for block in blocks:
            block_type = block.get("type")
            if block_type in {"tool_use", "tool_result"}:
                if content:
                    items.append({"role": role, "content": content})
                    content = []
                items.append(_block_to_item(block))
            else:
                content.append(_provider_content_to_response(block, role=role))
        if content:
            items.append({"role": role, "content": content})
    if not replay_reasoning:
        # Only a turn's saved native items carry reasoning.
        return [item for item in items if item.get("type") != "reasoning"]
    return items


def _block_to_item(block: Mapping[str, Any]) -> dict[str, Any]:
    if block.get("type") == "tool_use":
        arguments = block.get("input") or "{}"
        return {
            "type": "function_call",
            "call_id": block["id"],
            "name": block["name"],
            "arguments": arguments if isinstance(arguments, str) else json.dumps(arguments),
        }
    output = block.get("content")
    if output is None:
        output = ""
    if isinstance(output, list):
        output = [_provider_content_to_response(part) for part in output]
    if block.get("is_error"):
        output = error_output(output, text_type="input_text")
    return {"type": "function_call_output", "call_id": block["tool_use_id"], "output": output}


def _provider_content_to_response(
    block: Mapping[str, Any], *, role: str = "user"
) -> dict[str, Any]:
    block = copy.deepcopy(dict(block))
    if block.get("type") == "text":
        # the Responses API types text by SPEAKER: replayed assistant text
        # must be output_text (input_text in an assistant item is a 400)
        text_type = "output_text" if role == "assistant" else "input_text"
        return {"type": text_type, "text": block.get("text", "")}
    if block.get("type") == "image":
        source = block.get("source") or {}
        if source.get("type") == "base64":
            url = f"data:{source['media_type']};base64,{source['data']}"
        elif source.get("type") == "url":
            url = source["url"]
        else:
            raise ValueError("wire history contains an unmaterialized image file")
        return {"type": "input_image", "image_url": url}
    raise ValueError(f"unsupported provider content block {block.get('type')!r}")


__all__ = ["provider_to_responses"]
