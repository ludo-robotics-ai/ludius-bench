"""Provider abstraction — the provider interface and shared message/block shapes.

Message format follows Anthropic's Messages API shape (closer to Claude than to
OpenAI). The OpenAI-style conversion is pushed down into per-provider adapters
(see openai_compat.py) so a caller stays provider-agnostic.

Wire-shaped objects are plain dicts:

  ProviderContentBlock — one of:
    {"type": "text", "text": str}
    {"type": "thinking", "thinking": str, "signature"?: str}
    {"type": "redacted_thinking", "data": str}
    {"type": "tool_use", "id": str, "name": str, "input": dict}
    {"type": "tool_result", "tool_use_id": str,
        "content": str | list[ToolResultBlock], "is_error"?: bool}
    {"type": "image", "source": {"type": "base64", "media_type": str, "data": str}
                               | {"type": "url", "url": str}}
    {"type": "document", "source": {"type": "base64", "media_type": str, "data": str}}

  ToolResultBlock, one of:
    {"type": "text", "text": str}
    {"type": "image", "source": {"type": "base64", "media_type": str, "data": str}}
    {"type": "image", "source": {"type": "url", "url": str}}
    {"type": "document", "source": {"type": "base64",
        "media_type": "application/pdf", "data": str}}

  ProviderMessage — {"role": "user"|"assistant", "content": str | list[block]}
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from .types import TokenUsage

ProviderContentBlock = dict[str, Any]
ProviderMessage = dict[str, Any]
ToolResultBlock = dict[str, Any]


@dataclass
class ProviderToolSchema:
    name: str
    description: str
    # {"type": "object", "properties": {...}, "required"?: [...]}
    input_schema: dict[str, Any]


@dataclass
class ProviderCompleteOptions:
    model: str
    messages: list[ProviderMessage]
    system: str
    tools: list[ProviderToolSchema] | None = None
    tool_choice: str | None = None
    max_tokens: int | None = None
    # Whether one turn may carry several tool calls. Off, a transport that
    # returns two raises; on, every call comes back in order. A turn with no
    # call is a text turn unless ``tool_choice`` is ``"required"``.
    parallel_tool_calls: bool = False


@dataclass
class ProviderResponse:
    content: list[ProviderContentBlock]
    stop_reason: str
    usage: TokenUsage


def error_output(output: Any, *, text_type: str) -> Any:
    """An erroring tool result on a wire with no error flag: the text says so.

    The OpenAI wires carry a tool's output as plain content; the ``is_error``
    flag of the shared shape has no slot there, so the convention every agent
    stack uses instead is the prefix. ``text_type`` names the dialect's text
    part (``input_text`` on Responses, ``text`` on chat completions) for the
    result that carried no text to prefix.
    """
    if isinstance(output, str):
        return f"Error: {output}"
    for index, part in enumerate(output):
        if part.get("type") == text_type:
            prefixed = {**part, "text": f"Error: {part['text']}"}
            return [*output[:index], prefixed, *output[index + 1 :]]
    return [{"type": text_type, "text": "Error:"}, *output]


class Provider(ABC):
    """Synchronous provider interface: one turn in the shared Anthropic-shaped vocabulary."""

    @abstractmethod
    def complete(self, opts: ProviderCompleteOptions) -> ProviderResponse: ...

    def close(self) -> None:
        """Release provider-owned transports; stateless providers need no work."""

        return None


__all__ = [
    "Provider",
    "ProviderCompleteOptions",
    "ProviderContentBlock",
    "ProviderMessage",
    "ProviderResponse",
    "ProviderToolSchema",
    "ToolResultBlock",
]
