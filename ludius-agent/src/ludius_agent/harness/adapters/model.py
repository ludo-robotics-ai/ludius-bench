"""Explicit model configuration and one bounded provider operation."""

from __future__ import annotations

import base64
import json
import math
import mimetypes
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

from ..providers.anthropic import AnthropicProvider
from ..providers.base import Provider, ProviderCompleteOptions, ProviderToolSchema
from ..providers.openai_compat import OpenAICompatibleProvider
from ..providers.openai_responses import OpenAIResponsesProvider, responses_client
from ..record import Line, Text
from .owned import run_owned


@dataclass(frozen=True)
class Model:
    """Assembly chooses actor and auxiliary models independently.

    Context is declared by assembly; providers do not report the model window.
    A client exists only inside each operation's owned worker. No key lookup,
    model inference, retry or alternate backend occurs here.
    """

    provider: str
    name: str
    context: int
    max_tokens: int
    reasoning_effort: str
    parallel_tool_calls: bool
    tool_choice: str
    api_key: str = field(repr=False)
    base_url: str
    operation_timeout: float = 600

    def __post_init__(self):
        if self.provider not in PROVIDERS:
            raise ValueError(f"only the registered transports are supported: {sorted(PROVIDERS)}")
        # The key may be empty: a local OpenAI-compatible server takes none.
        if not self.name.strip() or not self.reasoning_effort.strip():
            raise ValueError("model and reasoning effort must be explicit")
        if type(self.context) is not int or type(self.max_tokens) is not int:
            raise ValueError("token limits must be integers")
        if not 0 < self.max_tokens < self.context:
            raise ValueError("output tokens must be positive and smaller than the context")
        if (
            type(self.operation_timeout) not in (int, float)
            or not math.isfinite(self.operation_timeout)
            or self.operation_timeout <= 0
        ):
            raise ValueError("operation timeout must be finite and positive")
        if type(self.parallel_tool_calls) is not bool:
            raise ValueError("parallel_tool_calls must be boolean")
        if self.reasoning_effort not in {"none", "minimal", "low", "medium", "high", "xhigh"}:
            raise ValueError("unsupported reasoning effort")
        url = urlsplit(self.base_url)
        if (
            url.scheme not in {"http", "https"}
            or not url.hostname
            or url.username
            or url.password
            or url.query
            or url.fragment
        ):
            raise ValueError("base URL must be HTTP(S) without credentials, query or fragment")
        if self.tool_choice not in {"auto", "required", "none"}:
            raise ValueError("unsupported tool choice")

    @property
    def resolved_config(self) -> dict:
        values = asdict(self)
        del values["api_key"]
        return values | {"sdk_max_retries": 0}

    def ratio(self, input_tokens: int) -> float:
        return input_tokens / self.context


async def ask(
    model: Model, *, messages: list[dict], system: str, deadline: float, tools: tuple = ()
) -> dict:
    """Materialize images and ask in the same bounded, owned operation."""
    return await run_owned(
        "ludius_agent.harness.adapters.model:complete",
        {
            "model": asdict(model),
            "messages": messages,
            "system": system,
            "tools": [asdict(tool) for tool in tools],
        },
        deadline=deadline,
    )


def _materialize(block: dict) -> dict:
    if block.get("type") == "image_file":
        path = Path(block["path"])
        media, _ = mimetypes.guess_type(path.name)
        if media not in {"image/png", "image/jpeg", "image/webp", "image/gif"}:
            raise ValueError("unsupported image media type")
        return {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": media,
                "data": base64.b64encode(path.read_bytes()).decode("ascii"),
            },
        }
    if block.get("type") == "tool_result":
        return {**block, "content": [_materialize(part) for part in block["content"]]}
    return block


def complete(payload: dict) -> dict:
    """Child-only provider lifecycle. The result crosses IPC after close."""
    model = Model(**payload["model"])
    messages = [
        {**message, "content": [_materialize(block) for block in message["content"]]}
        for message in payload["messages"]
    ]
    provider = PROVIDERS[model.provider](model)
    try:
        response = provider.complete(
            ProviderCompleteOptions(
                model=model.name,
                messages=messages,
                system=payload["system"],
                tools=[ProviderToolSchema(**tool) for tool in payload["tools"]] or None,
                tool_choice=model.tool_choice,
                parallel_tool_calls=model.parallel_tool_calls,
                max_tokens=model.max_tokens,
            )
        )
        return {"content": response.content, "usage": asdict(response.usage)}
    finally:
        provider.close()


#: A model whose reasoning blocks are bound to the conversation that produced
#: them: Anthropic's check, which answers 400 "the block is bound to a different
#: conversation" when any earlier turn has changed since. This loop changes
#: them on purpose -- `adapters/render.py` replaces all but the newest images
#: with a marker, and a session folds old turns into a summary -- so the
#: reasoning cannot ride along. Measured on one week: 20 of 1055 calls to an
#: Anthropic model through OpenRouter were refused this way and took 9 of 27
#: episodes with them. The same family served by Bedrock refused no call, so
#: this names the route that does.
BINDS_REASONING = "openrouter/anthropic/"


def binds_reasoning(name: str) -> bool:
    return name.startswith(BINDS_REASONING)


#: What a served model's chat template is rendered with: think before answering,
#: and keep earlier turns' thinking in the history. `reasoning_effort` does not
#: reach it.
CHAT_TEMPLATE_KWARGS = {"enable_thinking": True, "preserve_thinking": True}

#: The registered transports, each built from a `Model` alone.
#: `chat_completions` is any `/v1/chat/completions` server (vLLM, SGLang); it sends
#: `chat_template_kwargs` for templates that think.
PROVIDERS: dict[str, Callable[[Model], Provider]] = {
    "openai_responses": lambda model: OpenAIResponsesProvider(
        responses_client(
            api_key=model.api_key, base_url=model.base_url, timeout=model.operation_timeout
        ),
        reasoning_effort=model.reasoning_effort,
        replay_reasoning=not binds_reasoning(model.name),
    ),
    "anthropic": lambda model: AnthropicProvider(
        api_key=model.api_key,
        base_url=model.base_url,
        timeout=model.operation_timeout,
        reasoning_effort=model.reasoning_effort,
    ),
    "chat_completions": lambda model: OpenAICompatibleProvider(
        api_key=model.api_key,
        base_url=model.base_url,
        timeout=model.operation_timeout,
        request_overrides={"chat_template_kwargs": CHAT_TEMPLATE_KWARGS},
    ),
}


def declared(tools: tuple) -> tuple[ProviderToolSchema, ...]:
    return tuple(ProviderToolSchema(t.name, t.description, dict(t.schema)) for t in tools)


def as_words(lines: Sequence[Line]) -> str:
    """All transcript text, roles, call identities and results; images omitted."""
    rendered = []
    for line in lines:
        text = "\n".join(p.text for p in line.parts if isinstance(p, Text))
        rendered.append(f"{line.role}: {text}")
        rendered.extend(
            f"  call_id={call.id} tool={call.tool} args={json.dumps(dict(call.args), ensure_ascii=False)}"
            for call in line.calls
        )
        if line.role == "tool":
            rendered.append(f"  call_id={line.call_id} ok={line.ok}")
    return "\n".join(rendered)
