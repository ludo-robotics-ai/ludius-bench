"""Translate provider-neutral messages and preserve complete native output history."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from ..record import (
    Call,
    Decision,
    Image,
    Message,
    Messages,
    Text,
    ToolDecl,
    Usage,
)
from .model import Model, ask, declared


class ModelPolicy:
    """One bounded turn through the providers; provider failures abort the operation."""

    def __init__(self, run_dir: Path, model: Model) -> None:
        self.run = run_dir.resolve()
        self.model = model
        self.name = model.name

    async def decide(self, messages: Messages, tools: tuple[ToolDecl, ...]) -> Decision:
        began = time.monotonic()
        system, wire = _for_the_wire(messages, self.run)
        answer = await ask(
            self.model,
            messages=wire,
            system=system,
            tools=declared(tools),
            deadline=began + self.model.operation_timeout,
        )
        latency = round((time.monotonic() - began) * 1000)
        blocks = list(answer["content"])
        usage = answer["usage"]
        decision = Decision(
            text="\n".join(b["text"] for b in blocks if b.get("type") == "text"),
            calls=tuple(
                Call(id=b["id"], tool=b["name"], args=dict(b["input"]))
                for b in blocks
                if b.get("type") == "tool_use"
            ),
            # Kept whole and never read, so the next turn can hand it back to a wire
            # that requires its original native items.
            reasoning=tuple(blocks),
            context_ratio=self.model.ratio(usage["input_tokens"]),
            usage=Usage(
                input=usage["input_tokens"],
                output=usage["output_tokens"],
                cached=usage["cache_read_input_tokens"],
            ),
            latency_ms=latency,
            raw=blocks,
        )
        if time.monotonic() >= began + self.model.operation_timeout:
            raise TimeoutError("model operation deadline expired during decoding")
        return decision


def _for_the_wire(messages: Messages, run: Path) -> tuple[str, list[dict]]:
    """The system message as its own field, and the rest as provider messages.

    Tool lines become one user message of `tool_result` blocks, because that is
    what this wire calls a turn's results: the transcript's shape is unchanged.
    """
    system = "\n".join(_words(m) for m in messages if m.role == "system")
    wire: list[dict] = []
    for m in (one for one in messages if one.role != "system"):
        if m.role == "tool":
            if not m.call_id:
                raise ValueError("tool result needs a call ID")
            result = {
                "type": "tool_result",
                "tool_use_id": m.call_id,
                "content": _blocks(m.parts, run),
            }
            if not m.ok:
                result["is_error"] = True
            if wire and wire[-1]["role"] == "user" and _all_results(wire[-1]):
                wire[-1]["content"].append(result)  # one message for one decision's results
            else:
                wire.append({"role": "user", "content": [result]})
        elif m.role == "assistant":
            wire.append({"role": "assistant", "content": _assistant(m, run)})
        elif m.role == "user":
            wire.append({"role": "user", "content": _blocks(m.parts, run)})
        else:
            raise ValueError(f"unsupported message role {m.role!r}")
    return system, wire


def _all_results(message: dict) -> bool:
    return all(b.get("type") == "tool_result" for b in message["content"])


def _assistant(m: Message, run: Path) -> list[dict]:
    """Replay the complete provider answer once, or synthesize a new message."""
    if m.reasoning is not None:
        if not isinstance(m.reasoning, (list, tuple)) or not all(
            isinstance(b, dict) for b in m.reasoning
        ):
            raise TypeError("assistant history must be a sequence of provider blocks")
        return list(m.reasoning)
    return [
        *_blocks(m.parts, run),
        *[{"type": "tool_use", "id": c.id, "name": c.tool, "input": dict(c.args)} for c in m.calls],
    ]


def _blocks(parts, run: Path) -> list[dict]:
    return [_block(p, run) for p in parts]


def _block(part: Any, run: Path) -> dict:
    if isinstance(part, Text):
        return {"type": "text", "text": part.text}
    if isinstance(part, Image):
        return {"type": "image_file", "path": str(run / part.path)}
    raise TypeError(f"{type(part).__name__} is not something a message can hold")


def _words(m: Message) -> str:
    return "\n".join(p.text for p in m.parts if isinstance(p, Text))
