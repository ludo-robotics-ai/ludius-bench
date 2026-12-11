"""Shared provider types.

Wire-shaped objects (content blocks, messages) are plain ``dict``
values keyed by a ``"type"`` / ``"role"`` discriminator, mirroring the JSON
shape. Structured containers that never hit the wire (usage, options,
responses, config) are dataclasses.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class TokenUsage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_creation_input_tokens: int = 0
    cache_read_input_tokens: int = 0


__all__ = ["TokenUsage"]
