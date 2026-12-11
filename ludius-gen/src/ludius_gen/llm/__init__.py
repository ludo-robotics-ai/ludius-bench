"""The generator's model calls, and the one place for their defaults.

- `chat`: OpenAI Chat Completions or Anthropic Messages, one loose JSON object
  per call. It writes the story plan, the scenes and the review.
- `structured`: the OpenAI Responses API with strict schema output. It writes
  user models and evaluation.
- `records`: where both keep each exchange, by the digest of its request.
"""

from __future__ import annotations

from dataclasses import dataclass

DEFAULT_BACKEND = "openai"
BACKEND_DEFAULT_MODEL = {"openai": "gpt-4o", "anthropic": "claude-sonnet-5"}

# Seconds before an OpenAI call counts as stuck rather than slow, per endpoint.
CHAT_COMPLETIONS_TIMEOUT_S = 900
RESPONSES_TIMEOUT_S = 600


@dataclass(frozen=True)
class AuthoringConfig:
    model: str = "gpt-6-astra"
    reasoning_effort: str = "max"
    max_output_tokens: int = 24000
    max_repairs: int = 2

    def __post_init__(self) -> None:
        if not 0 <= self.max_repairs <= 2:
            raise ValueError("max_repairs must be between zero and two")
        if self.max_output_tokens <= 0:
            raise ValueError("max_output_tokens must be positive")
