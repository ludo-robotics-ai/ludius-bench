"""Chat transport: one loose JSON object per call, from OpenAI or Anthropic.

Pick the backend with `--backend`; each reads its own key from the environment.
With `records`, every call is kept in that directory (`records.py`) under the
digest of the whole request (backend, model, system, user, max tokens), and a
call whose record exists is answered from it.
With `offline=True` no provider is constructed and a missing record is an
error: that is how the tests replay the recorded seed-0 run, and how a stale
prompt is never served from the record, since changing a word changes the
digest.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import anthropic
import openai

from ludius_gen.llm import CHAT_COMPLETIONS_TIMEOUT_S
from ludius_gen.llm.records import read_record, sha256, write_record


class LLMClient:
    """Thin wrapper so the rest of the package doesn't care whether we're
    talking to OpenAI or Anthropic. Pick with --backend;
    each backend reads its own env var for the key."""

    def __init__(
        self,
        model: str,
        backend: str,
        *,
        records: Path | None = None,
        offline: bool = False,
    ):
        self.model = model
        self.backend = backend
        self.records = Path(records) if records is not None else None
        self.offline = offline
        self._client = None
        if offline:
            if self.records is None:
                raise ValueError("an offline client answers from records; give the directory")
            return

        if backend == "openai":
            api_key = os.environ.get("OPENAI_API_KEY")
            if not api_key:
                raise SystemExit(
                    "OPENAI_API_KEY is not set. Export it before calling the LLM client."
                )
            self._client = openai.OpenAI(
                api_key=api_key, timeout=CHAT_COMPLETIONS_TIMEOUT_S, max_retries=1
            )

        elif backend == "anthropic":
            api_key = os.environ.get("ANTHROPIC_API_KEY")
            if not api_key:
                raise SystemExit(
                    "ANTHROPIC_API_KEY is not set. Export it before calling the LLM client."
                )
            self._client = anthropic.Anthropic(api_key=api_key)

        else:
            raise SystemExit(f"Unknown backend '{backend}'. Use 'openai' or 'anthropic'.")

    def _digest(self, system: str, user: str, max_tokens: int) -> str:
        request = {
            "backend": self.backend,
            "model": self.model,
            "system": system,
            "user": user,
            "max_tokens": max_tokens,
        }
        return sha256(json.dumps(request, sort_keys=True, ensure_ascii=False))

    def json_call(self, system: str, user: str, max_tokens: int = 2000) -> dict[str, Any]:
        if self.records is None:
            return self._call(system, user, max_tokens)
        digest = self._digest(system, user, max_tokens)
        record = read_record(self.records, digest)
        if record is not None:
            return record["response"]
        if self.offline:
            raise RuntimeError(
                f"no record of request {digest} under {self.records}: the prompt, the "
                "materials or the catalogue changed since the run was recorded; record it again"
            )
        response = self._call(system, user, max_tokens)
        # The prompt itself is not kept: it is reproducible from the code and
        # the seed, and the digest is what ties the reply to it.
        write_record(
            self.records,
            {
                "request_digest": digest,
                "backend": self.backend,
                "model": self.model,
                "prompt_chars": len(system) + len(user),
                "response": response,
            },
            self._client.api_key,
        )
        return response

    def _call(self, system: str, user: str, max_tokens: int) -> dict[str, Any]:
        if self.backend == "openai":
            # response_format json_object makes the SDK enforce valid JSON output,
            # so we don't need the markdown-fence-stripping fallback for this path
            # (kept anyway via _parse_json_loose in case a model ignores the schema).
            params = dict(
                model=self.model,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": system},
                    {
                        "role": "user",
                        "content": user + "\n\nRespond with a single JSON object only.",
                    },
                ],
            )
            # gpt-5 and the o-series are reasoning models: they renamed the token
            # cap to max_completion_tokens and spend part of it on hidden reasoning,
            # before any JSON, so they need headroom or the answer comes back empty;
            # a block of scenes is thousands of tokens on its own.
            if self.model.startswith(("gpt-5", "gpt-6", "o1", "o3", "o4")):
                params["max_completion_tokens"] = max(max_tokens * 5, 30000)
                params["reasoning_effort"] = "medium"
            else:
                params["max_tokens"] = max_tokens
            resp = self._client.chat.completions.create(**params)
            text = resp.choices[0].message.content
            return _parse_json_loose(text)

        elif self.backend == "anthropic":
            resp = self._client.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                system=system,
                messages=[{"role": "user", "content": user}],
            )
            text = "".join(block.text for block in resp.content if block.type == "text")
            return _parse_json_loose(text)

        raise RuntimeError(f"Unknown backend '{self.backend}'")


def _parse_json_loose(text: str) -> dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        text = text.split("```")[1]
        if text.startswith("json"):
            text = text[4:]
    try:
        return json.loads(text)
    except json.JSONDecodeError as e:
        raise ValueError(f"Model did not return valid JSON:\n{text[:500]}") from e
