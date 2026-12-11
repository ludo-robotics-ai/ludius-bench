"""One POST to a chat model, and one reading of what comes back.

The matcher, the people (the reaction selector and its checks) and the scoring
judge all ask one OpenAI-compatible endpoint the same way and read the same
envelope; this is the one place that knows the endpoint, the key, the timeout,
how each model takes its payload and the envelope's shape.

The endpoint is the run's: `LUDIUS_LLM_BASE_URL` is an OpenAI-compatible base
URL (`https://openrouter.ai/api/v1`), to which the chat path is appended, and
`LUDIUS_LLM_API_KEY` is its key. Both are required the moment a call is made.

A leaf: nothing here knows a scene, a command or a score, so `simulator/`
and `scoring/` may both import it.
"""

from __future__ import annotations

import json
import os
import time
from contextlib import nullcontext
from dataclasses import dataclass

import httpx

BASE_URL_VAR = "LUDIUS_LLM_BASE_URL"
KEY_VAR = "LUDIUS_LLM_API_KEY"
# What the endpoint puts before a model's OpenRouter id, if anything: a proxy in
# front of OpenRouter may name `z-ai/glm-5.3-flash` as
# `openrouter/z-ai/glm-5.3-flash`. Unset means none. Code, caches and records
# keep the OpenRouter id; only the request carries the prefix.
MODEL_PREFIX_VAR = "LUDIUS_LLM_MODEL_PREFIX"
CHAT_PATH = "/chat/completions"
# GLM-5.3-Flash, open weights: the matcher and, unless a run names another, the
# people. The selector's prompts are tuned for it.
GLM = "z-ai/glm-5.3-flash"
# DeepSeek V4.1 Flash 1017, open weights: the scoring judge. Playing the people
# over 1,070 replayed calls from two week runs, its longest answer was an
# arbitration of 5,795 tokens with its reasoning: past GLM's cap, so its own is
# wider.
DEEPSEEK = "deepseek/deepseek-v4.1-flash-1017"
# A reasoning model thinks before it answers: minutes, not seconds, and tokens
# the answer's own cap would starve. The floor is a cap and not a length: the
# model writes what the answer needs, and is billed for that. Over one week's
# 100 episodes the longest of 242 recorded selector, reply-check and
# composed-speech completions was 228 tokens, reasoning included.
TIMEOUT_S = 300.0
# An endpoint answers 429 while it rate-limits and 502, 503 or 504 while it
# restarts (measured: down one to five minutes at a time). Such an
# answer is asked again after each wait in turn that ends within BUDGET_S of the
# first ask, however slowly each busy answer came (a 504 may take a minute); the
# last answer is returned as any other.
BUSY = frozenset({429, 502, 503, 504})
WAITS_S = (2, 4, 8, 16, 32, 60, 60, 60)
BUDGET_S = 300.0
REASONING_EFFORT = "low"
MIN_COMPLETION_TOKENS = 4000

# Each model's cap and OpenRouter providers, as its measurement sent them: only
# providers that honour every parameter, at these precisions (DigitalOcean's
# structured output for DeepSeek came back with a stray leading `{`).
OPENROUTER = {
    GLM: (MIN_COMPLETION_TOKENS, {"require_parameters": True, "quantizations": ["fp8", "bf16"]}),
    DEEPSEEK: (
        8000,
        {"require_parameters": True, "quantizations": ["fp8"], "ignore": ["DigitalOcean"]},
    ),
}


def model_id(model: str) -> str | None:
    """The `OPENROUTER` id a model name stands for: the id itself, or a name
    ending in `/` and the id (a gateway's `openrouter/z-ai/glm-5.3-flash`);
    None for a name that is neither."""
    for id_ in OPENROUTER:
        if model == id_ or model.endswith("/" + id_):
            return id_
    return None


def model_prefix() -> str:
    """`MODEL_PREFIX_VAR`, stripped: empty, or a prefix ending in `/`."""
    prefix = os.environ.get(MODEL_PREFIX_VAR, "").strip()
    if prefix and not prefix.endswith("/"):
        raise ValueError(f"{MODEL_PREFIX_VAR}={prefix!r} does not end in '/'")
    return prefix


def shaped_model(model: str) -> str:
    """The name itself, once it is known to be one `shape` can shape and the
    endpoint's prefix is not already on it: a run's `--human-model` passes
    here at boot, so a clash fails before any work is done."""
    if model_id(model) is None:
        raise ValueError(
            f"no model {model!r}: name one of {sorted(OPENROUTER)}, "
            "or a name ending in '/' and one of them"
        )
    return unprefixed(model)


def unprefixed(model: str) -> str:
    """The name itself, once the endpoint's prefix is known not to be on it:
    the prefix rides on the request, so a name carrying it would go out with
    it twice."""
    prefix = model_prefix()
    if prefix and model.startswith(prefix):
        raise ValueError(
            f"{model!r} already starts with {MODEL_PREFIX_VAR}={prefix!r}; "
            "name the model without it"
        )
    return model


def routing(model: str, effort: str) -> dict:
    """What a request for a model `shape` can shape adds to reach it: the
    effort named the way OpenRouter reads it, and the providers its
    measurement allows."""
    return {"reasoning": {"effort": effort}, "provider": OPENROUTER[model_id(model)][1]}


def shape(payload: dict) -> dict:
    """The payload as its model takes it: the answer's cap, which every call
    names, widened to the model's to leave room for the reasoning, and its
    `routing` at `REASONING_EFFORT`."""
    model = shaped_model(payload["model"])
    cap = OPENROUTER[model_id(model)][0]
    return (
        payload | {"max_tokens": max(payload["max_tokens"], cap)} | routing(model, REASONING_EFFORT)
    )


def missing() -> list[str]:
    """The endpoint's environment variables that are unset or blank."""
    return [var for var in (BASE_URL_VAR, KEY_VAR) if not os.environ.get(var, "").strip()]


def _required(var: str) -> str:
    value = os.environ.get(var, "").strip()
    if not value:
        raise RuntimeError(f"a chat-model call needs {var}")
    return value


def url() -> str:
    """Where a chat call is POSTed, or a crash."""
    return _required(BASE_URL_VAR).rstrip("/") + CHAT_PATH


def api_key() -> str:
    """The key from the environment, or a crash: a cold cache is not a shrug."""
    return _required(KEY_VAR)


def client() -> httpx.Client:
    """A client to reuse across many calls. The endpoint and key ride on each
    request; they are checked here so a tool with many calls ahead of it fails
    before the first, not after the work that led up to it."""
    if absent := missing():
        raise RuntimeError(f"a chat-model call needs {' and '.join(absent)}")
    return httpx.Client(timeout=TIMEOUT_S)


@dataclass(frozen=True)
class Reply:
    """What one POST came back with: the body as text, the key redacted; the
    envelope, when the body was JSON; and the response, for its status. Kept
    whole so a scoring artifact can hold the provider's own words for a call
    that failed, which is when they matter most."""

    text: str
    envelope: dict | None
    response: httpx.Response

    def json(self) -> dict:
        """The envelope, or the failure: an HTTP failure reads as itself even
        when its body is not JSON, and a body that is not JSON is a crash."""
        self.response.raise_for_status()
        if self.envelope is None:
            json.loads(self.text)  # raises the JSONDecodeError the body earned
            raise ValueError(f"the answer is JSON but not an envelope: {self.text[:200]!r}")
        return self.envelope


def exchange(payload: dict, *, client: httpx.Client | None = None) -> Reply:
    """POST one payload to the endpoint, again while it is `BUSY`. Nothing here
    raises on the answer: `Reply.json` does."""
    address, key = url(), api_key()
    headers = {"Authorization": f"Bearer {key}"}
    payload = payload | {"model": model_prefix() + unprefixed(payload["model"])}
    deadline = time.monotonic() + BUDGET_S
    with nullcontext(client) if client is not None else httpx.Client(timeout=TIMEOUT_S) as http:
        for wait in (*WAITS_S, None):
            response = http.post(address, json=payload, headers=headers)
            if (
                response.status_code not in BUSY
                or wait is None
                or time.monotonic() + wait > deadline
            ):
                break
            time.sleep(wait)
    text = response.text.replace(key, "[REDACTED]")
    try:
        envelope = json.loads(text)
    except json.JSONDecodeError:
        envelope = None
    return Reply(text, envelope if isinstance(envelope, dict) else None, response)


def post(payload: dict, *, client: httpx.Client | None = None) -> dict:
    """POST one of the world's payloads, shaped as the model it names takes it,
    and hand back the envelope, or the failure."""
    return exchange(shape(payload), client=client).json()


def content(envelope: dict) -> str:
    """The one message's text out of an envelope.

    No choices is no answer; a choice the model cut short (a `finish_reason`
    other than "stop", where the envelope says one) is incomplete; a message
    the model refused (a `refusal`, or `content` null) is a refusal. All
    three raise: a caller writing a blank card, or scoring a truncated
    answer, would otherwise not be told.
    """
    choices = envelope.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise ValueError(f"no answer: the envelope holds no choices: {envelope}")
    choice = choices[0]
    if choice.get("finish_reason", "stop") != "stop":
        raise ValueError(f"incomplete answer, finish_reason {choice['finish_reason']!r}")
    message = choice.get("message")
    if (
        not isinstance(message, dict)
        or message.get("refusal")
        or not isinstance(message.get("content"), str)
    ):
        raise ValueError(f"the model refused or gave an empty answer: {envelope}")
    return message["content"].strip()
