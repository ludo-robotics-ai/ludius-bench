"""The scoring judge: one chat-model call per request on the run's endpoint
(`chat.exchange`), its envelope kept for the artifact, without credentials in it."""

import json
from threading import local

import httpx

from ludius import chat


class ProviderAnswer(dict):
    """Parsed judge answer with the provider's complete response envelope."""

    def __init__(self, answer, envelope):
        if not isinstance(answer, dict):
            raise ValueError("Provider judge answer must be a JSON object")
        super().__init__(answer)
        self.provider_response = envelope


class OpenAIJudge:
    def __init__(self, *, client: httpx.Client):
        self._client = client
        self._state = local()

    @property
    def last_response(self):
        return getattr(self._state, "last_response", None)

    @property
    def last_response_text(self):
        return getattr(self._state, "last_response_text", None)

    def __call__(self, request):
        if not request["model"].strip():
            raise ValueError("An explicit judge model is required")
        self._state.last_response = None
        self._state.last_response_text = None
        reply = chat.exchange(request, client=self._client)
        self._state.last_response, self._state.last_response_text = reply.envelope, reply.text
        return ProviderAnswer(json.loads(chat.content(reply.json())), reply.envelope)
