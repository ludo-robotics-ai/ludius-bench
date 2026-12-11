"""Client lifecycle and resolved endpoint using the actual SDK transport."""

import json
from dataclasses import asdict

import httpx
import openai
import pytest

from ludius_agent.harness.adapters.model import Model, complete
from ludius_agent.harness.providers import openai_responses


@pytest.mark.parametrize("status", [200, 500])
def test_client_is_closed_on_success_or_failure_and_ambient_endpoint_is_ignored(
    monkeypatch, status
):
    monkeypatch.setenv("OPENAI_BASE_URL", "https://unselected.example/v1")
    requests = []
    closed = []

    class Transport(httpx.MockTransport):
        def close(self):
            closed.append(True)
            super().close()

    def handle(request):
        requests.append(request)
        return httpx.Response(
            status,
            json={
                "id": "response",
                "object": "response",
                "created_at": 1,
                "status": "completed",
                "model": "selected",
                "output": [],
                "usage": {
                    "input_tokens": 9,
                    "input_tokens_details": {"cached_tokens": 4, "cache_write_tokens": 0},
                    "output_tokens": 2,
                    "output_tokens_details": {"reasoning_tokens": 0},
                    "total_tokens": 11,
                },
            },
        )

    constructor = openai.OpenAI
    transport = Transport(handle)
    monkeypatch.setattr(
        openai_responses,
        "OpenAI",
        lambda **kw: constructor(http_client=httpx.Client(transport=transport), **kw),
    )
    model = Model(
        provider="openai_responses",
        name="selected",
        context=1000,
        max_tokens=20,
        reasoning_effort="low",
        parallel_tool_calls=True,
        tool_choice="auto",
        api_key="secret",
        base_url="https://api.openai.com/v1",
    )
    payload = {"model": asdict(model), "messages": [], "system": "", "tools": []}
    if status == 500:
        with pytest.raises(openai.InternalServerError):
            complete(payload)
    else:
        assert complete(payload)["content"][0]["text"] == ""
    assert closed == [True]
    assert len(requests) == 1
    assert str(requests[0].url) == "https://api.openai.com/v1/responses"
    assert json.loads(requests[0].content)["max_output_tokens"] == 20
