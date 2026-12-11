"""Declared request limits must constrain Responses operations."""

from types import SimpleNamespace

import pytest

from ludius_agent.harness.providers.base import ProviderCompleteOptions
from ludius_agent.harness.providers.openai_responses import (
    OpenAIResponsesProvider,
    responses_client,
)

USAGE = {"input_tokens": 9, "input_tokens_details": {"cached_tokens": 4}, "output_tokens": 2}


class Client:
    def __init__(self, status="completed", usage=USAGE):
        self.status = status
        self.usage = usage
        self.responses = self
        self.request = None

    def create(self, **request):
        self.request = request
        return SimpleNamespace(
            status=self.status,
            output=[],
            output_text="",
            usage=self.usage,
            incomplete_details=SimpleNamespace(reason="max_output_tokens"),
        )


@pytest.mark.parametrize("limit", [None, 73])
def test_output_limit_reaches_responses_wire_and_omitted_stays_omitted(limit):
    client = Client()
    provider = OpenAIResponsesProvider(client, reasoning_effort="low", replay_reasoning=True)
    provider.complete(ProviderCompleteOptions("model", [], "system", max_tokens=limit))
    if limit is None:
        assert "max_output_tokens" not in client.request
    else:
        assert client.request["max_output_tokens"] == 73


@pytest.mark.parametrize("status", ["incomplete", "failed", "in_progress", "cancelled"])
def test_uncompleted_response_cannot_become_a_rest(status):
    provider = OpenAIResponsesProvider(
        Client(status), reasoning_effort="low", replay_reasoning=True
    )
    with pytest.raises(ValueError, match=status):
        provider.complete(ProviderCompleteOptions("model", [], "system"))


def test_the_sdk_client_has_its_timeout_and_no_retries():
    client = responses_client(api_key="test", base_url="http://model.test/v1", timeout=17)
    try:
        assert (client.timeout, client.max_retries) == (17, 0)
    finally:
        client.close()


def test_cached_input_tokens_are_the_usages_cache_reads():
    provider = OpenAIResponsesProvider(Client(), reasoning_effort="low", replay_reasoning=True)
    usage = provider.complete(ProviderCompleteOptions("model", [], "system")).usage
    assert (usage.input_tokens, usage.output_tokens, usage.cache_read_input_tokens) == (9, 2, 4)


def test_a_response_without_usage_raises():
    provider = OpenAIResponsesProvider(
        Client(usage=None), reasoning_effort="low", replay_reasoning=True
    )
    with pytest.raises(ValueError, match="no usage"):
        provider.complete(ProviderCompleteOptions("model", [], "system"))


@pytest.mark.parametrize("details", [None, {}, {"cached_tokens": None}])
def test_usage_without_cached_tokens_names_the_missing_field(details):
    usage = {"input_tokens": 9, "output_tokens": 2, "input_tokens_details": details}
    provider = OpenAIResponsesProvider(
        Client(usage=usage), reasoning_effort="low", replay_reasoning=True
    )
    with pytest.raises(ValueError, match=r"input_tokens_details\.cached_tokens"):
        provider.complete(ProviderCompleteOptions("model", [], "system"))
