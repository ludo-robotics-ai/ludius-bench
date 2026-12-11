import json
from typing import Annotated, Literal

import httpx
import pytest
from pydantic import BaseModel, ConfigDict, Field

from ludius_gen.llm import AuthoringConfig
from ludius_gen.llm.structured import (
    AuthoringError,
    ProviderError,
    StructuredAuthor,
    WireSchema,
)


class ChoiceA(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["a"]
    label: str = Field(description="An authored label")


class ChoiceB(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["b"]
    count: int


class Envelope(BaseModel):
    model_config = ConfigDict(extra="forbid")
    entries: dict[str, Annotated[ChoiceA | ChoiceB, Field(discriminator="kind")]]
    optional: str | None = None


def response(text, **overrides):
    return {
        "id": "resp-test",
        "model": "gpt-6-astra",
        "status": "completed",
        "output": [{"type": "message", "content": [{"type": "output_text", "text": text}]}],
        **overrides,
    }


def author(tmp_path, outputs, requests):
    def send(request):
        requests.append(json.loads(request.content))
        return httpx.Response(200, json=outputs.pop(0))

    return StructuredAuthor(
        cache_dir=tmp_path,
        client=httpx.Client(transport=httpx.MockTransport(send)),
        api_key="test-secret",
    )


def call(client, **overrides):
    return client.author(
        name="fixture",
        output_model=Envelope,
        system="maintained guide",
        inputs={"actor": "alice"},
        **overrides,
    )


GOOD = json.dumps(
    {"entries": [{"key": "alice", "value": {"kind": "a", "label": "hello"}}], "optional": None}
)


def test_strict_serialized_schema_cache_and_provenance(tmp_path):
    requests = []
    client = author(tmp_path, [response(GOOD)], requests)
    result = call(client)
    assert result.entries["alice"].label == "hello"
    assert call(client) == result
    assert len(requests) == 1
    schema = requests[0]["text"]["format"]["schema"]
    assert requests[0]["store"] is False
    assert requests[0]["reasoning"] == {"effort": "max"}
    assert schema["required"] == ["entries", "optional"]
    assert schema["additionalProperties"] is False
    assert schema["properties"]["entries"]["type"] == "array"
    assert schema["$defs"]["ChoiceA"]["properties"]["label"]["description"] == "An authored label"
    assert client.records[-1]["attempts"][0]["cached"]
    assert "test-secret" not in next(tmp_path.iterdir()).read_text()


def test_repair_uses_original_inputs_and_exact_errors(tmp_path):
    requests = []
    client = author(
        tmp_path, [response('{"entries":[],"optional":null,"unknown":1}'), response(GOOD)], requests
    )
    call(client)
    repair = json.loads(requests[1]["input"][1]["content"])
    assert repair["inputs"] == {"actor": "alice"}
    assert "unknown" in repair["repair"]["validation_errors"]
    assert len(client.records[0]["attempts"]) == 2


def test_content_validation_exhaustion_has_no_accepted_side_effect(tmp_path):
    requests = []
    client = author(tmp_path, [response(GOOD)] * 3, requests)

    def reject(value):
        raise ValueError("actor does not own reaction")

    with pytest.raises(AuthoringError, match="exhausted 3 attempts"):
        call(client, validate=reject)
    assert len(requests) == 3
    assert all(item["validation"] == "rejected" for item in client.records[0]["attempts"])


@pytest.mark.parametrize(
    "output",
    [
        response(GOOD, status="incomplete"),
        response(GOOD, output=[{"content": [{"type": "refusal", "refusal": "no"}]}]),
    ],
)
def test_provider_failures_are_not_repaired(tmp_path, output):
    requests = []
    client = author(tmp_path, [output], requests)
    with pytest.raises(ProviderError):
        call(client)
    assert len(requests) == 1


def test_cache_revalidated_and_request_changes_invalidate(tmp_path):
    requests = []
    client = author(tmp_path, [response(GOOD), response(GOOD)], requests)
    call(client)
    client.author(
        name="fixture", output_model=Envelope, system="changed guide", inputs={"actor": "alice"}
    )
    assert len(requests) == 2
    cache = tmp_path / f"{client.records[0]['request_digest']}.json"
    data = json.loads(cache.read_text())
    data["request"]["model"] = "wrong"
    cache.write_text(json.dumps(data))
    with pytest.raises(ProviderError, match="identity mismatch"):
        call(client)


def test_recursive_mapping_and_duplicate_entries():
    class Node(BaseModel):
        children: dict[str, "Node"]
        name: str

    wire = WireSchema(Node)
    decoded = wire.decode(
        {"children": [{"key": "child", "value": {"children": [], "name": "child"}}], "name": "root"}
    )
    assert Node.model_validate(decoded).children["child"].name == "child"
    with pytest.raises(ValueError, match="unique"):
        wire.decode(
            {
                "children": [
                    {"key": "x", "value": {"children": [], "name": "a"}},
                    {"key": "x", "value": {"children": [], "name": "b"}},
                ],
                "name": "root",
            }
        )


def test_transport_failure_and_config_validation(tmp_path):
    calls = []

    def send(request):
        calls.append(request)
        return httpx.Response(401, json={"error": "authentication rejected secret"})

    client = StructuredAuthor(
        cache_dir=tmp_path,
        client=httpx.Client(transport=httpx.MockTransport(send)),
        api_key="secret",
    )
    with pytest.raises(httpx.HTTPStatusError):
        call(client)
    assert len(calls) == 1
    failures = list((tmp_path / "failures").iterdir())
    assert len(failures) == 1
    trace = json.loads(failures[0].read_text())
    assert trace["request_digest"] == client.records[0]["request_digest"]
    assert trace["request"] == client.records[0]["request"]
    assert trace["response"]["http_status"] == 401
    assert "secret" not in trace["response"]["error"]
    assert "[REDACTED]" in trace["response"]["error"]
    assert client.records[0]["response"] == trace["response"]
    assert not list(tmp_path.glob("*.json"))
    with pytest.raises(ValueError):
        AuthoringConfig(max_repairs=3)


def test_positional_tuple_nullable_defaults_and_duplicate_json(tmp_path):
    class Coordinates(BaseModel):
        point: tuple[float, float]
        label: str | None = None

    wire = WireSchema(Coordinates)
    assert wire.schema["properties"]["point"]["required"] == ["item_0", "item_1"]
    decoded = wire.decode({"point": {"item_0": 1.0, "item_1": 2.0}, "label": None})
    assert Coordinates.model_validate_json(json.dumps(decoded), strict=True).point == (1.0, 2.0)
    requests = []
    client = author(
        tmp_path,
        [response('{"entries":[],"optional":null,"optional":"hidden"}'), response(GOOD)],
        requests,
    )
    call(client)
    assert "Duplicate JSON object key" in client.records[0]["attempts"][0]["errors"]


def test_arbitrary_provenance_name_has_valid_provider_name_and_wire_instructions(tmp_path):
    requests = []
    client = author(tmp_path, [response(GOOD)], requests)
    name = "evaluation:" + "episode-long-name" * 8
    client.author(name=name, output_model=Envelope, system="guide", inputs={})
    assert client.records[0]["name"] == name
    assert requests[0]["text"]["format"]["name"] == "authoring_result"
    instruction = requests[0]["input"][0]["content"]
    assert "unique string keys" in instruction
    assert "return null" in instruction
    assert "item_0" in instruction
    assert "semantic_schema_digest" in json.loads(requests[0]["input"][1]["content"])


def test_evaluation_constrained_facts_mapping_round_trips_without_unsupported_keywords():
    from ludius.episodes.evaluation import EvaluationSpec

    wire = WireSchema(EvaluationSpec)
    facts = wire.schema["$defs"]["LlmRubric"]["properties"]["facts"]
    assert facts["type"] == "array"
    assert facts["items"]["properties"]["key"]["pattern"] == r"\S"
    assert "propertyNames" not in json.dumps(wire.schema)
    assert "patternProperties" not in json.dumps(wire.schema)
    value = {
        "evaluation": {
            "criteria": [
                {
                    "id": "conversation",
                    "template": "all_conversation",
                    "required": True,
                    "check": {
                        "kind": "llm_rubric",
                        "rubric": [{"id": "fact", "requirement": "Remember the fact."}],
                        "facts": [{"key": "drink", "value": "water"}],
                        "required_response": False,
                        "partial_evidence": "error",
                        "min_passed": None,
                    },
                }
            ],
            "exercised": None,
        },
        "bindings": [],
        "provenance": [{"requirement_id": "intent", "criterion_ids": ["conversation"]}],
    }
    decoded = wire.decode(value["evaluation"])
    evaluation = EvaluationSpec.model_validate_json(json.dumps(decoded), strict=True)
    assert evaluation.criteria[0].check.facts == {"drink": "water"}
    assert evaluation.exercised is None


def test_authoring_guides_load_from_checkout():
    from ludius_gen.prompt_resources import evaluation_guide, user_model_guide

    assert "## Required coverage review" in user_model_guide()
    assert "## Inputs an author needs" in evaluation_guide()


def test_nested_model_metadata_uses_supported_ref_siblings():
    class Parent(BaseModel):
        described: ChoiceA = Field(description="Nested metadata", title="Nested title")
        defaulted: ChoiceA = Field(
            default_factory=lambda: ChoiceA(kind="a", label="default"),
            description="Default metadata",
        )

    wire = WireSchema(Parent)
    assert "allOf" not in json.dumps(wire.semantic)
    assert wire.schema["properties"]["described"] == {
        "$ref": "#/$defs/ChoiceA",
        "description": "Nested metadata",
        "title": "Nested title",
    }
    assert wire.schema["properties"]["defaulted"]["description"] == "Default metadata"


def test_author_closes_only_its_own_transport(tmp_path):
    with (
        pytest.raises(RuntimeError, match="authoring failed"),
        StructuredAuthor(cache_dir=tmp_path, api_key="secret") as client,
    ):
        assert not client.client.is_closed
        raise RuntimeError("authoring failed")
    assert client.client.is_closed
    client.close()

    with httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(200))) as http:
        with StructuredAuthor(cache_dir=tmp_path, api_key="secret", client=http) as client:
            assert client.client is http
        assert not http.is_closed


def test_author_posts_to_openai_base_url(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "https://gateway.test/v1/")
    urls = []

    def send(request):
        urls.append(str(request.url))
        return httpx.Response(200, json=response(GOOD))

    with StructuredAuthor(
        cache_dir=tmp_path,
        client=httpx.Client(transport=httpx.MockTransport(send)),
        api_key="test-secret",
    ) as client:
        call(client)
    assert urls == ["https://gateway.test/v1/responses"]


def test_fixed_tuple_union_branches_restore_the_wire_object():
    class UnionFields(BaseModel):
        point: tuple[float, float] | None
        nested: tuple[tuple[float, float], float] | None
        labels: tuple[str, str] | str
        enabled: int | bool
        mapping_or_tuple: dict[str, int] | tuple[int, int]

    wire = WireSchema(UnionFields)
    decoded = wire.decode(
        {
            "point": {"item_0": 1.0, "item_1": 2.0},
            "nested": {"item_0": {"item_0": 1.0, "item_1": 2.0}, "item_1": 3.0},
            "labels": {"item_0": "left", "item_1": "right"},
            "enabled": True,
            "mapping_or_tuple": {"item_0": 1, "item_1": 2},
        }
    )
    value = UnionFields.model_validate_json(json.dumps(decoded), strict=True)
    assert value.point == (1.0, 2.0)
    assert value.nested == ((1.0, 2.0), 3.0)
    assert value.labels == ("left", "right")
    assert value.enabled is True
    assert value.mapping_or_tuple == (1, 2)
    plain = {
        "point": None,
        "nested": None,
        "labels": "single",
        "enabled": 1,
        "mapping_or_tuple": [{"key": "count", "value": 3}],
    }
    assert wire.decode(plain) == {**plain, "mapping_or_tuple": {"count": 3}}


@pytest.mark.parametrize("array_type", [list[int], tuple[int, ...]])
def test_ambiguous_mapping_array_union_fails_before_provider_call(tmp_path, array_type):
    from pydantic import create_model

    mixed = create_model("Mixed", value=(dict[str, int] | array_type, ...))
    requests = []
    client = author(tmp_path, [], requests)
    with pytest.raises(ValueError, match="Untagged mapping/array unions"):
        client.author(name="mixed", output_model=mixed, system="guide", inputs={})
    assert requests == []
