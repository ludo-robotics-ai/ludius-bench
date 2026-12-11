"""Strict Responses authoring, reversible wire schemas, and local request provenance."""

from __future__ import annotations

import copy
import json
import os
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

import httpx
from ludius.materials import canonical
from pydantic import BaseModel

from ludius_gen.llm import RESPONSES_TIMEOUT_S, AuthoringConfig
from ludius_gen.llm.records import read_record, sha256, write_record


class AuthoringError(ValueError):
    """Generated content failed after its bounded repair budget."""


class ProviderError(RuntimeError):
    """Provider refusal, incomplete response, or invalid response envelope."""


def _digest(value: Any) -> str:
    return sha256(canonical(value))


def _unique_object(pairs: list[tuple[str, Any]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON object key: {key}")
        result[key] = value
    return result


class WireSchema:
    """Encode mappings as entries while retaining the full semantic schema locally."""

    def __init__(self, model: type[BaseModel]):
        self.semantic = model.model_json_schema()
        self.schema = self._convert(copy.deepcopy(self.semantic))

    @staticmethod
    def _mapping_value(node: dict) -> dict | None:
        if node.get("type") != "object":
            return None
        additional = node.get("additionalProperties")
        patterns = node.get("patternProperties")
        if patterns:
            if len(patterns) != 1 or isinstance(additional, dict) or additional is True:
                raise ValueError("Overlapping patterned mappings cannot use Structured Outputs")
            additional = next(iter(patterns.values()))
        if additional is True:
            raise ValueError("Unconstrained object mappings cannot use Structured Outputs")
        return additional if isinstance(additional, dict) else None

    def _convert(self, node: dict) -> dict:
        node.pop("default", None)
        if "const" in node:
            node["enum"] = [node.pop("const")]
        if "prefixItems" in node:
            if node.get("items") is not None:
                raise ValueError("Variable-length positional tuples cannot use Structured Outputs")
            return {
                **{key: node[key] for key in ("title", "description") if key in node},
                "type": "object",
                "properties": {
                    f"item_{index}": self._convert(item)
                    for index, item in enumerate(node["prefixItems"])
                },
                "required": [f"item_{index}" for index in range(len(node["prefixItems"]))],
                "additionalProperties": False,
            }
        node.pop("discriminator", None)
        if "oneOf" in node:
            node["anyOf"] = node.pop("oneOf")
        if "$defs" in node:
            node["$defs"] = {key: self._convert(value) for key, value in node["$defs"].items()}
        for union in ("anyOf", "allOf"):
            if union in node:
                if union == "allOf":
                    # Locked Pydantic emits nested-field metadata as $ref siblings.
                    raise ValueError("Structured Outputs cannot represent allOf")
                branches = [
                    self.semantic["$defs"][value["$ref"].split("/")[-1]]
                    if "$ref" in value
                    else value
                    for value in node[union]
                ]
                if any(self._mapping_value(value) is not None for value in branches) and any(
                    value.get("type") == "array" and "prefixItems" not in value
                    for value in branches
                ):
                    raise ValueError(
                        "Untagged mapping/array unions have ambiguous wire representations"
                    )
                node[union] = [self._convert(value) for value in node[union]]
        if node.get("type") == "object":
            additional = self._mapping_value(node)
            if additional is not None:
                patterns = node.get("patternProperties")
                values = self._convert(additional)
                metadata = {key: node[key] for key in ("title", "description") if key in node}
                for original, target in (
                    ("minProperties", "minItems"),
                    ("maxProperties", "maxItems"),
                ):
                    if original in node:
                        metadata[target] = node[original]
                key_schema = {"type": "string", **node.get("propertyNames", {})}
                if patterns:
                    pattern = next(iter(patterns))
                    if "pattern" in key_schema and key_schema["pattern"] != pattern:
                        raise ValueError(
                            "Multiple mapping key patterns cannot use Structured Outputs"
                        )
                    key_schema["pattern"] = pattern
                return {
                    **metadata,
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {"key": key_schema, "value": values},
                        "required": ["key", "value"],
                        "additionalProperties": False,
                    },
                }
            properties = node.get("properties", {})
            node["properties"] = {key: self._convert(value) for key, value in properties.items()}
            node["required"] = list(properties)
            node["additionalProperties"] = False
        if "items" in node:
            node["items"] = self._convert(node["items"])
        if not any(key in node for key in ("type", "$ref", "anyOf", "enum", "const")):
            raise ValueError(f"Unconstrained schema cannot use Structured Outputs: {node}")
        return node

    def decode(self, value: Any, node: dict | None = None) -> Any:
        node = self.semantic if node is None else node
        if "prefixItems" in node:
            expected = [f"item_{index}" for index in range(len(node["prefixItems"]))]
            if not isinstance(value, dict) or set(value) != set(expected):
                raise ValueError(f"Tuple wire object requires exactly {expected}")
            return [
                self.decode(value[key], item)
                for key, item in zip(expected, node["prefixItems"], strict=True)
            ]
        if "$ref" in node:
            return self.decode(value, self.semantic["$defs"][node["$ref"].split("/")[-1]])
        branches = node.get("anyOf", node.get("oneOf"))
        if branches:
            discriminator = node.get("discriminator")
            if discriminator and isinstance(value, dict):
                reference = discriminator["mapping"].get(value.get(discriminator["propertyName"]))
                if reference:
                    return self.decode(value, {"$ref": reference})
            for branch in branches:
                resolved = (
                    self.semantic["$defs"][branch["$ref"].split("/")[-1]]
                    if "$ref" in branch
                    else branch
                )
                if "prefixItems" in resolved:
                    keys = {f"item_{index}" for index in range(len(resolved["prefixItems"]))}
                    if isinstance(value, dict) and set(value) == keys:
                        return self.decode(value, branch)
                    continue
                kind = resolved.get("type")
                if (
                    (kind == "null" and value is None)
                    or (
                        kind == "object"
                        and isinstance(
                            value, list if self._mapping_value(resolved) is not None else dict
                        )
                    )
                    or (kind == "array" and isinstance(value, list))
                    or (kind == "string" and isinstance(value, str))
                    or (
                        kind in ("number", "integer")
                        and isinstance(value, (int, float))
                        and not isinstance(value, bool)
                    )
                    or (kind == "boolean" and isinstance(value, bool))
                ):
                    return self.decode(value, branch)
            return value
        if node.get("type") == "object":
            additional = self._mapping_value(node)
            if additional is not None:
                if not isinstance(value, list):
                    raise ValueError("Mapping wire value must be an entry list")
                result = {}
                for entry in value:
                    if not isinstance(entry, dict) or set(entry) != {"key", "value"}:
                        raise ValueError("Mapping entries require exactly key and value")
                    key = entry["key"]
                    if not isinstance(key, str) or key in result:
                        raise ValueError("Mapping keys must be unique strings")
                    result[key] = self.decode(entry["value"], additional)
                return result
            if isinstance(value, dict):
                properties = node.get("properties", {})
                if set(value) != set(properties):
                    raise ValueError(
                        f"Object requires exactly fields {sorted(properties)}; received {sorted(value)}"
                    )
                return {key: self.decode(item, properties[key]) for key, item in value.items()}
        if node.get("type") == "array" and isinstance(value, list):
            return [self.decode(item, node["items"]) for item in value]
        return value


class StructuredAuthor:
    def __init__(
        self,
        *,
        cache_dir: Path,
        config: AuthoringConfig | None = None,
        client: httpx.Client | None = None,
        api_key: str | None = None,
    ):
        self.config = config or AuthoringConfig()
        self.cache_dir = Path(cache_dir)
        self.api_key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY is required for structured authoring")
        # The endpoint follows OPENAI_BASE_URL as the openai SDK does for LLMClient:
        # unset means api.openai.com, a trailing slash is one slash, and a set-but-empty
        # value is used as given (the SDK does not default it either), so it fails loudly.
        base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
        self.url = base_url.rstrip("/") + "/responses"
        self._owns_client = client is None
        self.client = httpx.Client(timeout=RESPONSES_TIMEOUT_S) if self._owns_client else client
        self.records: list[dict] = []

    def close(self) -> None:
        """Close an internally created transport; injected clients stay caller-owned."""
        if self._owns_client:
            self.client.close()

    def __enter__(self) -> StructuredAuthor:
        return self

    def __exit__(self, *_exception: object) -> None:
        self.close()

    def _response(self, request: dict, digest: str) -> tuple[dict, bool]:
        cached = read_record(self.cache_dir, digest)
        if cached is not None:
            if cached.get("request") != request or cached.get("request_digest") != digest:
                raise ProviderError("Cached authoring request identity mismatch")
            response = cached["response"]
            if not isinstance(response, dict):
                raise ProviderError("Cached response must be an object")
            return response, True
        result = self.client.post(
            self.url,
            headers={"Authorization": f"Bearer {self.api_key}"},
            json=request,
        )
        if result.is_error:
            failure = self._failure_response(result)
            write_record(
                self.cache_dir / "failures",
                {"request_digest": digest, "request": request, "response": failure},
                self.api_key,
            )
            result.raise_for_status()
        response = result.json()
        if not isinstance(response, dict):
            raise ProviderError("Response envelope must be an object")
        write_record(
            self.cache_dir,
            {"request_digest": digest, "request": request, "response": response},
            self.api_key,
        )
        return response, False

    def _failure_response(self, result: httpx.Response) -> dict:
        return {
            "status": "http_error",
            "http_status": result.status_code,
            "error": result.text.replace(self.api_key, "[REDACTED]"),
        }

    @staticmethod
    def _text(response: dict) -> str:
        if response.get("status") != "completed":
            raise ProviderError(
                f"Authoring response is not completed: {response.get('status')}; {response.get('incomplete_details')}; {response.get('error')}"
            )
        texts = []
        for item in response.get("output", []):
            for content in item.get("content", []):
                if content.get("type") == "refusal":
                    raise ProviderError(f"Authoring refused: {content.get('refusal')}")
                if content.get("type") == "output_text":
                    texts.append(content["text"])
        if len(texts) != 1:
            raise ProviderError("Authoring response requires exactly one output_text")
        return texts[0]

    def author(
        self,
        *,
        name: str,
        output_model: type[BaseModel],
        system: str,
        inputs: dict,
        validate: Callable[[BaseModel], None] | None = None,
    ) -> BaseModel:
        wire = WireSchema(output_model)
        attempts = []
        record = {
            "name": name,
            "config": asdict(self.config),
            "schema_digest": _digest(wire.schema),
            "guide_digest": _digest(system),
            "input_digest": _digest(inputs),
            "attempts": attempts,
        }
        self.records.append(record)
        feedback = None
        for attempt in range(self.config.max_repairs + 1):
            payload = {
                "authorer_version": 1,
                "semantic_schema_digest": _digest(wire.semantic),
                "inputs": inputs,
            }
            if feedback is not None:
                payload["repair"] = {**feedback, "attempt": attempt}
            request = {
                "model": self.config.model,
                "reasoning": {"effort": self.config.reasoning_effort},
                "max_output_tokens": self.config.max_output_tokens,
                "store": False,
                "input": [
                    {
                        "role": "system",
                        "content": system
                        + "\n\nReturn the complete object following the supplied response JSON Schema. "
                        "Semantic schemas in the inputs document runtime meaning. The response schema "
                        "encodes mappings as arrays of objects with exactly key and value fields, "
                        "using unique string keys. Fixed tuples use objects with item_0, item_1, "
                        "and subsequent numbered fields. Include every required field. For nullable "
                        "fields with no value, return null. Follow the response schema for these wire "
                        "representations rather than illustrative semantic schema representations.",
                    },
                    {"role": "user", "content": canonical(payload)},
                ],
                "text": {
                    "format": {
                        "type": "json_schema",
                        "name": "authoring_result",
                        "strict": True,
                        "schema": wire.schema,
                    }
                },
            }
            digest = _digest(request)
            evidence = {
                "attempt": attempt,
                "request_digest": digest,
                "request": request,
                "validation": "pending",
            }
            attempts.append(evidence)
            record.update(request_digest=digest, request=request)
            try:
                response, cached = self._response(request, digest)
            except (httpx.HTTPError, ProviderError) as error:
                evidence["validation"] = "provider_failure"
                if isinstance(error, httpx.HTTPStatusError):
                    failure = self._failure_response(error.response)
                    evidence["response"] = failure
                    record["response"] = failure
                raise
            evidence.update(
                response=response,
                cached=cached,
                response_id=response.get("id"),
                resolved_model=response.get("model"),
            )
            record["response"] = response
            try:
                rejected = self._text(response)
            except ProviderError:
                evidence["validation"] = "provider_failure"
                raise
            try:
                value = output_model.model_validate_json(
                    canonical(wire.decode(json.loads(rejected, object_pairs_hook=_unique_object))),
                    strict=True,
                )
                if validate is not None:
                    validate(value)
            except ValueError as error:
                evidence.update(validation="rejected", errors=str(error))
                feedback = {
                    "rejected_output": rejected,
                    "validation_errors": str(error),
                    "instruction": "Return the complete corrected object against the original inputs.",
                }
                if attempt == self.config.max_repairs:
                    raise AuthoringError(
                        f"{name} exhausted {attempt + 1} attempts: {error}"
                    ) from error
            else:
                evidence["validation"] = "accepted"
                return value
        raise AssertionError("unreachable")
