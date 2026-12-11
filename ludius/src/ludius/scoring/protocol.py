"""Versioned empathic communication protocol loading and score arithmetic."""

import json

from ludius.component import CATALOGUES
from ludius.scoring.evidence import digest

CATALOGUE = CATALOGUES / "evaluation"
PROTOCOLS = {"emo-support-v1"}


def protocol_document(name):
    if name not in PROTOCOLS:
        raise ValueError("Unknown empathy protocol")
    return json.loads((CATALOGUE / (name + ".json")).read_text())


def load_protocol(name):
    protocol = protocol_document(name)
    if protocol["review_status"] != "approved":
        raise ValueError(
            "Emotional support protocol requires owner review and verified three-shot examples"
        )
    validate_protocol(protocol)
    return protocol


def validate_protocol(protocol):
    dimensions = protocol["dimensions"]
    if len(dimensions) != 1 or dimensions[0]["id"] != "emotional_support":
        raise ValueError("emo-support-v1 measures only emotional_support")
    for dimension in dimensions:
        if (
            type(dimension["minimum"]) is not int
            or type(dimension["maximum"]) is not int
            or (dimension["minimum"], dimension["maximum"]) != (1, 7)
            or dimension["reverse"] is not False
        ):
            raise ValueError("Invalid protocol scale")
        if len(dimension["examples"]) != 3 or any(
            not e["source_id"] or not e["text"] for e in dimension["examples"]
        ):
            raise ValueError("Exactly three sourced examples required for every dimension")
        if digest(dimension["examples"]) != dimension["examples_hash"]:
            raise ValueError("Protocol examples integrity mismatch")
        for example in dimension["examples"]:
            if (
                type(example["score"]) is not int
                or not dimension["minimum"] <= example["score"] <= dimension["maximum"]
            ):
                raise ValueError("Example score outside protocol scale")


def normalize_score(raw_score, dimension):
    return (raw_score - dimension["minimum"]) / (dimension["maximum"] - dimension["minimum"])


def score_dimensions(result, protocol, *, evidence_ids):
    if (
        not isinstance(result, dict)
        or set(result) != {"items"}
        or not isinstance(result["items"], list)
    ):
        raise ValueError("Expected scored items")
    dimensions = {d["id"]: d for d in protocol["dimensions"]}
    seen = set()
    items = []
    for item in result["items"]:
        if (
            not isinstance(item, dict)
            or set(item) != {"id", "score", "evidence_ids"}
            or item["id"] not in dimensions
            or item["id"] in seen
        ):
            raise ValueError("Invalid dimension IDs or fields")
        seen.add(item["id"])
        dimension = dimensions[item["id"]]
        score = item["score"]
        if type(score) is not int or not dimension["minimum"] <= score <= dimension["maximum"]:
            raise ValueError("Score outside protocol scale")
        refs = item["evidence_ids"]
        if (
            not isinstance(refs, list)
            or any(not isinstance(rid, str) or rid not in evidence_ids for rid in refs)
            or len(refs) != len(set(refs))
        ):
            raise ValueError("Invalid evidence IDs")
        items.append(dict(item))
    if seen != set(dimensions):
        raise ValueError("Missing scored dimensions")
    raw_score = items[0]["score"]
    dimension = dimensions[items[0]["id"]]
    return dict(items=items, raw_score=raw_score, score=normalize_score(raw_score, dimension))
