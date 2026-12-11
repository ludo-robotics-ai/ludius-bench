"""Immutable scoring attempts and cache identity, callable without the CLI."""

import json
from copy import deepcopy
from pathlib import Path
from uuid import uuid4

from ludius.scoring.bundle import SealedBundle
from ludius.scoring.evidence import EVIDENCE_VERSION, build_evidence, canonical, digest
from ludius.scoring.judges import (
    EMO_SYSTEM,
    EMO_VERSION,
    PROMPT_VERSION,
    SYSTEM,
    emo_sampling,
    llm_emo_support,
    llm_rubric,
    model_options,
)
from ludius.scoring.protocol import protocol_document
from ludius.scoring.provider import OpenAIJudge
from ludius.scoring.summary import AGGREGATION_VERSION, summarize_result


def read_result(path):
    result = json.loads(Path(path).read_text())
    if result["result_hash"] != digest({k: v for k, v in result.items() if k != "result_hash"}):
        raise ValueError("Saved scoring result integrity mismatch")
    return result


def _base_config(bundle: SealedBundle, model):
    return dict(
        bundle_hash=digest(bundle.document()),
        evidence_version=EVIDENCE_VERSION,
        aggregation_version=AGGREGATION_VERSION,
        model=model,
        model_options=model_options(model),
        prompt_version=PROMPT_VERSION,
        prompts={"rubric": SYSTEM},
        protocols={},
    )


def scoring_config(bundle: SealedBundle, model):
    config = _base_config(bundle, model)
    protocols = {
        item.check["protocol"]: protocol_document(item.check["protocol"])
        for item in bundle.criteria.values()
        if item.check.get("kind") == "llm_emo_support"
    }
    if protocols:
        config["emo_version"] = EMO_VERSION
        config["emo_sampling"] = emo_sampling(model)
        config["prompts"]["emo_support"] = EMO_SYSTEM
        config["protocols"] = protocols
    return config


def load_results(bundle_path):
    path = Path(bundle_path)
    bundle_hash = digest(SealedBundle.read(path).document())
    results = []
    for file in sorted(path.with_suffix(".scores").glob("*.json")):
        result = read_result(file)
        if (
            result["config"]["bundle_hash"] != bundle_hash
            or result["cache_key"] != digest(result["config"])
            or result["config"]["model"] != result["model"]
        ):
            raise ValueError("Saved scoring result bundle identity mismatch")
        results.append(result)
    return results


# The criteria a judge decides; every other criterion was decided at sealing.
JUDGED = ("llm_rubric", "llm_emo_support")


class RecordedPost:
    """`post` that keeps each request and what came back, also when it raised."""

    def __init__(self, post):
        self._post = post
        self.exchanges = []

    def __call__(self, request):
        exchange = {"request": deepcopy(request)}
        try:
            response = self._post(request)
            exchange["response"] = deepcopy(response)
            return response
        finally:
            if isinstance(self._post, OpenAIJudge):
                exchange["provider_response"] = deepcopy(self._post.last_response)
                exchange["provider_response_text"] = self._post.last_response_text
            self.exchanges.append(exchange)

    def rubric_fields(self, check):
        """A rubric is one exchange, laid out beside its verdict as well. An
        emotional-support rating takes several and only lists them."""
        if check["kind"] != "llm_rubric" or not self.exchanges:
            return {}
        return self.exchanges[-1]


def rescore_bundle(bundle: SealedBundle, *, model, post, output_dir):
    """Score the bundle's judged criteria, or return its complete cached score.

    Every attempt is saved as a new file, a failed one too, and a failure is
    raised after it is saved.
    """
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    sealed = bundle.document()
    result = dict(status="pending", model=model, criteria=deepcopy(sealed["criteria"]))
    # A configuration that fails to build (an emotional-support protocol or
    # model it refuses) still files its attempt, under the part that holds.
    _configure(result, _base_config(bundle, model))
    judging = None
    try:
        _configure(result, scoring_config(bundle, model))
        cached = _complete_cached(directory, result["cache_key"])
        if cached is not None:
            return cached
        evidence = build_evidence(sealed["evidence_input"]["records"])
        result["evidence"] = evidence
        # A forfeit is the episode's status whatever a judge would say.
        if sealed["termination"]["reason"] != "forfeit":
            for cid, criterion in sealed["criteria"].items():
                if criterion["check"].get("kind") in JUDGED:
                    judging = cid, RecordedPost(post)
                    result["criteria"][cid] = _judge(criterion, evidence, bundle, model, judging[1])
        result["status"] = "complete"
    except Exception as error:
        result["status"] = "error"
        failure = dict(type=type(error).__name__, message=str(error))
        if judging is None:
            result["error"] = failure
        else:
            cid, recorded = judging
            criterion = sealed["criteria"][cid]
            result["criteria"][cid] = {
                **{k: v for k, v in criterion.items() if k != "passed"},
                "status": "error",
                "error": failure,
                "exchanges": recorded.exchanges,
                **recorded.rubric_fields(criterion["check"]),
            }
        _save_attempt(directory, result, sealed)
        raise
    _save_attempt(directory, result, sealed)
    return result


def _configure(result, config):
    result["config"] = config
    result["cache_key"] = digest(config)


def _complete_cached(directory, key):
    for candidate in sorted(directory.glob(key + "*.json")):
        cached = read_result(candidate)
        if cached["cache_key"] != key:
            raise ValueError("Saved scoring result cache key mismatch")
        if cached["status"] == "complete":
            return cached
    return None


def _judge(criterion, evidence, bundle, model, recorded):
    check = criterion["check"]
    if check["kind"] == "llm_rubric":
        scored = llm_rubric(
            evidence,
            check["rubric"],
            model=model,
            post=recorded,
            facts=check.get("facts", {}),
            names=bundle.names,
            required_response=check.get("required_response", False),
            partial_evidence=check.get("partial_evidence", "error"),
            min_passed=check.get("min_passed"),
        )
    else:
        scored = llm_emo_support(evidence, check, model=model, post=recorded)
    judged = {
        **criterion,
        **scored,
        **recorded.rubric_fields(check),
        "exchanges": recorded.exchanges,
    }
    if scored["status"] == "complete" and "passed" in scored:
        judged["status"] = "pass" if scored["passed"] else "fail"
    return judged


def _save_attempt(directory, result, sealed):
    result["summary"] = summarize_result(
        result["criteria"], sealed["exercised"], sealed["termination"]["reason"]
    )
    _save(directory / (result["cache_key"] + "-" + uuid4().hex + ".json"), result)


def _save(path, result):
    result["result_hash"] = digest(result)
    with path.open("x") as file:
        file.write(canonical(result) + "\n")
