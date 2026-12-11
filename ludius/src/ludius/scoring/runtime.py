"""Accumulate state checks and seal episode evidence without world access."""

from __future__ import annotations

import json
from copy import deepcopy

from ludius.episodes.evaluation import EvaluationSpec, StateCriterion
from ludius.scoring.bundle import SealedBundle
from ludius.scoring.checks import evaluate_check, matches_record
from ludius.scoring.summary import summarize_result


class Evaluator:
    def __init__(self, spec: EvaluationSpec | dict | None):
        self.spec = None if spec is None else EvaluationSpec.model_validate(spec)
        self._seq = -1
        self._records: list[dict] = []
        self._by_id: dict[str, dict] = {}
        self._state: dict = {}
        self._sealed: str | None = None
        self._results = {}
        # Held once is enough, like a `within` criterion: it asks whether the
        # situation arose, not whether it lasted.
        self._exercised = (
            None
            if self.spec is None or self.spec.exercised is None
            else {"check": self.spec.exercised.model_dump(mode="json"), "passed": False}
        )
        if self.spec:
            for criterion in self.spec.criteria:
                self._results[criterion.id] = {
                    "template": criterion.template,
                    "required": criterion.required,
                    "check": criterion.check.model_dump(mode="json"),
                    "status": "pending",
                    "passed": None,
                    "evidence_ids": [],
                    "active": not isinstance(criterion, StateCriterion)
                    or criterion.start_on is None,
                }

    def _update(self, state: dict, records: list[dict], *, final: bool):
        # Each row is copied once, the first time it is seen, and kept: what a
        # caller does to its list afterwards does not reach the evidence, and
        # nothing here re-copies, deduplicates or re-sorts the rows already
        # held on every observation.
        for record in records:
            known = self._by_id.get(record["record_id"])
            if known is None:
                record = deepcopy(record)
                self._by_id[record["record_id"]] = record
                self._records.append(record)
                if len(self._records) > 1 and record["seq"] < self._records[-2]["seq"]:
                    self._records.sort(key=lambda row: row["seq"])
            elif known != record:
                raise ValueError(f"conflicting record id: {record['record_id']}")
        self._state = deepcopy(state)
        if self.spec is None:
            return
        if self._exercised is not None and not self._exercised["passed"]:
            self._exercised["passed"] = evaluate_check(self.spec.exercised, state, self._records)
        for criterion in self.spec.criteria:
            if not isinstance(criterion, StateCriterion):
                continue
            result = self._results[criterion.id]
            if not result["active"]:
                result["active"] = any(
                    matches_record(criterion.start_on, row) for row in self._records
                )
            if not result["active"] or (criterion.template == "at_end" and not final):
                continue
            passed = evaluate_check(criterion.check, state, self._records)
            previous = result["passed"]
            if criterion.template == "within":
                passed = passed or previous is True
            elif criterion.template == "maintain":
                passed = passed and previous is not False
            result["passed"] = passed
            result["status"] = "pass" if passed else "fail"
            if previous != passed:
                result["evidence_ids"] = [
                    row["record_id"] for row in self._records if row["seq"] == self._seq
                ]

    def observe(self, seq: int, state: dict, records: list[dict]) -> None:
        if self._sealed is not None:
            raise RuntimeError("cannot observe a sealed evaluation")
        if type(seq) is not int or seq < 0 or seq < self._seq:
            raise ValueError("observation sequence must be a non-regressing integer")
        if seq == self._seq:
            return
        self._seq = seq
        self._update(state, records, final=False)

    def snapshot(self) -> dict:
        if self._sealed is not None:
            return json.loads(self._sealed)
        return {
            "status": "unscored" if self.spec is None else "pending",
            "passed": None,
            "criteria": deepcopy(self._results),
            "exercised": deepcopy(self._exercised),
        }

    def seal(
        self,
        final_state: dict,
        records: list[dict],
        *,
        episode: str,
        day: str,
        termination: dict,
        names: dict,
    ) -> SealedBundle:
        if self._sealed is None:
            self._seq = max(self._seq, max((row["seq"] for row in records), default=-1))
            self._update(final_state, records, final=True)
            for result in self._results.values():
                if not result.pop("active"):
                    result["status"] = "not_triggered"
            summary = summarize_result(self._results, self._exercised, termination["reason"])
            bundle = {
                "status": summary["status"],
                "passed": summary["passed"],
                "criteria": self._results,
                "exercised": self._exercised,
                "spec": None if self.spec is None else self.spec.model_dump(mode="json"),
                "evidence_input": {"records": self._records, "final_state": self._state},
                "episode": episode,
                "day": day,
                "termination": termination,
                "names": names,
            }
            self._sealed = json.dumps(bundle, sort_keys=True, allow_nan=False)
        return SealedBundle.model_validate(json.loads(self._sealed))
