"""The sealed evidence bundle: one episode's results and evidence, written once
under serve's `evaluation/` and read back by scoring."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, StrictBool


class _Sealed(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SealedCriterion(_Sealed):
    template: str
    required: StrictBool
    check: dict[str, Any]
    status: Literal["pending", "pass", "fail", "not_triggered"]
    passed: StrictBool | None
    evidence_ids: list[str]


class SealedExercised(_Sealed):
    check: dict[str, Any]
    passed: StrictBool


class EvidenceInput(_Sealed):
    records: list[dict[str, Any]]
    final_state: dict[str, Any]


class SealedBundle(_Sealed):
    episode: str
    day: str
    status: str
    passed: StrictBool | None
    criteria: dict[str, SealedCriterion]
    exercised: SealedExercised | None
    spec: dict[str, Any] | None
    evidence_input: EvidenceInput
    # How the episode ended (`TerminationCounter.result`). A `forfeit` decides
    # the episode's status; no other reason does.
    termination: dict[str, Any]
    # What the ids in the records are (`World.names`), which a judge reads beside them.
    names: dict[str, dict[str, str]]

    def document(self) -> dict:
        return self.model_dump(mode="json")

    @classmethod
    def read(cls, path: Path) -> SealedBundle:
        return cls.model_validate(json.loads(Path(path).read_text()))

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x") as stream:
            json.dump(self.document(), stream, ensure_ascii=False, sort_keys=True, indent=2)
