"""The block catalogue: `blocks.yaml` loaded once and held to its shape.

The catalogue is the one place the fifteen blocks, their cases, their grading
and their rubrics live; the header of `blocks.yaml` says which fields code
reads and which the model reads. Loading refuses an unknown value, a
duplicate id, a case numbered under another block, and a judged case without
a rubric.
"""

from __future__ import annotations

import hashlib
from functools import cache
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

FILE = Path(__file__).with_name("blocks.yaml")

Grading = Literal["action_state", "llm_judge"]
Counter = Literal["none", "paired"]

# The blocks code holds to rules of their own, by their code in blocks.yaml.
MEMORY = "03"
PRAGMATICS = "04"
MULTI_PARTY = "06"
NEGOTIATION = "08"
EMOTIONAL_SUPPORT = "09"
NORM_COMPLIANCE = "10"
AMBIGUOUS_INSTRUCTIONS = "13"
REPAIR = "14"
PROACTIVE_INTERVENTION = "15"


class Judge(BaseModel):
    """What a judged case must mean, and what fails it outright."""

    model_config = ConfigDict(frozen=True, extra="forbid", populate_by_name=True)

    pass_: str = Field(alias="pass", min_length=1)
    fail_if: list[str] = Field(min_length=1)


class Case(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(pattern=r"^[1-9][0-9]?-[1-9]$")
    label: str = Field(min_length=1)
    grading: Grading | None = None  # only when the case is graded unlike its block
    plant: bool = False  # needs an earlier episode that yields what it retrieves
    reactive: bool = False  # branches on the robot's reply; needs a user model
    cues: bool = False  # turns on a hidden state; needs two independent cues
    what: str = Field(min_length=1)
    robot: str = Field(min_length=1)
    example: str = Field(min_length=1)
    bad: str = Field(min_length=1)
    success: str = Field(min_length=1)
    judge: Judge | None = None


class Block(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    code: str = Field(pattern=r"^(0[1-9]|1[0-5])$")
    name: str = Field(min_length=1)
    grading: Grading
    counter: Counter
    counter_success: str | None = None  # what the counter twin must do; paired blocks only
    principle: str = Field(min_length=1)
    judge: Judge | None = None  # the block's rubric; a case may carry its own
    cases: list[Case] = Field(min_length=1)

    @model_validator(mode="after")
    def _held_together(self) -> Block:
        ids = [case.id for case in self.cases]
        if len(set(ids)) != len(ids):
            raise ValueError(f"block {self.code}: duplicate case ids {ids}")
        for case in self.cases:
            if case.id.split("-")[0] != str(int(self.code)):
                raise ValueError(
                    f"block {self.code}: case {case.id} is numbered under another block"
                )
            if self.grading_of(case) == "llm_judge" and self.rubric(case) is None:
                raise ValueError(f"block {self.code}: judged case {case.id} has no rubric")
        if (self.counter == "paired") != (self.counter_success is not None):
            raise ValueError(f"block {self.code}: counter_success goes with counter: paired")
        return self

    def case(self, case_id: str) -> Case:
        for case in self.cases:
            if case.id == case_id:
                return case
        raise KeyError(f"block {self.code} has no case {case_id!r}; its cases are {self.case_ids}")

    @property
    def case_ids(self) -> list[str]:
        return [case.id for case in self.cases]

    @property
    def reactive(self) -> bool:
        return any(case.reactive for case in self.cases)

    def grading_of(self, case: Case) -> Grading:
        return case.grading or self.grading

    def rubric(self, case: Case) -> Judge | None:
        return case.judge or self.judge


class Plant(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    judge: Judge


class Catalogue(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    source: str = Field(min_length=1)
    plant: Plant
    blocks: list[Block] = Field(min_length=1)

    @model_validator(mode="after")
    def _one_entry_per_block(self) -> Catalogue:
        codes = [block.code for block in self.blocks]
        if len(set(codes)) != len(codes):
            raise ValueError(f"duplicate block codes {codes}")
        return self

    @property
    def codes(self) -> list[str]:
        return [block.code for block in self.blocks]

    def block(self, code: str) -> Block:
        for block in self.blocks:
            if block.code == code:
                return block
        raise KeyError(f"no block {code!r}; the blocks are {self.codes}")

    def success(self, code: str, case_id: str, counter: bool) -> str:
        """The one sentence an episode's evaluation must mean."""
        block = self.block(code)
        if counter and block.counter_success is not None:
            return block.counter_success
        return block.case(case_id).success

    def rubric(
        self,
        code: str,
        case_id: str,
        *,
        kind: str,
        scene_target: str,
        scene_fail_if: list[str] | None = None,
    ) -> tuple[str, list[str]]:
        """The judge's pass sentence and fail conditions for one episode: the
        catalogue's criterion, with the scene's own semantic requirement
        appended, never a model's example reply in its place. A plant reads
        the exposure rubric whatever its block."""
        if kind == "plant":
            judge = self.plant.judge
            return judge.pass_, list(judge.fail_if)
        block = self.block(code)
        judge = block.rubric(block.case(case_id))
        if judge is None:
            raise ValueError(f"block {code} case {case_id} is not judged; give an action target")
        if not isinstance(scene_target, str) or not scene_target.strip():
            raise ValueError(
                f"block {code} case {case_id}: the judge needs a scene-specific target"
            )
        if scene_fail_if is not None and (
            not isinstance(scene_fail_if, list)
            or any(not isinstance(item, str) for item in scene_fail_if)
        ):
            raise ValueError("judge_fail_if must be a list of semantic failure conditions")
        return (
            f"{judge.pass_} Scene-specific semantic requirement (not exact wording): "
            f"{scene_target.strip()}",
            list(dict.fromkeys([*judge.fail_if, *(scene_fail_if or [])])),
        )


@cache
def catalogue() -> Catalogue:
    return Catalogue.model_validate(yaml.safe_load(FILE.read_text()))


def digest() -> str:
    """The catalogue's bytes, for the record of what a call read."""
    return hashlib.sha256(FILE.read_bytes()).hexdigest()
