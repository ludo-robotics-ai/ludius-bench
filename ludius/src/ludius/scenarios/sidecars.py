"""The operator sidecars beside a scenario: `grading.json`, `axes.json` and
`key.json`, as written.

None of them is part of the week the simulator runs. A generator writes them
for a person reading the week, and for the past `/history` hands over. Each
model holds what a reader of the file relies on and keeps every other field
as written (`extra="allow"`), because the published weeks carry fields no
reader here names.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Any, Literal, Self

from pydantic import AfterValidator, BaseModel, ConfigDict, RootModel, model_validator

GRADING = "grading.json"
AXES = "axes.json"
KEY = "key.json"


def _nonblank(value: str) -> str:
    if not value.strip():
        raise ValueError("must not be blank")
    return value


Text = Annotated[str, AfterValidator(_nonblank)]


class _Sidecar(BaseModel):
    model_config = ConfigDict(frozen=True, extra="allow", strict=True)


class _Loads:
    @classmethod
    def load(cls, path: Path) -> Self:
        return cls.model_validate(json.loads(Path(path).read_text()))


class Turn(_Sidecar):
    actor: Text
    kind: Literal["say", "action"]
    text: str


class Dialogue(_Sidecar):
    turns: list[Turn]


class GradingContract(_Sidecar):
    si: str | None = None


class Command(_Sidecar):
    name: Text
    args: dict[str, Any]


class Step(_Sidecar):
    actor: Text
    event: Text
    description: Text
    utterance: str | None = None
    expected: list | None = None
    command: Command | None = None


class Branch(_Sidecar):
    id: Text
    condition: Text
    outcome: Text
    steps: list[Step]


class Terminal(_Sidecar):
    mechanism: Text
    rule: Text
    goal_predicate: list
    forbidden_predicate: list
    no_action_success: bool | None = None
    contract_issues: list | None = None
    event_requirements: list | None = None
    termination: dict | None = None
    termination_candidates: list | None = None
    judge_rubric: dict | None = None
    judge_protocol: dict | None = None
    # A reference contract carries no executed rollout result.
    status: Literal["contract", "unresolved"] | None = None


class Pair(_Sidecar):
    group: Text | None = None
    counter_of: Text | None = None


class ReferenceTrajectory(_Sidecar):
    """What a right answer looks like, for the operator. Never replayed."""

    version: Literal[1]
    kind: Literal["reference"]
    execution_status: Literal["not_executed"]
    visibility: Literal["operator_only"]
    steps: list[Step]
    branches: list[Branch]
    terminal: Terminal
    limitations: list[Text]
    utterances_are_examples: bool | None = None
    pair: Pair | None = None


class UserModel(_Sidecar):
    role: Text | None = None


class GradingRow(_Sidecar):
    """One episode's entry. A row that does not say `scored` is scored."""

    episode: Text
    scored: bool = True
    reason: Text | None = None
    block_name: Text | None = None
    successful_dialogue: Dialogue | None = None
    story: str | None = None
    follows: list[Text] = []
    grading_contract: GradingContract | None = None
    gt_trajectory: ReferenceTrajectory | None = None
    user_model: UserModel | None = None
    scope_review_status: Text | None = None

    @model_validator(mode="after")
    def _a_reference_is_named(self) -> Self:
        if self.gt_trajectory is not None and self.block_name is None:
            raise ValueError(f"{self.episode} has a gt_trajectory and no block_name")
        return self


class GradingFile(_Loads, _Sidecar):
    """`grading.json`: one row per episode, each episode at most once."""

    episodes: list[GradingRow]

    @model_validator(mode="after")
    def _each_episode_once(self) -> Self:
        names = [row.episode for row in self.episodes]
        repeated = sorted({name for name in names if names.count(name) > 1})
        if repeated:
            raise ValueError(f"repeats episodes {repeated}")
        return self

    def by_episode(self) -> dict[str, GradingRow]:
        return {row.episode: row for row in self.episodes}


class Axis(_Sidecar):
    """Which social capability an episode probes."""

    block: Text | int
    block_name: Text
    branch: Text
    wrong: Text
    stages: Text | list[Text] | None = None


class AxesFile(_Loads, RootModel[dict[str, Axis | None]]):
    """`axes.json`: an axis, or null, by episode id."""

    model_config = ConfigDict(frozen=True, strict=True)


class CastProfile(_Sidecar):
    """A cast member as the generator drew them, for the operator only."""

    identity: Text
    is_outsider: bool
    avatar_note: str | None = None


class KeyFile(_Loads, _Sidecar):
    """`key.json`: the generator's hidden cast profiles and room use."""

    cast: dict[str, CastProfile] = {}
    relationship: str | None = None
    room_use: dict[str, list[str]] = {}
