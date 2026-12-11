"""Authored execution budgets, independent of the calendar's reserved slot."""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, model_validator

Name = Annotated[str, Field(min_length=1, pattern=r"\S")]


class HeardTermination(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    action_ids: tuple[Name, ...] = Field(min_length=1)
    grace_seconds: int = Field(ge=0)

    @model_validator(mode="after")
    def _unique(self):
        if len(set(self.action_ids)) != len(self.action_ids):
            raise ValueError("Heard termination actions must be unique")
        return self


class Termination(BaseModel):
    """An optional episode policy with required time and command-attempt budgets."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_simulated_seconds: int = Field(gt=0)
    max_robot_commands: int = Field(gt=0)
    max_dialogue_exchanges: int | None = Field(default=None, gt=0)
    dialogue_partner: Name | None = None
    after_heard: HeardTermination | None = None
    observation_seconds: int | None = Field(default=None, gt=0)

    def validate_people(self, people):
        if self.dialogue_partner is not None and self.dialogue_partner not in people:
            raise ValueError("Termination dialogue partner is absent from the cast")

    @model_validator(mode="after")
    def _dialogue(self):
        if self.observation_seconds is not None and self.after_heard is not None:
            raise ValueError("Observation starts at scene start or after heard actions, not both")
        if (self.max_dialogue_exchanges is None) != (self.dialogue_partner is None):
            raise ValueError("Dialogue limit requires both a partner and an exchange count")
        if self.dialogue_partner == "robot":
            raise ValueError("Dialogue partner must be a person")
        return self
