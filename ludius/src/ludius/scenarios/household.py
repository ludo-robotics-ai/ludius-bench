"""A household's week-long agreements, independent of any episode."""

from functools import cache

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from ludius.component import CATALOGUES


@cache
def norm_templates() -> dict[str, str]:
    """The household norms, worded once in `catalogues/household.yaml`, with
    the policy's fields as `{placeholders}`."""
    return yaml.safe_load((CATALOGUES / "household.yaml").read_text())


class HouseholdPolicy(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    quiet_start: int = Field(ge=20, le=23)
    quiet_end: int = Field(ge=6, le=9)
    shoes: str
    guest_notice_hours: int = Field(ge=0, le=48)
    shared_meal: str
    cleanup: str

    @model_validator(mode="after")
    def _vocabulary(self):
        if self.shoes not in {"remove at entrance", "indoor shoes only"}:
            raise ValueError("unknown household footwear agreement")
        return self

    def allows_noise(self, start: int, end: int) -> bool:
        return self.quiet_end * 60 <= start < end <= self.quiet_start * 60

    def norms(self) -> dict[str, str]:
        """The catalogue's templates, filled in with this household's fields."""
        fields = self.model_dump()
        return {norm_id: text.format(**fields) for norm_id, text in norm_templates().items()}
