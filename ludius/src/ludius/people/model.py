"""What a person is made of. Never who any particular person is.

Two halves, as the overview has them. What they are like holds all week; how
they are changes through it. Preferences are written here and nowhere else — an
episode that turns on one refers to it by name rather than restating it, so two
episodes cannot describe the same person two ways.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ludius.hours import WEEKDAYS, check_hours
from ludius.scene import Mood, Occupation


class Preference(BaseModel):
    """A taste, a constraint, or a rule about how the robot should behave.

    An episode names the `id`. The `text` is here so the log and a person model
    have the words, and so that nothing has to restate them.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(pattern=r"^[a-z0-9-]+$")
    # Not a length that feeds a clock, but a preference of spaces is as
    # meaningless as a line of them and just as easy to write by accident.
    text: str = Field(min_length=1, pattern=r"\S")


class RoutineEntry(BaseModel):
    """Where somebody is, and what they are in the middle of, by default.

    Hours are `HH-HH` on the named days. An entry that wraps midnight is written
    as two, because one that wraps is read wrong by somebody eventually.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    days: tuple[str, ...]
    hours: str = Field(pattern=r"^\d{2}-\d{2}$")
    occupation: Occupation
    activity: str = ""
    place: str | None = None

    @model_validator(mode="after")
    def _readable(self) -> RoutineEntry:
        # Checked here rather than in `covers`, where an entry that is only ever
        # asked about on days it does not name would never be checked at all.
        unknown = [d for d in self.days if d not in WEEKDAYS]
        if unknown:
            raise ValueError(f"{unknown} are not weekdays")
        check_hours(self.hours, *self.span())
        return self

    def span(self) -> tuple[int, int]:
        start, end = (int(p) for p in self.hours.split("-"))
        return start, end

    def covers(self, day: str, hour: int) -> bool:
        start, end = self.span()
        return day in self.days and start <= hour < end


class Person(BaseModel):
    """One member of a scenario's cast."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(pattern=r"^[a-z0-9-]+$")
    avatar: str
    # Name, appearance, who they are to the others.
    identity: str = Field(min_length=1, pattern=r"\S")
    preferences: tuple[Preference, ...] = ()
    routine: tuple[RoutineEntry, ...] = ()
    # Where they are and what they are doing when no routine entry covers the
    # hour. The world honours this the same way it honours the routine.
    default_place: str | None = None
    default_occupation: Occupation = "home"
    default_posture: Literal["standing", "sitting", "lying", "wheelchair"] = "standing"
    default_mood: Mood = "neutral"

    @model_validator(mode="after")
    def _the_routine_does_not_argue_with_itself(self) -> Person:
        """Two entries covering one hour would silently pick whichever came first."""
        for i, entry in enumerate(self.routine):
            for other in self.routine[i + 1 :]:
                shared = set(entry.days) & set(other.days)
                if not shared:
                    continue
                (a_start, a_end), (b_start, b_end) = entry.span(), other.span()
                if a_start < b_end and b_start < a_end:
                    raise ValueError(
                        f"{self.name}'s routine has {entry.hours} and {other.hours} "
                        f"overlapping on {sorted(shared)}"
                    )
        return self

    @model_validator(mode="after")
    def _preference_ids_are_unique(self) -> Person:
        """Two with one id would leave the second unreachable and unremarked."""
        seen = [p.id for p in self.preferences]
        twice = sorted({i for i in seen if seen.count(i) > 1})
        if twice:
            raise ValueError(f"{self.name} lists {twice} more than once")
        return self

    def preference(self, preference_id: str) -> Preference:
        for p in self.preferences:
            if p.id == preference_id:
                return p
        raise KeyError(
            f"{self.name} has no preference {preference_id!r}; "
            f"have {[p.id for p in self.preferences]}"
        )

    def at(self, day: str, hour: int) -> tuple[str | None, Occupation]:
        """Where this person is and what they are doing, by routine alone."""
        if day not in WEEKDAYS:
            raise ValueError(f"{day!r} is not a weekday")
        for entry in self.routine:
            if entry.covers(day, hour):
                return entry.place, entry.occupation
        return self.default_place, self.default_occupation
