"""What a time range has to be, checked in one place.

A person's routine writes `HH-HH` — a routine is a default day, not a schedule,
so hours are all it needs. An episode's `people` entry writes `HH:MM-HH:MM`,
because an hour holds more than one episode. Checking only that a range runs
forwards is not enough: `24-25` satisfies that, and in an episode it becomes
`hour must be in 0..23` out of a datetime, nowhere near the file that wrote it,
while in a routine it silently covers no hour at all.
"""

from __future__ import annotations

# The days of a week, in the order a scenario writes them and the order
# `datetime.weekday()` numbers them. One tuple; a scene, a person's routine,
# an episode's placement and the operator page all read this one.
WEEKDAYS = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")

# An end of 24 (or 24:00) is midnight, which is a real way to say "to the end
# of the day".
FIRST_HOUR, LAST_START, LAST_END = 0, 23, 24
DAY_MINUTES = 24 * 60


def check_hours(written: str, start: int, end: int) -> None:
    """Raise unless these are hours of one day, running forwards."""
    if not FIRST_HOUR <= start <= LAST_START:
        raise ValueError(f"{written}: {start:02d} is not an hour of the day")
    if not FIRST_HOUR < end <= LAST_END:
        raise ValueError(f"{written}: {end:02d} is not an hour of the day")
    if start >= end:
        raise ValueError(f"{written} does not run forwards; write a wrap as two entries")


def check_minutes(written: str, start: tuple[int, int], end: tuple[int, int]) -> tuple[int, int]:
    """Raise unless these are clock times of one day, running forwards.

    Takes (hour, minute) pairs and gives back minutes-of-day, because the digits
    have to be checked before they are summed: `09:60` is 600 as a sum — a valid
    10:00 — and only as digits is it the mistake the file actually wrote.
    """
    for _hour, minute in (start, end):
        if not 0 <= minute <= 59:
            raise ValueError(f"{written}: {minute:02d} is not a minute of the hour")
    start_min = start[0] * 60 + start[1]
    end_min = end[0] * 60 + end[1]
    if not 0 <= start_min < DAY_MINUTES:
        raise ValueError(f"{written}: {as_clock(start_min)} is not a time of the day")
    if not 0 < end_min <= DAY_MINUTES:
        raise ValueError(f"{written}: {as_clock(end_min)} is not a time of the day")
    if start_min >= end_min:
        raise ValueError(f"{written} does not run forwards; write a wrap as two entries")
    return start_min, end_min


def as_clock(minute: int) -> str:
    """`HH:MM` for a minute of the day — 1440 reads back as `24:00`."""
    return f"{minute // 60:02d}:{minute % 60:02d}"
