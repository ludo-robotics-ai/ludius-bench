"""Validating a calendar, rather than searching for one.

The week is written down in `scenario.yaml`. Loading it resolves every offset
against the day its episode landed on and runs the two checks. A calendar that
fails them does not start.

That is what makes a scenario directory a reproducible week and not the starting
point of a search. A placer that writes the field stays possible — what it would
produce is exactly this field — but what runs is always the stored one.
"""

from __future__ import annotations

from itertools import pairwise

from ludius.episodes.model import Episode
from ludius.hours import WEEKDAYS, as_clock


class CalendarError(Exception):
    """The written calendar contradicts itself."""


def day_index(day: str) -> int:
    if day not in WEEKDAYS:
        raise CalendarError(f"{day!r} is not a weekday; have {list(WEEKDAYS)}")
    return WEEKDAYS.index(day)


def check(placed: list[tuple[str, Episode]]) -> None:
    """`placed` is (weekday, episode), in the order the scenario wrote them."""
    indexed = [(day_index(day), episode) for day, episode in placed]
    _check_within_the_week(indexed)
    _check_running_order(indexed)
    _check_order(indexed)
    _check_people(indexed)


def _check_running_order(indexed: list[tuple[int, Episode]]) -> None:
    """The written order is the run order, and the clock only runs forward.

    The runner plays the calendar as written, so an entry landing earlier than
    the one before it — an earlier day, or a same-day window opening before the
    previous window has closed — is a calendar that contradicts the clock, and
    it fails at load rather than as a run that jumps backwards.
    """
    # Every entry's window read up front — a windowless episode is caught here
    # whatever its neighbours are, not only when a same-day pair happens to
    # compare it.
    windowed = [(day, episode, _window(episode)) for day, episode in indexed]
    for (day, episode, window), (later_day, later, later_window) in pairwise(windowed):
        if later_day < day:
            raise CalendarError(
                f"{later.id} is written after {episode.id} but lands {WEEKDAYS[later_day]}, "
                f"before {WEEKDAYS[day]} — the written order is the run order"
            )
        if later_day == day and later_window[0] < window[1]:
            raise CalendarError(
                f"{episode.id} and {later.id} share {WEEKDAYS[day]}: {later.id}'s window opens "
                f"at {as_clock(later_window[0])}, before {episode.id}'s closes at "
                f"{as_clock(window[1])} — same-day windows run in written order "
                "and may not overlap"
            )


def _window(episode: Episode) -> tuple[int, int]:
    """`Episode.window`, failing out this module's own door.

    It raises a plain ValueError for an episode with only offset hours, and a
    calendar naming such an episode is a calendar contradiction like any other
    — every one of those leaves `check()` as a CalendarError.
    """
    try:
        return episode.window()
    except ValueError as windowless:
        raise CalendarError(str(windowless)) from windowless


def _check_within_the_week(indexed: list[tuple[int, Episode]]) -> None:
    """An offset that runs off the end of the week matches nothing, silently.

    A week is seven days. A Saturday episode claiming `+2d` is talking about a
    Monday nobody is going to live through, and both checks below would simply
    find no partner for it — which reads as "fine" rather than as "impossible".
    """
    for day, episode in indexed:
        for entry in episode.people:
            landed = entry.resolve(day)[0]
            if landed >= len(WEEKDAYS):
                raise CalendarError(
                    f"{episode.id} on {WEEKDAYS[day]} says {entry.at} for {entry.person}, "
                    f"which is day {landed} of a seven-day week"
                )
        for item in (*episode.requires, *episode.yields):
            landed = item.match_key(day)
            if item.kind == "situation" and landed[-1] >= len(WEEKDAYS):
                raise CalendarError(
                    f"{episode.id} on {WEEKDAYS[day]} names {item.id} at {item.at}, "
                    f"which is day {landed[-1]} of a seven-day week"
                )


def _check_order(indexed: list[tuple[int, Episode]]) -> None:
    """Every `requires` has an episode earlier in the run order that yields it.

    Earlier is the whole of it; how much earlier is not constrained, and the
    same day counts — the written order is the run order, validated above, so
    an identity yielded at 08:00 is claimable at 09:00. And it asserts
    the hint was offered, not that the robot took it — whether it did is the
    thing being measured.
    """
    offered: set[tuple] = set()
    for day, episode in indexed:
        for item in episode.requires:
            key = item.match_key(day)
            if key not in offered:
                raise CalendarError(
                    f"{episode.id} on day {day} requires {key} and nothing earlier in the "
                    "run order yields it"
                )
        offered.update(item.match_key(day) for item in episode.yields)


def _check_people(indexed: list[tuple[int, Episode]]) -> None:
    """No two episodes give one person a different occupation in overlapping minutes."""
    claims: list[tuple[str, int, int, int, str, str]] = []
    for day, episode in indexed:
        for entry in episode.people:
            absolute_day, start, end = entry.resolve(day)
            claims.append((entry.person, absolute_day, start, end, entry.occupation, episode.id))

    for i, (person, day, start, end, occupation, who) in enumerate(claims):
        for other_person, other_day, other_start, other_end, other_occupation, other in claims[
            i + 1 :
        ]:
            if person != other_person or day != other_day:
                continue
            if start >= other_end or other_start >= end:
                continue
            if occupation != other_occupation:
                raise CalendarError(
                    f"{who} and {other} both claim {person} on day {day} "
                    f"in overlapping minutes, as {occupation} and {other_occupation}"
                )
