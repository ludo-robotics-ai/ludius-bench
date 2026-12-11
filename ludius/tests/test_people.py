"""A routine that argues with itself, and hours that run backwards.

Both are refused at load: otherwise an unreadable entry is only checked on
days it names, and two entries covering one hour pick whichever comes first.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from ludius.people import Person, RoutineEntry

WORKDAYS = ["mon", "tue", "wed", "thu", "fri"]


def _person(**over) -> Person:
    base = dict(name="emily", avatar="Female_Adult_01", identity="Emily.")
    return Person(**{**base, **over})


def test_hours_that_do_not_run_forwards_are_refused() -> None:
    with pytest.raises(ValidationError, match="does not run forwards"):
        RoutineEntry(days=("mon",), hours="23-07", occupation="asleep")


def test_a_day_that_is_not_a_weekday_is_refused() -> None:
    with pytest.raises(ValidationError, match="weekday"):
        RoutineEntry(days=("moonday",), hours="09-18", occupation="work")


def test_an_unreadable_entry_is_caught_even_on_a_day_nobody_asks_about() -> None:
    """Checking inside `covers` would never look at an entry for an unqueried day."""
    with pytest.raises(ValidationError):
        _person(routine=[{"days": ["sun"], "hours": "18-09", "occupation": "home"}])


def test_a_routine_that_overlaps_itself_is_refused() -> None:
    with pytest.raises(ValidationError, match="overlapping"):
        _person(
            routine=[
                {"days": WORKDAYS, "hours": "09-18", "occupation": "work"},
                {"days": ["wed"], "hours": "17-20", "occupation": "home"},
            ]
        )


def test_entries_that_touch_but_do_not_overlap_are_fine() -> None:
    person = _person(
        routine=[
            {"days": WORKDAYS, "hours": "09-18", "occupation": "work"},
            {"days": WORKDAYS, "hours": "18-23", "occupation": "home", "place": "living-room"},
        ]
    )
    assert person.at("mon", 17) == (None, "work")
    assert person.at("mon", 18) == ("living-room", "home")


def test_the_same_hours_on_different_days_do_not_overlap() -> None:
    _person(
        routine=[
            {"days": WORKDAYS, "hours": "09-18", "occupation": "work"},
            {"days": ["sat", "sun"], "hours": "09-18", "occupation": "home"},
        ]
    )


def test_an_hour_no_entry_covers_falls_to_the_default() -> None:
    person = _person(
        routine=[{"days": WORKDAYS, "hours": "09-18", "occupation": "work"}],
        default_place="kitchen",
        default_occupation="home",
    )
    assert person.at("mon", 8) == ("kitchen", "home")
    assert person.at("sat", 12) == ("kitchen", "home")


def test_hours_outside_the_day_are_refused() -> None:
    """`24-25` runs forwards, but covers no hour at all, so it is refused."""
    with pytest.raises(ValidationError, match="not an hour of the day"):
        RoutineEntry(days=("mon",), hours="24-25", occupation="home")


def test_an_end_of_twenty_four_is_midnight_and_allowed() -> None:
    entry = RoutineEntry(days=("mon",), hours="22-24", occupation="asleep")
    assert entry.covers("mon", 23)


def test_two_preferences_with_one_id_are_refused() -> None:
    """The second would be unreachable through `preference()` and unremarked."""
    with pytest.raises(ValidationError, match="more than once"):
        _person(
            preferences=[
                {"id": "likes-tea", "text": "first"},
                {"id": "likes-tea", "text": "second"},
            ]
        )


def test_a_preference_that_is_not_theirs_is_a_crash_naming_what_is() -> None:
    person = _person(preferences=[{"id": "prefers-pepsi", "text": "pepsi, not cola"}])
    assert person.preference("prefers-pepsi").text == "pepsi, not cola"
    with pytest.raises(KeyError, match="prefers-pepsi"):
        person.preference("likes-jazz")
