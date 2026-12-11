"""The scheduled week: no two scenes of a day overlap, and a replay is itself."""

from itertools import pairwise

from seed0 import week

from ludius_gen.week.calendar import validate_calendar


def test_time_distribution_and_reproducibility():
    w, specs = week()
    validate_calendar(specs, w)
    for day in {s.day for s in specs}:
        windows = sorted(s.window for s in specs if s.day == day)
        assert all(a[1] <= b[0] for a, b in pairwise(windows))
    _, again = week()
    assert [(s.id, s.day, s.window) for s in specs] == [(s.id, s.day, s.window) for s in again]
