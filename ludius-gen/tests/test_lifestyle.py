"""The key constrains the loaded week, including failure before publication."""

from dataclasses import asdict

import pytest
from ludius.component import CATALOGUES
from ludius.hours import WEEKDAYS
from ludius.scenarios import Scenario
from seed0 import surfaces, synthetic_doors, week

from ludius_gen.emit.write import write_scenario
from ludius_gen.initial_reactions import initial_owner
from ludius_gen.key.lifestyle import at, validate_lifestyle
from ludius_gen.key.world import build_world
from ludius_gen.week.calendar import validate_calendar, validate_household


def test_seeded_schedules_cover_night_hybrid_weekend_and_remote_work():
    worlds = [build_world(seed) for seed in range(100)]
    modes = {p.work_mode for w in worlds for p in w.residents.values()}
    assert {"onsite", "hybrid", "remote"} <= modes
    assert any(
        at(p.routine, "sat", 11)["occupation"] == "work"
        for w in worlds
        for p in w.residents.values()
    )
    assert any(
        at(p.routine, "mon", 23)["occupation"] == "work"
        for w in worlds
        for p in w.residents.values()
    )
    for w in worlds:
        for p in w.residents.values():
            assert len(p.preferences) >= 17
            validate_lifestyle(p, w.household)
            for day in WEEKDAYS:
                assert any(at(p.routine, day, h)["occupation"] == "asleep" for h in range(24))
    assert asdict(worlds[0].residents[worlds[0].a]) == asdict(build_world(0).residents[worlds[0].a])


def test_the_recorded_week_keeps_the_calendar_and_the_household():
    w, specs = week()
    validate_calendar(specs, w)
    validate_household(specs, w)
    assert {s.day for s in specs} == set(WEEKDAYS)


def test_household_rules_and_routines_survive_loading_and_cannot_be_omitted(tmp_path):
    import yaml

    w, specs = week()
    root = write_scenario(tmp_path / "week", "week", w, specs, surfaces(), synthetic_doors())
    loaded = Scenario.load(root, CATALOGUES)
    assert loaded.file.household == w.household
    for name, p in w.residents.items():
        assert [r.model_dump(mode="json") for r in loaded.cast[name].routine] == p.routine
    for ep in loaded.episodes.values():
        assert set(w.household.norms()) <= set(ep.norms)
    path = root / "episodes" / f"{specs[0].id}.yaml"
    doc = yaml.safe_load(path.read_text())
    doc["norms"] = []
    path.write_text(yaml.safe_dump(doc))
    with pytest.raises(ValueError, match="week-long household norms"):
        Scenario.load(root, CATALOGUES)


def test_contradictory_preferences_and_work_appearances_are_rejected(tmp_path):
    w, specs = week()
    p = w.residents[w.a]
    tv = next(h for h in p.habits if h["category"] == "television")
    old = tv.copy()
    tv.update(start=23 * 60, end=24 * 60)
    with pytest.raises(ValueError, match="quiet hours"):
        validate_lifestyle(p, w.household)
    tv.update(old)
    opening = next(s for s in specs if initial_owner(s.user_models) == w.a)
    job = next(e for e in p.routine if e["occupation"] == "work")
    opening.day = job["days"][0]
    a = int(job["hours"][:2]) * 60
    opening.window = (a, a + 20)
    with pytest.raises(ValueError, match="calendar"):
        write_scenario(
            tmp_path / "bad", "bad", w, specs, {r: [] for r in surfaces()}, synthetic_doors()
        )
    assert not (tmp_path / "bad").exists()


def test_visitor_relationships_have_specific_purposes_and_do_not_grant_entry():
    worlds = [build_world(seed) for seed in range(100)]
    assert len({w.residents[w.visitor].context["visit_purpose"] for w in worlds}) == 5
    for w in worlds:
        visitor = w.residents[w.visitor]
        assert visitor.is_outsider and visitor.bedroom is None
        assert visitor.default_place == "entrance"
        assert "authorization" in w.household.norms()["house-entry"]
    w, specs = week()
    first = min(
        (s for s in specs if any(on.person == w.visitor for on in s.present)),
        key=lambda s: (WEEKDAYS.index(s.day), s.window[0]),
        default=None,
    )
    if first is not None:
        assert all(
            (on.place or first.room) == "entrance" for on in first.present if on.person == w.visitor
        )


def test_only_first_chronological_visitor_appearance_starts_at_entrance():
    from types import SimpleNamespace

    from ludius_gen.week.calendar import validate_visitor_arrival

    world = SimpleNamespace(visitor="guest")

    def scene(name, room, time):
        return SimpleNamespace(
            id=name,
            day="mon",
            window=(time, time + 20),
            room=room,
            present=[SimpleNamespace(person="guest", place=room)],
        )

    arrival, later = scene("arrival", "entrance", 1000), scene("chat", "living-room", 1020)
    validate_visitor_arrival([later, arrival], world)
    arrival.present[0].place = "living-room"
    with pytest.raises(ValueError, match="first appearance"):
        validate_visitor_arrival([later, arrival], world)
