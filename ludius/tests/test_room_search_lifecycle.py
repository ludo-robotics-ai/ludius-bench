"""Search progress survives replanning without changing public clock ownership."""

from datetime import timedelta

import pytest
from room_search_fixtures import adjacent_world, search_world, sight_only_world
from test_doors import leaf
from test_room_navigation import sim
from test_walk import START

from ludius.house.nav import pack_sights
from ludius.house.places import Anchor
from ludius.simulator.commands import CommandPlan


@pytest.mark.parametrize(
    "progress",
    [
        {"search_entered": -0.1},
        {"search_entered": 2.1},
        {"search_coverage": ((-0.1, ("bedroom/floor-0",)),)},
        {"search_coverage": ((2.1, ("bedroom/floor-0",)),)},
    ],
)
def test_search_plan_rejects_progress_outside_duration(progress):
    with pytest.raises(ValueError, match="search progress"):
        CommandPlan(
            hops=(("hall/floor-0", 0, "floor-1"), ("hall/floor-1", 2, "floor-0")),
            outcome="not_found",
            resolution=None,
            seconds=2,
            **progress,
        )


def test_opening_blocked_entry_replans_search_clock(tmp_path):
    s = sim(tmp_path, search_world(tmp_path))
    s.scene = s.scene.model_copy(update={"closed_doors": (leaf().id,)})
    s.issue("search", {"object": "cup", "room": "bedroom"})
    s.advance(START + timedelta(seconds=1))
    s.state_transition(s.scene.model_copy(update={"closed_doors": ()}))
    assert s.scene.running[0].started_at == START
    assert s.advance().output == "not_found"
    assert s.scene.at >= START + timedelta(seconds=2.5)


def test_alternate_entry_and_stop_after_replan(tmp_path):
    s = sim(tmp_path, search_world(tmp_path, alternate=True))
    s.scene = s.scene.model_copy(update={"closed_doors": (leaf().id,)})
    command = s.issue("search", {"object": "cup", "room": "bedroom"})
    assert "hall/floor-3" in [h[0] for h in s.scene.running[0].hops]
    s.advance(START + timedelta(seconds=1.2))
    s.state_transition(s.scene.model_copy(update={"closed_doors": ()}))
    assert s.scene.running[0].started_at == START
    assert s.scene.running[0].hops[1][1] == 1.0
    s.issue("stop", {"command_id": command})
    assert s.advance().output == "success"
    s.state_transition(s.scene.model_copy(update={"closed_doors": (leaf().id,)}))
    assert s.advance().output == "failed"
    assert s.scene.at == START + timedelta(seconds=1.2)
    assert (s.scene.robot.place, s.scene.robot.at) == ("hall", "floor-1")


def test_same_room_search_and_episode_cancel(tmp_path):
    s = sim(tmp_path, adjacent_world(tmp_path))
    s.scene = s.scene.model_copy(
        update={"robot": s.scene.robot.model_copy(update={"place": "bedroom", "at": "floor-0"})}
    )
    command = s.issue("search", {"object": "cup", "room": "bedroom"})
    assert s.scene.running[0].search_entered == 0
    s.ending.ends_at = START + timedelta(seconds=0.5)
    s.advance()
    assert command in s.cancelled_command_ids
    assert not s.scene.running
    assert s.scene.at == s.ends_at


def test_passage_only_person_change_preserves_completed_coverage(tmp_path):
    from test_walk import sim as populated_sim

    s = populated_sim(tmp_path, adjacent_world(tmp_path))
    person = s.scene.people["emily"].model_copy(update={"place": None, "at": None})
    s.scene = s.scene.model_copy(update={"people": {"emily": person}})
    s.issue("search", {"object": "cup", "room": "bedroom"})
    s.advance(START + timedelta(seconds=3))
    before = {name for t, ids in s.scene.running[0].search_coverage if t <= 3 for name in ids}
    s.state_transition(
        s.scene.model_copy(
            update={
                "people": {"emily": person.model_copy(update={"place": "hall", "at": "floor-0"})}
            }
        )
    )
    after = {name for t, ids in s.scene.running[0].search_coverage if t <= 3 for name in ids}
    assert before <= after


def test_sight_change_replans_without_retroactive_credit(tmp_path):
    s = sim(tmp_path, sight_only_world(tmp_path))
    s.scene = s.scene.model_copy(update={"closed_doors": (leaf().id,)})
    s.issue("search", {"object": "cup", "room": "bedroom"})
    s.advance(START + timedelta(seconds=3))
    assert "bedroom/surface-0" not in {
        n for t, ids in s.scene.running[0].search_coverage if t <= 3 for n in ids
    }
    s.state_transition(s.scene.model_copy(update={"closed_doors": ()}))
    assert s.scene.running[0].started_at == START
    assert s.advance().output == "not_found"


def test_replan_outside_keeps_entry_and_replay_reads_only_recorded_hops(tmp_path, monkeypatch):
    import ludius.simulator.commands as commands

    w = adjacent_world(tmp_path)
    room = w.places.room("bedroom")
    room = room.model_copy(
        update={
            "anchors": (
                *room.anchors,
                Anchor(
                    name="surface-1", kind="surface", at=(0, 0.2, 0.8), clear_m=0.2, source="desk"
                ),
            )
        }
    )
    places = w.places.model_copy(update={"rooms": (w.places.room("hall"), room)})
    targets = (*w.nav.sight_targets, "bedroom/surface-1")
    sees = {s: {t for t in w.nav.sight_targets if w.nav.sees(s, t)} for s in w.spots()}
    sees["hall/floor-0"].add("bedroom/surface-1")
    w = w.model_copy(
        update={
            "places": places,
            "nav": w.nav.model_copy(
                update={"sight_targets": targets, "sights": pack_sights(sees, targets)}
            ),
        }
    )
    from test_walk import sim as populated_sim

    s = populated_sim(tmp_path, w)
    person = s.scene.people["emily"].model_copy(update={"place": None, "at": None})
    s.scene = s.scene.model_copy(update={"people": {"emily": person}})
    s.issue("search", {"object": "cup", "room": "bedroom"})
    s.advance(START + timedelta(seconds=5))
    assert (s.scene.robot.place, s.scene.robot.at) == ("hall", "floor-1")
    s.state_transition(
        s.scene.model_copy(
            update={
                "people": {"emily": person.model_copy(update={"place": "bedroom", "at": "floor-1"})}
            }
        )
    )
    running = s.scene.running[0]
    assert running.search_entered == 2
    assert all(spot.startswith("hall/") for spot, t, _ in running.hops if t >= 5)

    def forbidden(*args, **kwargs):
        raise AssertionError("replay planned")

    monkeypatch.setattr(commands.walk, "search_route", forbidden)
    command = commands.build("search", dict(running.arguments))
    reading = command.partway(s.world.topology(s.scene), running, START + timedelta(seconds=6))
    assert reading.robot.at == "floor-0"
    assert s.advance().output == "not_found"
    assert s.scene.at == START + timedelta(seconds=6)


def test_holder_leaving_replaces_stale_found_outcome(tmp_path):
    from test_walk import recorded
    from test_walk import sim as populated_sim

    from ludius.scene import ThingInScene

    s = populated_sim(
        tmp_path, search_world(tmp_path).model_copy(update={"post": recorded(["cup"])})
    )
    person = s.scene.people["emily"].model_copy(
        update={"place": "bedroom", "at": "floor-2", "holding": {"right": "cup-0"}}
    )
    s.scene = s.scene.model_copy(
        update={
            "people": {"emily": person},
            "things": {"cup-0": ThingInScene(kind="cup", place=None, at=None)},
        }
    )
    s.issue("search", {"object": "cup", "room": "bedroom"})
    assert s.scene.running[0].outcome == "success"
    s.advance(START + timedelta(seconds=1))
    s.state_transition(
        s.scene.model_copy(
            update={"people": {"emily": person.model_copy(update={"place": None, "at": None})}}
        )
    )
    assert s.advance().output == "not_found"
    assert s.scene.at == START + timedelta(seconds=2.5)


def test_closing_entry_door_keeps_elapsed_incomplete_hop_time(tmp_path):
    s = sim(tmp_path, search_world(tmp_path))
    s.issue("search", {"object": "cup", "room": "bedroom"})
    s.advance(START + timedelta(seconds=1.2))
    s.state_transition(s.scene.model_copy(update={"closed_doors": (leaf().id,)}))
    assert s.scene.running[0].started_at == START
    assert s.advance().output == "failed"
    assert s.scene.at == START + timedelta(seconds=1.7)
    assert (s.scene.robot.place, s.scene.robot.at) == ("hall", "floor-2")


def test_object_change_resets_coverage_for_reobservation(tmp_path):
    from ludius.scene import ThingInScene

    s = sim(tmp_path, adjacent_world(tmp_path))
    s.issue("search", {"object": "missing", "room": "bedroom"})
    s.advance(START + timedelta(seconds=3))
    assert any("bedroom/floor-0" in ids and t < 3 for t, ids in s.scene.running[0].search_coverage)
    s.state_transition(
        s.scene.model_copy(
            update={"things": {"cup-0": ThingInScene(kind="cup", place="bedroom", at="surface-0")}}
        )
    )
    revised = s.scene.running[0]
    assert revised.search_entered == 2
    assert all(t >= 3 for t, _ in revised.search_coverage)
    assert any("bedroom/floor-0" in ids and t > 3 for t, ids in revised.search_coverage)
    assert s.advance().output == "not_found"


def _finish_tie_world(tmp_path):
    from ludius.house.doors import Doors

    w = adjacent_world(tmp_path)
    room = w.places.room("bedroom")
    room = room.model_copy(
        update={
            "anchors": tuple(
                a.model_copy(update={"at": (2.2, 0.2, 0.8)}) if a.kind == "surface" else a
                for a in room.anchors
            )
        }
    )
    door = leaf().model_copy(
        update={
            "center": (1.5, 0, 1),
            "rooms": ("hall", "bedroom"),
            "approaches": {"hall": "hall/floor-1", "bedroom": "bedroom/floor-0"},
            "reachable": ("hall/floor-1", "bedroom/floor-0"),
        }
    )
    return w.model_copy(
        update={
            "places": w.places.model_copy(update={"rooms": (w.places.room("hall"), room)}),
            "doors": Doors(house_key="k", leaves=(door,)),
            "nav": w.nav.model_copy(update={"sight_m": 1.3}),
        }
    )


def _arrive_before_search_finish(tmp_path):
    s = sim(tmp_path, _finish_tie_world(tmp_path))
    voice = s.issue(
        "say", {"text": "one two three four five six seven eight nine ten eleven twelve thirteen"}
    )
    s.advance(START + timedelta(seconds=0.2))
    search = s.issue("search", {"object": "missing", "room": "bedroom"})
    first = s.advance()
    assert first.command_id == voice
    assert first.time == START + timedelta(seconds=5.2)
    assert (s.scene.robot.place, s.scene.robot.at) == ("hall", "floor-1")
    assert s.scene.running[0].ends_at == first.time
    assert s.scene.running[0].search_coverage[-1] == (5, ("bedroom/surface-0",))
    return s, search


def _assert_single_search_completion(s, search, tmp_path):
    import json

    assert not s.scene.running
    assert s.advance(s.scene.at + timedelta(seconds=3)) is None
    rows = [json.loads(line) for line in (tmp_path / "run.jsonl").read_text().splitlines()]
    completions = [
        row
        for row in rows
        if row.get("event", {}).get("kind") == "command_result"
        and row["event"].get("command_id") == search
    ]
    assert len(completions) == 1


def test_door_transition_at_final_arrival_preserves_inclusive_coverage(tmp_path):
    s, search = _arrive_before_search_finish(tmp_path)
    before = s.scene.running[0]
    s.state_transition(s.scene.model_copy(update={"closed_doors": (leaf().id,)}))
    revised = s.scene.running[0]
    assert revised.started_at == START + timedelta(seconds=0.2)
    assert revised.search_entered == before.search_entered == 2
    assert revised.search_coverage == before.search_coverage
    assert revised.ends_at == before.ends_at
    event = s.advance()
    assert (event.command_id, event.output, event.time) == (
        search,
        "not_found",
        START + timedelta(seconds=5.2),
    )
    assert (s.scene.robot.place, s.scene.robot.at) == ("hall", "floor-1")
    _assert_single_search_completion(s, search, tmp_path)


def test_object_transition_at_finish_resets_coverage_and_replaces_finish(tmp_path):
    from ludius.scene import ThingInScene

    s, search = _arrive_before_search_finish(tmp_path)
    s.state_transition(
        s.scene.model_copy(
            update={"things": {"cup-0": ThingInScene(kind="cup", place="bedroom", at="surface-0")}}
        )
    )
    revised = s.scene.running[0]
    assert revised.started_at == START + timedelta(seconds=0.2)
    assert revised.search_entered == 2
    assert all(t >= 5 for t, _ in revised.search_coverage)
    assert revised.search_coverage[0] == (5, ("bedroom/surface-0",))
    assert revised.ends_at == START + timedelta(seconds=7.2)
    assert s.advance(START + timedelta(seconds=5.2)) is None
    event = s.advance()
    assert (event.command_id, event.output, event.time) == (
        search,
        "not_found",
        START + timedelta(seconds=7.2),
    )
    assert (s.scene.robot.place, s.scene.robot.at) == ("bedroom", "floor-1")
    _assert_single_search_completion(s, search, tmp_path)


def test_stop_and_door_transition_at_search_finish_preserve_natural_finish(tmp_path):
    s, search = _arrive_before_search_finish(tmp_path)
    stop = s.issue("stop", {"command_id": search})
    coverage = s.scene.running[0].search_coverage
    s.state_transition(s.scene.model_copy(update={"closed_doors": (leaf().id,)}))
    assert s.scene.running[0].search_coverage == coverage
    event = s.advance()
    assert (event.command_id, event.output, event.time) == (
        search,
        "not_found",
        START + timedelta(seconds=5.2),
    )
    s.state_transition(s.scene.model_copy(update={"closed_doors": ()}))
    event = s.advance()
    assert (event.command_id, event.output, event.time) == (
        stop,
        "success",
        START + timedelta(seconds=5.2),
    )
    assert (s.scene.robot.place, s.scene.robot.at) == ("hall", "floor-1")
    _assert_single_search_completion(s, search, tmp_path)
