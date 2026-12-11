"""The house's devices: eleven hub calls and the vacuum.

A hub call holds nothing and lands its change at finish; a room
the house lacks, or a device the room lacks, is refused at issue with the
reason. The vacuum is timed like a handover — the machine's whole drive is
decided at issue, the view derives where it stands, and the one scene write is
the room's spills emptying at VACUUM_CLEANS_AT_S.
"""

from __future__ import annotations

import json
from datetime import timedelta

import pytest
from test_walk import START, corridor, sim, world

from ludius.scene import (
    VACUUM_APPEARS_AT_S,
    VACUUM_CLEANS_AT_S,
    VACUUM_LEAVES_AT_S,
    VACUUM_LEG_S,
    VACUUM_SECONDS,
    RoomState,
    Spill,
)
from ludius.simulator.commands import (
    COMMANDS,
    CURTAIN_SECONDS,
    SWITCH_SECONDS,
    RoomCommand,
    Vacuum,
    command_schemas,
    vacuum_legs,
)
from ludius.simulator.engine import BadCommand, ResourceHeld

HUB = (
    "open_curtains",
    "close_curtains",
    "lights_on",
    "lights_off",
    "tv_on",
    "tv_off",
    "speaker_on",
    "speaker_off",
    "heating_on",
    "cooling_on",
    "climate_off",
)


def _sim(tmp_path, **hall):
    s = sim(tmp_path, world(tmp_path, []))
    s.scene = s.scene.model_copy(update={"rooms": {"hall": RoomState(**hall)}})
    return s


def _at(s, seconds: float):
    s.advance(until=START + timedelta(seconds=seconds))
    assert s.scene.at == START + timedelta(seconds=seconds)
    return s.scene


# -- the schema ------------------------------------------------------------------


def test_every_device_command_takes_the_room_and_nothing_else() -> None:
    schemas = command_schemas()
    for name in (*HUB, "vacuum"):
        assert set(schemas[name]["properties"]) == {"room"}, name
        assert schemas[name]["required"] == ["room"], name
    assert all(issubclass(COMMANDS[name], RoomCommand) for name in HUB)
    assert COMMANDS["vacuum"] is Vacuum


def test_hub_calls_hold_nothing_and_the_vacuum_holds_itself() -> None:
    assert all(not COMMANDS[name].RESOURCES for name in HUB)
    assert {"vacuum"} == Vacuum.RESOURCES


# -- hub calls -------------------------------------------------------------------


def test_a_hub_call_switches_the_room_at_finish(tmp_path) -> None:
    s = _sim(tmp_path, tv="off")
    s.issue("tv_on", {"room": "hall"})
    assert s.scene.rooms["hall"].tv == "off"  # nothing until the hub confirms
    result = s.advance()
    assert result.kind == "command_result" and result.command == "tv_on"
    assert result.output == "success"
    assert (s.scene.at - START).total_seconds() == SWITCH_SECONDS
    assert s.scene.rooms["hall"].tv == "on"


@pytest.mark.parametrize(
    ("name", "field", "before", "after", "seconds"),
    [
        ("open_curtains", "curtains", "closed", "open", CURTAIN_SECONDS),
        ("close_curtains", "curtains", "open", "closed", CURTAIN_SECONDS),
        ("lights_off", "lights", "on", "off", SWITCH_SECONDS),
        ("lights_on", "lights", "off", "on", SWITCH_SECONDS),
        ("tv_off", "tv", "on", "off", SWITCH_SECONDS),
        ("speaker_on", "speaker", "off", "on", SWITCH_SECONDS),
        ("speaker_off", "speaker", "on", "off", SWITCH_SECONDS),
        ("heating_on", "climate", "off", "heating", SWITCH_SECONDS),
        ("cooling_on", "climate", "heating", "cooling", SWITCH_SECONDS),
        ("climate_off", "climate", "cooling", "off", SWITCH_SECONDS),
    ],
)
def test_each_hub_call_sets_its_field(tmp_path, name, field, before, after, seconds) -> None:
    s = _sim(tmp_path, **{field: before})
    s.issue(name, {"room": "hall"})
    assert s.advance().output == "success"
    assert getattr(s.scene.rooms["hall"], field) == after
    assert (s.scene.at - START).total_seconds() == seconds


@pytest.mark.parametrize(
    ("name", "field", "held"), [("lights_on", "lights", "on"), ("speaker_off", "speaker", "off")]
)
def test_naming_a_state_the_room_already_holds_succeeds_and_spends_the_span(
    tmp_path, name, field, held
) -> None:
    s = _sim(tmp_path, **{field: held})
    s.issue(name, {"room": "hall"})
    assert s.advance().output == "success"
    assert getattr(s.scene.rooms["hall"], field) == held
    assert (s.scene.at - START).total_seconds() == SWITCH_SECONDS


@pytest.mark.parametrize(
    ("name", "hall", "says"),
    [
        ("tv_on", {"tv": None}, "hall has no television"),
        ("close_curtains", {"curtains": None}, "hall has no curtains"),
        ("open_curtains", {"curtains": None}, "hall has no curtains"),
    ],
)
def test_a_device_the_room_lacks_is_refused_with_the_reason(tmp_path, name, hall, says) -> None:
    s = _sim(tmp_path, **hall)
    with pytest.raises(BadCommand, match=says):
        s.issue(name, {"room": "hall"})
    assert s.scene.at == START and s.scene.running == ()
    # Refused, not failed: no id was spent on it — the first id is still c1.
    assert s.issue("say", {"text": "hi"}) == "c1"


@pytest.mark.parametrize("name", [*HUB, "vacuum"])
def test_a_room_the_house_lacks_is_refused_by_name(tmp_path, name) -> None:
    s = _sim(tmp_path)
    with pytest.raises(BadCommand, match=r"no room 'lounge' in house k; have \('hall',\)"):
        s.issue(name, {"room": "lounge"})
    assert s.scene.running == ()


def test_a_refusal_is_logged_with_its_reason(tmp_path) -> None:
    s = _sim(tmp_path, tv=None)
    with pytest.raises(BadCommand):
        s.issue("tv_on", {"room": "hall"})
    rows = [json.loads(line) for line in (tmp_path / "run.jsonl").read_text().splitlines()]
    refused = [row for row in rows if row.get("record") == "refused"]
    assert len(refused) == 1 and "hall has no television" in json.dumps(refused[0])


def test_hub_calls_overlap_each_other_and_the_body(tmp_path) -> None:
    s = _sim(tmp_path, tv="off")
    s.issue("lights_off", {"room": "hall"})
    s.issue("tv_on", {"room": "hall"})
    s.issue("say", {"text": "lights going off"})
    s.issue("moveto", {"room": "hall"})
    assert {c.name for c in s.scene.running} == {"lights_off", "tv_on", "say", "moveto"}
    assert s.scene_observation()["busy"] == ["legs", "voice"]


@pytest.mark.parametrize("gap", [0.0, 0.5])
@pytest.mark.parametrize(
    ("first", "last", "field", "kept"),
    [
        ("open_curtains", "close_curtains", "curtains", "closed"),
        ("close_curtains", "open_curtains", "curtains", "open"),
        ("heating_on", "cooling_on", "climate", "cooling"),
    ],
)
def test_the_call_issued_last_on_one_device_is_the_state_kept(
    tmp_path, gap, first, last, field, kept
) -> None:
    s = _sim(tmp_path, curtains="open")
    ids = [s.issue(first, {"room": "hall"})]
    _at(s, gap)
    ids.append(s.issue(last, {"room": "hall"}))
    results = [s.advance(), s.advance()]
    assert [(e.command_id, e.output) for e in results] == [(i, "success") for i in ids]
    assert getattr(s.scene.rooms["hall"], field) == kept


def test_a_device_never_has_calls_of_two_spans() -> None:
    # What makes "issued last" and "finished last" the same call.
    spans: dict[str, set[float]] = {}
    for name in HUB:
        spans.setdefault(COMMANDS[name].DEVICE, set()).add(COMMANDS[name].SPAN)
    assert all(len(seconds) == 1 for seconds in spans.values()), spans


def test_a_stopped_hub_call_changes_nothing_and_comes_back_failed(tmp_path) -> None:
    s = _sim(tmp_path, curtains="open")
    closing = s.issue("close_curtains", {"room": "hall"})
    _at(s, 2.0)
    s.issue("stop", {"command_id": closing})
    results = {e.command_id: e.output for e in (s.advance(), s.advance())}
    assert results[closing] == "failed"
    assert s.scene.rooms["hall"].curtains == "open"
    assert (s.scene.at - START).total_seconds() == 2.0


def test_a_room_change_is_logged_as_an_effect(tmp_path) -> None:
    s = _sim(tmp_path, tv="off")
    s.issue("tv_on", {"room": "hall"})
    s.advance()
    rows = [json.loads(line) for line in (tmp_path / "run.jsonl").read_text().splitlines()]
    effects = [row for row in rows if row.get("record") == "effect_applied"]
    assert len(effects) == 1
    assert effects[0]["effect"]["rooms"]["hall"]["from"]["tv"] == "off"
    assert effects[0]["effect"]["rooms"]["hall"]["to"]["tv"] == "on"


# -- the vacuum ------------------------------------------------------------------


def test_the_vacuum_drives_to_the_spill_first_then_the_rest_of_the_floor(tmp_path) -> None:
    s = _sim(tmp_path, spills=(Spill(liquid="coffee", at="floor-4"),))
    s.issue("vacuum", {"room": "hall"})
    (running,) = s.scene.running
    assert running.hops is None and running.vacuum is not None
    anchors = [anchor for anchor, _ in running.vacuum]
    seconds = [at for _, at in running.vacuum]
    assert len(running.vacuum) == (VACUUM_CLEANS_AT_S - VACUUM_APPEARS_AT_S) // VACUUM_LEG_S
    assert seconds == [VACUUM_APPEARS_AT_S + i * VACUUM_LEG_S for i in range(len(anchors))]
    # Appears on the most open spot and heads for the spill by the shortest
    # chain of edges — the corridor's edges skip a spot, so two legs — before
    # any spot beyond it; then the rest of the floor.
    assert anchors[0] == "floor-0"
    assert anchors.index("floor-4") == 2
    assert anchors.index("floor-4") < min(anchors.index(f"floor-{i}") for i in (5, 6, 7))
    assert set(anchors) == {f"floor-{i}" for i in range(8)}
    assert running.ends_at == START + timedelta(seconds=VACUUM_SECONDS)


def test_the_vacuum_is_drawn_from_the_running_command_and_cleans_at_its_instant(tmp_path) -> None:
    s = _sim(tmp_path, spills=(Spill(liquid="coffee", at="floor-4"),))
    s.issue("vacuum", {"room": "hall"})
    assert _at(s, VACUUM_APPEARS_AT_S - 1).view().vacuum is None
    assert _at(s, VACUUM_APPEARS_AT_S).view().vacuum == ("hall", "floor-0")
    assert _at(s, VACUUM_APPEARS_AT_S + VACUUM_LEG_S + 1).view().vacuum == ("hall", "floor-1")
    before = _at(s, VACUUM_CLEANS_AT_S - 1)
    assert before.rooms["hall"].spills != () and before.view().vacuum is not None
    assert _at(s, VACUUM_CLEANS_AT_S).rooms["hall"].spills == ()
    assert _at(s, VACUUM_LEAVES_AT_S - 1).view().vacuum is not None
    assert _at(s, VACUUM_LEAVES_AT_S).view().vacuum is None
    result = s.advance()
    assert result.command == "vacuum" and result.output == "success"
    assert s.scene.at == START + timedelta(seconds=VACUUM_SECONDS)
    assert s.scene.running == ()


def test_the_vacuum_queues_a_checkpoint_at_every_leg_and_instant(tmp_path) -> None:
    s = _sim(tmp_path, spills=(Spill(liquid="milk", at="floor-2"),))
    s.issue("vacuum", {"room": "hall"})
    (running,) = s.scene.running
    queued = sorted(d.at for d in s._due if d.what == "checkpoint")
    expected = sorted(START + timedelta(seconds=t) for t in running.checkpoints())
    assert queued == expected
    assert START + timedelta(seconds=VACUUM_CLEANS_AT_S) in queued
    assert START + timedelta(seconds=VACUUM_LEAVES_AT_S) in queued


def test_a_second_vacuum_anywhere_is_refused_while_one_runs(tmp_path) -> None:
    s = _sim(tmp_path)
    s.issue("vacuum", {"room": "hall"})
    with pytest.raises(ResourceHeld, match="vacuum"):
        s.issue("vacuum", {"room": "hall"})
    s.issue("lights_off", {"room": "hall"})
    assert s.scene_observation()["busy"] == ["vacuum"]


def test_a_vacuum_stopped_before_it_cleans_leaves_the_spill_and_the_picture(tmp_path) -> None:
    s = _sim(tmp_path, spills=(Spill(liquid="cola", at="floor-1"),))
    vacuuming = s.issue("vacuum", {"room": "hall"})
    assert _at(s, 100.0).view().vacuum is not None
    s.issue("stop", {"command_id": vacuuming})
    results = {e.command_id: e.output for e in (s.advance(), s.advance())}
    assert results[vacuuming] == "failed"
    assert s.scene.rooms["hall"].spills == (Spill(liquid="cola", at="floor-1"),)
    assert s.scene.view().vacuum is None and s.scene.running == ()


def test_a_vacuum_stopped_after_it_cleans_keeps_the_floor_clean(tmp_path) -> None:
    s = _sim(tmp_path, spills=(Spill(liquid="cola", at="floor-1"),))
    vacuuming = s.issue("vacuum", {"room": "hall"})
    _at(s, VACUUM_CLEANS_AT_S + 5)
    s.issue("stop", {"command_id": vacuuming})
    results = {e.command_id: e.output for e in (s.advance(), s.advance())}
    assert results[vacuuming] == "success"
    assert s.scene.rooms["hall"].spills == ()


def test_a_vacuum_on_a_clean_room_runs_its_span_and_succeeds(tmp_path) -> None:
    s = _sim(tmp_path)
    s.issue("vacuum", {"room": "hall"})
    result = s.advance()
    assert result.output == "success"
    assert (s.scene.at - START).total_seconds() == VACUUM_SECONDS


def test_the_vacuum_never_drives_where_no_edge_leads() -> None:
    places, nav = corridor()
    hall = places.room("hall")
    # Cut the corridor after floor-2: the spill at floor-5 is on a pocket.
    joined = {"hall/floor-0", "hall/floor-1", "hall/floor-2"}
    cut = nav.model_copy(
        update={"edges": tuple(e for e in nav.edges if e.a in joined and e.b in joined)}
    )
    legs = vacuum_legs(hall, cut, RoomState(spills=(Spill(liquid="tea", at="floor-5"),)))
    assert {anchor for anchor, _ in legs} == {"floor-0", "floor-1", "floor-2"}
    assert len(legs) == 14


def test_a_room_with_one_reachable_spot_keeps_the_machine_there() -> None:
    places, nav = corridor()
    still = nav.model_copy(update={"edges": ()})
    legs = vacuum_legs(places.room("hall"), still, RoomState())
    assert legs == (("floor-0", VACUUM_APPEARS_AT_S),)
