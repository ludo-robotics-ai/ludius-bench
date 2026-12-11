"""Domain stimuli come from actual completed physical transitions."""

from datetime import timedelta

import pytest
from reaction_fixtures import END, errand_world, scene_with
from start_fixtures import runtime_models
from test_doors import leaf
from test_reactions import authored, records, response_completed, response_uses

from ludius.episodes.model import Episode
from ludius.house.doors import Doors
from ludius.house.places import Room
from ludius.scene import ThingInScene
from ludius.simulator.engine import Simulator
from ludius.simulator.log import RunLog
from ludius.things.looks import KindLook


def receipt_sim(tmp_path):
    data = authored()
    data["user_models"]["emily"]["reactions"][0]["on"] = {
        "kind": "character_received_object",
        "character": "emily",
        "thing_kind": "cup",
    }
    ep = Episode.model_validate(data)
    scene = scene_with({}).model_copy(
        update={"things": {"cup-0": ThingInScene(kind="cup", place=None, at=None)}}
    )
    scene = scene.model_copy(
        update={"robot": scene.robot.model_copy(update={"holding": {"right": "cup-0"}})}
    )
    sim = Simulator(
        scene,
        END,
        runtime_models(ep.user_models),
        RunLog(tmp_path / "run.jsonl", {}),
        world=errand_world(tmp_path),
    )
    sim.advance(until=scene.at + timedelta(seconds=1))
    return sim


@pytest.mark.parametrize("stop_after", [False, True])
def test_receipt_occurs_at_transfer_even_if_command_stops(tmp_path, stop_after):
    sim = receipt_sim(tmp_path)
    cid = sim.issue("handover", {"target": "emily"})
    running = sim.scene.running[0]
    midpoint = running.started_at + (running.ends_at - running.started_at) / 2
    if stop_after:
        event = sim.advance(until=midpoint)
        assert event is None
        assert sim.speech.active["emily"].text == "Thanks"
        assert sim.speech.active["emily"].started_at == midpoint
    else:
        assert sim.advance(until=midpoint - timedelta(microseconds=1)) is None
    sim.issue("stop", {"command_id": cid})
    while sim.advance() is not None:
        pass
    stimuli = [
        r
        for r in records(sim)
        if r["record"] == "stimulus" and r["kind"] == "character_received_object"
    ]
    assert len(stimuli) == int(stop_after)
    if stop_after:
        assert stimuli[0]["object_id"] == "cup-0"
        assert stimuli[0]["thing_kind"] == "cup"
        assert sim.scene.people["emily"].holding == {"right": "cup-0"}
    assert any(
        r["record"] == "event"
        and r["event"].get("command_id") == cid
        and r["event"]["output"] == ("success" if stop_after else "failed")
        for r in records(sim)
    )


def test_normal_receipt_does_not_repeat_on_command_finish(tmp_path):
    sim = receipt_sim(tmp_path)
    sim.issue("handover", {"target": "emily"})
    assert sim.advance().output["text"] == "Thanks"
    assert sim.advance().output == "success"
    sim.advance()
    assert (
        len(
            [
                r
                for r in records(sim)
                if r["record"] == "stimulus" and r["kind"] == "character_received_object"
            ]
        )
        == 1
    )


def test_receipt_is_transferred_kind_not_existing_inventory(tmp_path):
    sim = receipt_sim(tmp_path)
    sim.world = sim.world.model_copy(
        update={
            "kind_looks": {**sim.world.kind_looks, "jar": KindLook(label="jar", looks="A jar.")}
        }
    )
    person = sim.scene.people["emily"].model_copy(update={"holding": {"left": "cup-0"}})
    sim.scene = sim.scene.model_copy(
        update={
            "things": {**sim.scene.things, "jar-0": ThingInScene(kind="jar", place=None, at=None)},
            "people": {"emily": person},
            "robot": sim.scene.robot.model_copy(update={"holding": {"right": "jar-0"}}),
        }
    )
    sim.issue("handover", {"target": "emily"})
    assert sim.advance().output == "success"
    assert sim.advance() is None
    assert response_uses(sim) == {}
    stimuli = [
        r
        for r in records(sim)
        if r["record"] == "stimulus" and r["kind"] == "character_received_object"
    ]
    assert [(r["object_id"], r["thing_kind"]) for r in stimuli] == [("jar-0", "jar")]


def knock_sim(tmp_path):
    data = authored()
    data["user_models"]["emily"]["reactions"][0]["on"] = {
        "kind": "robot_knock_finished",
        "room_id": "bedroom",
    }
    ep = Episode.model_validate(data)
    w = errand_world(tmp_path)
    bedroom = Room(name="bedroom", floor_area_m2=10.0, anchors=w.places.rooms[0].anchors)
    d = leaf().model_copy(
        update={
            "rooms": ("hall", "bedroom"),
            "center": (0.875, 0.125, 1.0),
            "approaches": {"hall": "hall/floor-2", "bedroom": "bedroom/floor-1"},
            "reachable": ("hall/floor-2", "bedroom/floor-1"),
        }
    )
    w = w.model_copy(
        update={
            "places": w.places.model_copy(update={"rooms": (*w.places.rooms, bedroom)}),
            "doors": Doors(house_key="k", leaves=(d,)),
        }
    )
    from sights import open_sights

    from ludius.house.nav import Edge, pack_card_sight_samples

    targets, sights = open_sights(
        w.spots(),
        [f"{r.name}/{a.name}" for r in w.places.rooms for a in r.anchors]
        + [c.id for c in w.objects.cards],
    )
    card_targets = tuple(card.id for card in w.objects.cards)
    samples = pack_card_sight_samples(
        {spot: {target: 0b111111 for target in card_targets} for spot in w.spots()},
        card_targets,
    )
    w = w.model_copy(
        update={
            "nav": w.nav.model_copy(
                update={
                    "sight_targets": targets,
                    "sights": sights,
                    "card_sight_samples": samples,
                    "edges": (
                        *w.nav.edges,
                        Edge(a="bedroom/floor-1", b="hall/floor-2", d_m=0.5),
                    ),
                }
            )
        }
    )
    scene = scene_with({})
    scene = scene.model_copy(
        update={
            "closed_doors": (d.id,),
            "people": {"emily": scene.people["emily"].model_copy(update={"place": "bedroom"})},
        }
    )
    sim = Simulator(
        scene, END, runtime_models(ep.user_models), RunLog(tmp_path / "run.jsonl", {}), world=w
    )
    sim.advance(until=scene.at + timedelta(seconds=1))
    return sim


@pytest.mark.parametrize("stopped", [False, True])
def test_closed_door_knock_routes_to_occupant_only_on_success(tmp_path, stopped):
    sim = knock_sim(tmp_path)
    cid = sim.issue("knock", {})
    if stopped:
        sim.issue("stop", {"command_id": cid})
    while sim.advance() is not None:
        pass
    assert sim.reactions.uses.get("reply", 0) == int(not stopped)
    stimuli = [
        r for r in records(sim) if r["record"] == "stimulus" and r["kind"] == "robot_knock_finished"
    ]
    assert len(stimuli) == int(not stopped)
    if stimuli:
        assert stimuli[0]["door_id"] == leaf().id
        assert stimuli[0]["command_id"] == cid


def test_action_error_is_logged_and_raised(tmp_path, monkeypatch):
    sim = receipt_sim(tmp_path)

    def fail(sequence, engine, stimuli):
        raise RuntimeError("action execution failed")

    monkeypatch.setattr("ludius.simulator.character_actions.start", fail)
    sim.issue("handover", {"target": "emily"})
    with pytest.raises(RuntimeError, match="action execution failed"):
        sim.advance()
    assert not response_completed(sim)
    assert not sim.reactions.busy
    assert any(r["record"] == "action_failed" for r in records(sim))
    assert any(r["record"] == "runtime_error" for r in records(sim))
