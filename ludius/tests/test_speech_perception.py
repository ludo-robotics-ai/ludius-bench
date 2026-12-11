"""Geometry and half-open speech intervals, including hidden movement hops."""

from datetime import timedelta

import pytest
from hearing_fixtures import separate_listener
from reaction_fixtures import scene_with
from start_fixtures import combine_models, initial_models, runtime_models
from test_reactions import authored, records, response_uses
from test_walk import world

from ludius.episodes.model import Episode
from ludius.scene import RunningCommand
from ludius.simulator.commands import build
from ludius.simulator.engine import Simulator
from ludius.simulator.log import RunLog
from ludius.simulator.perception import hearing_between


def setup(tmp_path, *, separate=False):
    w = world(tmp_path, [])
    from sights import open_sights

    room = w.places.rooms[0]
    room = room.model_copy(
        update={
            "anchors": (
                *room.anchors,
                room.anchor("floor-7").model_copy(
                    update={"name": "floor-8", "at": (4.125, 0.125, 0.0)}
                ),
            )
        }
    )
    spots = {f"hall/{a.name}": a.at for a in room.anchors if a.kind == "floor"}
    targets, sights = open_sights(spots, [f"hall/{a.name}" for a in room.anchors])
    w = w.model_copy(
        update={
            "places": w.places.model_copy(update={"rooms": (room,)}),
            "nav": w.nav.model_copy(update={"sight_targets": targets, "sights": sights}),
        }
    )
    scene = scene_with({})
    if separate:
        w, scene = separate_listener(w, scene)
    ep = Episode.model_validate(authored())
    sim = Simulator(
        scene,
        scene.at + timedelta(minutes=1),
        runtime_models(ep.user_models),
        RunLog(tmp_path / "run.jsonl", {}),
        world=w,
    )
    sim.advance(until=scene.at + timedelta(seconds=1))
    return sim


@pytest.mark.parametrize("spot,audible", [("floor-7", True), ("floor-8", False)])
def test_three_meter_boundary_is_symmetric(tmp_path, spot, audible):
    sim = setup(tmp_path, separate=True)
    scene = sim.scene.model_copy(update={"robot": sim.scene.robot.model_copy(update={"at": spot})})
    assert hearing_between(sim.world, scene, "robot", "emily").audible is audible
    assert hearing_between(sim.world, scene, "emily", "robot").audible is audible


def test_furniture_does_not_block_same_room_hearing(tmp_path):
    sim = setup(tmp_path)
    w = sim.world
    sights = {**w.nav.sights, "hall/floor-2": "0"}
    sim.world = w.model_copy(update={"nav": w.nav.model_copy(update={"sights": sights})})
    assert hearing_between(sim.world, sim.scene, "robot", "emily").audible
    assert hearing_between(sim.world, sim.scene, "emily", "robot").audible


def schedule_walk(sim, hops):
    at = sim.scene.at
    command = build("moveto", {"object": "test route"})
    run = RunningCommand(
        command_id="test-walk",
        name="moveto",
        arguments={"object": "test route"},
        started_at=at,
        ends_at=at + timedelta(seconds=hops[-1][1]),
        resources=command.RESOURCES,
        hops=tuple((f"hall/{spot}", seconds, "floor-1") for spot, seconds in hops),
        outcome="success",
    )
    sim.scene = sim.scene.model_copy(update={"running": (*sim.scene.running, run)})
    sim.enqueue("finish", (run.command_id, run.name, command), run.ends_at)
    for _, seconds in hops[1:]:
        sim.enqueue("checkpoint", run.command_id, at + timedelta(seconds=seconds))


def test_hidden_hop_exit_and_reentry_disqualifies_hearing(tmp_path):
    sim = setup(tmp_path, separate=True)
    sim.issue("say", {"text": "one two three four five"})
    schedule_walk(sim, [("floor-2", 0), ("floor-8", 0.5), ("floor-2", 1)])
    events = []
    while (event := sim.advance()) is not None:
        events.append(event)
    assert [e.kind for e in events] == ["command_result", "command_result"]
    assert response_uses(sim) == {}
    assert any(
        r["record"] == "hearing_checkpoint" and r["first_failure_reason"] == "out_of_range"
        for r in records(sim)
    )


def test_hop_tied_with_speech_end_follows_hearing_freeze(tmp_path):
    sim = setup(tmp_path, separate=True)
    sim.issue("say", {"text": "hello"})
    ends = sim.speech.active["robot"].ends_at
    schedule_walk(sim, [("floor-2", 0), ("floor-8", (ends - sim.scene.at).total_seconds())])
    assert sim.advance().command == "say"
    assert sim.scene.robot.at == "floor-8"
    row = next(
        r for r in records(sim) if r["record"] == "utterance_finished" and r["speaker"] == "robot"
    )
    assert row["heard_by"] == ["emily"]
    # Her reply starts after the hop and is therefore not exposed to the robot.
    sim.advance()
    sim.advance()
    assert response_uses(sim) == {"reply": 1}
    replies = [
        r for r in records(sim) if r["record"] == "utterance_started" and r.get("text") == "Thanks"
    ]
    assert not replies[0]["listeners"]["robot"]["eligible_at_start"]


def test_character_pairs_share_one_canonical_baked_ray(tmp_path):
    sim = setup(tmp_path)
    scene = sim.scene.model_copy(
        update={
            "people": {
                **sim.scene.people,
                "zoe": sim.scene.people["emily"].model_copy(update={"at": "floor-3"}),
            }
        }
    )
    w = sim.world
    # Only the reverse ray is blocked, so speaker-directed queries would disagree.
    w = w.model_copy(
        update={
            "nav": w.nav.model_copy(
                update={
                    "sights": {**w.nav.sights, "hall/floor-3": "0"},
                    "edges": tuple(
                        e
                        for e in w.nav.edges
                        if abs(int(e.a.rsplit("-", 1)[1]) - int(e.b.rsplit("-", 1)[1])) == 1
                    ),
                }
            )
        }
    )
    assert hearing_between(w, scene, "emily", "zoe") == hearing_between(w, scene, "zoe", "emily")


def test_closed_door_and_tied_open_do_not_complete_unheard_line(tmp_path):
    from test_doors import leaf

    from ludius.house.doors import Doors

    sim = setup(tmp_path, separate=True)
    d = leaf().model_copy(
        update={
            "rooms": ("hall", "bedroom"),
            "center": (0.875, 0.125, 1.0),
            "approaches": {"hall": "hall/floor-2", "bedroom": "bedroom/floor-0"},
            "reachable": ("hall/floor-2", "bedroom/floor-0"),
        }
    )
    sim.world = sim.world.model_copy(update={"doors": Doors(house_key="k", leaves=(d,))})
    sim.state_transition(sim.scene.model_copy(update={"closed_doors": (d.id,)}))
    assert hearing_between(sim.world, sim.scene, "robot", "emily").reason == "occluded"
    assert hearing_between(sim.world, sim.scene, "emily", "robot").reason == "occluded"
    sim.issue("say", {"text": "hello"})
    end = sim.speech.active["robot"].ends_at
    sim.state_transition(sim.scene.model_copy(update={"at": end, "closed_doors": ()}))
    assert hearing_between(sim.world, sim.scene, "robot", "emily").audible
    assert response_uses(sim) == {}
    row = next(
        r for r in records(sim) if r["record"] == "utterance_finished" and r["speaker"] == "robot"
    )
    assert row["heard_by"] == []


def test_state_transition_logs_speech_endpoint_at_transition_time(tmp_path):
    sim = setup(tmp_path)
    sim.issue("say", {"text": "hello"})
    end = sim.speech.active["robot"].ends_at
    sim.state_transition(sim.scene.model_copy(update={"at": end}))
    row = next(
        r for r in records(sim) if r["record"] == "utterance_finished" and r["speaker"] == "robot"
    )
    assert row["at"] == str(end)


def test_same_room_hearing_does_not_require_floor_sight_rays(tmp_path):
    sim = setup(tmp_path)
    from ludius.simulator.perception import hearing_between

    room = sim.world.places.rooms[0]
    a = room.anchor("surface-0").model_copy(update={"at": (100.0, 0.0, 1.0)})
    room = room.model_copy(
        update={"anchors": tuple(a if x.name == a.name else x for x in room.anchors)}
    )
    w = sim.world.model_copy(
        update={"places": sim.world.places.model_copy(update={"rooms": (room,)})}
    )
    person = sim.scene.people["emily"]
    scene = sim.scene.model_copy(
        update={
            "people": {
                "emily": person.model_copy(update={"at": "surface-0"}),
                "zoe": person.model_copy(update={"at": "surface-1"}),
            }
        }
    )
    assert hearing_between(w, scene, "emily", "zoe").audible


@pytest.mark.parametrize("speech_first", [False, True])
def test_walk_behind_furniture_preserves_same_room_hearing(tmp_path, speech_first):
    from test_walk import sim as walk_sim

    w = world(tmp_path, ["sofa"])
    w = w.model_copy(
        update={
            "nav": w.nav.model_copy(
                update={
                    "sights": {**w.nav.sights, "hall/floor-3": "0"},
                    "edges": tuple(
                        e
                        for e in w.nav.edges
                        if abs(int(e.a.rsplit("-", 1)[1]) - int(e.b.rsplit("-", 1)[1])) == 1
                    ),
                }
            )
        }
    )
    sim = walk_sim(tmp_path, w, robot_at="floor-2")
    sim.advance(until=sim.scene.at + timedelta(seconds=1))
    if speech_first:
        sim.issue("say", {"text": " ".join(["word"] * 100)})
    sim.issue("moveto", {"object": "the sofa"})
    if not speech_first:
        sim.issue("say", {"text": " ".join(["word"] * 100)})
    while sim.advance() is not None:
        pass
    row = next(
        r for r in records(sim) if r["record"] == "utterance_finished" and r["speaker"] == "robot"
    )
    assert row["heard_by"] == ["emily"]
    assert row["listeners"]["emily"]["first_failure_reason"] is None


def test_character_speech_completion_names_exact_eligible_listeners(tmp_path):
    sim = setup(tmp_path)
    from ludius.episodes.reactions import UserModel

    scene = sim.scene.model_copy(
        update={
            "people": {
                **sim.scene.people,
                "zoe": sim.scene.people["emily"].model_copy(update={"at": "floor-3"}),
            }
        }
    )
    model = UserModel.model_validate(
        {
            "reactions": [
                {
                    "id": "zoe-answer",
                    "on": {"kind": "speech_finished", "speaker": "emily", "heard_by": "zoe"},
                    "response": {
                        "mode": "fixed",
                        "actions": [{"kind": "say", "text": "I heard you"}],
                    },
                }
            ]
        }
    )
    other = Simulator(
        scene,
        sim.ends_at,
        runtime_models(
            combine_models(
                initial_models(person="emily", text="hello", emotion="neutral"), {"zoe": model}
            )
        ),
        RunLog(tmp_path / "other.jsonl", {}),
        world=sim.world,
    )
    assert other.advance().output["text"] == "hello"
    assert other.advance().output["text"] == "I heard you"
    completed = [
        r for r in records(other) if r["record"] == "stimulus" and r["kind"] == "speech_finished"
    ]
    assert completed[0]["speaker"] == "emily"
    assert set(completed[0]["heard_by"]) == {"robot", "zoe"}
    assert any(
        r.get("kind") == "heard" and r["text"] == "hello" for r in other.reactions.history["zoe"]
    )


@pytest.mark.parametrize("speaker", ["robot", "emily"])
def test_episode_end_freezes_interrupted_hearing_before_tied_hop(tmp_path, speaker):
    sim = setup(tmp_path)
    text = "one two three four five six seven eight"
    if speaker == "robot":
        sim.issue("say", {"text": text})
    else:
        sim._start_speech("emily", text, "neutral", "test-character-line")
    sim.ending.ends_at = sim.scene.at + timedelta(seconds=0.5)
    schedule_walk(sim, [("floor-2", 0), ("floor-8", 0.5), ("floor-2", 1)])
    while sim.advance() is not None:
        pass
    row = next(
        r
        for r in records(sim)
        if r["record"] == "utterance_interrupted" and r["speaker"] == speaker
    )
    listener = "emily" if speaker == "robot" else "robot"
    assert row["reason"] == "episode_end"
    assert row["listeners"][listener]["uninterrupted"]
    assert row["listeners"][listener]["first_failure_at"] is None
    assert listener in row["heard_by"]
    assert sim.scene.robot.at == "floor-8"
    assert not any(r["record"] == "hearing_checkpoint" for r in records(sim))
