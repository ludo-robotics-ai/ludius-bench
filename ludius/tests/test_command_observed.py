import pytest
from reaction_fixtures import END, errand_world, scene_with

from ludius.episodes.reactions import UserModel
from ludius.simulator.engine import Simulator
from ludius.simulator.log import RunLog


def runtime(tmp_path, phase, *, absent=False, command="say"):
    scene = scene_with({})
    if absent:
        person = scene.people["emily"].model_copy(update={"place": None, "at": None})
        scene = scene.model_copy(update={"people": {"emily": person}})
    model = UserModel.model_validate(
        {
            "reactions": [
                {
                    "id": "observed",
                    "on": {"kind": "robot_command_observed", "command": command, "phase": phase},
                    "response": {
                        "mode": "fixed",
                        "actions": [{"kind": "say", "text": "Stop."}],
                    },
                }
            ]
        }
    )
    sim = Simulator(
        scene,
        END,
        {"emily": model},
        RunLog(tmp_path / "run.jsonl", {}),
        world=errand_world(tmp_path),
    )
    sim.advance(until=scene.at)
    return sim


@pytest.mark.parametrize("visible", [False, True])
def test_silent_command_witnessing_uses_mesh_visibility(tmp_path, monkeypatch, visible):
    sim = runtime(tmp_path, "started", command="wave_hands")
    queries = []

    def sees(self, scene, source, target, *, body=False):
        queries.append((source, target))
        return visible

    monkeypatch.setattr(type(sim.world), "sees", sees)
    sim.issue("wave_hands", {})
    while sim.advance() is not None:
        pass
    assert queries
    assert bool(sim.reactions.uses) is visible


def test_audible_command_does_not_require_mesh_visibility(tmp_path, monkeypatch):
    sim = runtime(tmp_path, "started")

    def no_sight_query(*args, **kwargs):
        raise AssertionError("same-room speech must not use sight")

    monkeypatch.setattr(type(sim.world), "sees", no_sight_query)
    sim.issue("say", {"text": "Hello."})
    while sim.advance() is not None:
        pass
    assert sim.reactions.uses


def test_observed_start_can_interrupt_before_robot_finishes(tmp_path):
    sim = runtime(tmp_path, "started")
    command = sim.issue("say", {"text": "This is a sufficiently long unfinished robot sentence."})
    event = sim.advance()
    assert event.output["text"] == "Stop."
    assert any(c.command_id == command for c in sim.scene.running)
    sim.issue("stop", {"command_id": command})
    while sim.advance() is not None:
        pass
    utterance = next(u for u in sim.speech.utterances.values() if u.source_id == command)
    assert utterance.status == "interrupted"
    assert not any(h.get("kind") == "heard" for h in sim.reactions.history["emily"])


def test_observed_completion_is_not_a_start_or_a_cancelled_command(tmp_path):
    sim = runtime(tmp_path, "finished")
    command = sim.issue("say", {"text": "A long enough sentence to cancel before it finishes."})
    sim.issue("stop", {"command_id": command})
    while sim.advance() is not None:
        pass
    assert sim.reactions.uses == {}


@pytest.mark.parametrize("phase", ["started", "finished"])
def test_absent_person_does_not_learn_command_or_respond(tmp_path, phase):
    sim = runtime(tmp_path, phase, absent=True)
    sim.issue("say", {"text": "Hello."})
    while sim.advance() is not None:
        pass
    assert sim.reactions.uses == {}
    assert not any(
        h.get("kind") == "robot_command_observed" for h in sim.reactions.history["emily"]
    )


def test_completion_response_follows_completed_command(tmp_path):
    sim = runtime(tmp_path, "finished")
    sim.issue("say", {"text": "Hello."})
    first = sim.advance()
    assert first.command == "say" and first.output == "success"
    second = sim.advance()
    assert second.output["text"] == "Stop."
    assert second.time > first.time


@pytest.mark.parametrize("overlap", [False, True])
def test_second_request_can_begin_during_first_without_hearing_its_remainder(tmp_path, overlap):
    scene = scene_with({})
    scene = scene.model_copy(
        update={
            "people": {
                **scene.people,
                "jun": scene.people["emily"].model_copy(update={"at": "floor-3"}),
            }
        }
    )
    first = UserModel.model_validate(
        {
            "reactions": [
                {
                    "id": "first",
                    "on": {"kind": "episode_started"},
                    "response": {
                        "mode": "fixed",
                        "actions": [
                            {
                                "kind": "say",
                                "text": "Please bring the garden book over here when you have a moment.",
                            }
                        ],
                    },
                }
            ]
        }
    )
    second = UserModel.model_validate(
        {
            "reactions": [
                {
                    "id": "second",
                    "on": {"kind": "speech_started", "speaker": "emily", "heard_by": "jun"},
                    "response": {
                        "mode": "fixed",
                        "allow_overlap": overlap,
                        "actions": [{"kind": "say", "text": "And the box for me, please."}],
                    },
                }
            ]
        }
    )
    sim = Simulator(
        scene,
        END,
        {"emily": first, "jun": second},
        RunLog(tmp_path / "run.jsonl", {}),
        world=errand_world(tmp_path),
    )
    sim.advance(until=scene.at)
    if overlap:
        assert set(sim.speech.active) == {"emily", "jun"}
        onset = next(h for h in sim.reactions.history["jun"] if h.get("kind") == "speech_started")
        assert "text" not in onset
        assert not any(h.get("kind") == "heard" for h in sim.reactions.history["jun"])
    while sim.advance() is not None:
        pass
    speeches = {u.speaker: u for u in sim.speech.utterances.values()}
    assert (speeches["jun"].started_at < speeches["emily"].ends_at) is overlap


def test_progress_interruption_observes_only_spoken_prefix(tmp_path):
    from test_reactions import records

    scene = scene_with({})
    model = UserModel.model_validate(
        {
            "reactions": [
                {
                    "id": "interrupt-spoken-item",
                    "on": {"kind": "speech_progress", "speaker": "robot", "heard_by": "emily"},
                    "response": {"mode": "fixed", "actions": [{"kind": "say", "text": "Wait!"}]},
                }
            ]
        }
    )
    sim = Simulator(
        scene,
        END,
        {"emily": model},
        RunLog(tmp_path / "run.jsonl", {}),
        world=errand_world(tmp_path),
    )
    sim.advance(until=scene.at)
    command = sim.issue("say", {"text": "First ask what time the volunteer event starts."})
    event = sim.advance()
    assert event.output["text"] == "Wait!"
    assert any(c.command_id == command for c in sim.scene.running)
    progress = [
        r for r in records(sim) if r["record"] == "stimulus" and r["kind"] == "speech_progress"
    ]
    assert progress[0]["text"] == "First"
    from datetime import datetime

    assert (datetime.fromisoformat(progress[0]["at"]) - scene.at).total_seconds() == pytest.approx(
        0.4
    )
    assert "event starts" not in str(progress)
    sim.issue("stop", {"command_id": command})
    while sim.advance() is not None:
        pass
    utterance = next(u for u in sim.speech.utterances.values() if u.source_id == command)
    assert utterance.status == "interrupted"
    assert not any(
        r.get("kind") == "heard" and r.get("speaker") == "robot"
        for r in sim.reactions.history["emily"]
    )


def test_deferred_progress_expires_after_source_ends(tmp_path):
    from datetime import timedelta

    model = UserModel.model_validate(
        {
            "reactions": [
                {
                    "id": "long-opening",
                    "on": {"kind": "episode_started"},
                    "response": {
                        "mode": "fixed",
                        "actions": [
                            {
                                "kind": "say",
                                "text": "I am still explaining several things about our plans for this afternoon.",
                            }
                        ],
                    },
                },
                {
                    "id": "late-interruption",
                    "on": {"kind": "speech_progress", "speaker": "robot", "heard_by": "emily"},
                    "response": {"mode": "fixed", "actions": [{"kind": "say", "text": "Wait!"}]},
                },
            ]
        }
    )
    scene = scene_with({})
    sim = Simulator(
        scene,
        END,
        {"emily": model},
        RunLog(tmp_path / "run.jsonl", {}),
        world=errand_world(tmp_path),
    )
    sim.advance(until=scene.at)
    sim.issue("say", {"text": "One short reply."})
    sim.advance(until=scene.at + timedelta(seconds=0.5))
    assert sim.reactions.pending
    while sim.advance() is not None:
        pass
    assert "late-interruption" not in sim.reactions.uses
    assert any(
        row.get("decision") == "source_speech_ended" for row in sim.reactions.history["emily"]
    )


def test_progress_cannot_reveal_words_after_hearing_gap(tmp_path):
    from datetime import timedelta

    from test_reactions import records

    model = UserModel.model_validate(
        {
            "reactions": [
                {
                    "id": "listen",
                    "on": {"kind": "speech_progress", "speaker": "robot", "heard_by": "emily"},
                    "response": {"mode": "fixed", "actions": [{"kind": "say", "text": "Wait!"}]},
                }
            ]
        }
    )
    scene = scene_with({})
    sim = Simulator(
        scene,
        END,
        {"emily": model},
        RunLog(tmp_path / "run.jsonl", {}),
        world=errand_world(tmp_path),
    )
    sim.advance(until=scene.at)
    command = sim.issue("say", {"text": "First words then a private remainder."})
    sim.advance(until=scene.at + timedelta(seconds=0.5))
    person = sim.scene.people["emily"].model_copy(update={"place": None, "at": None})
    sim.state_transition(sim.scene.model_copy(update={"people": {"emily": person}}))
    while sim.advance() is not None:
        pass
    utterance = next(u for u in sim.speech.utterances.values() if u.source_id == command)
    assert not utterance.listeners["emily"].uninterrupted
    progress = [
        row
        for row in records(sim)
        if row.get("kind") == "speech_progress" and row.get("record") == "stimulus"
    ]
    assert all("emily" not in row["heard_by"] for row in progress if row["text"] != "First")


@pytest.mark.parametrize("robot_at,seen", [("floor-0", False), ("floor-4", True)])
def test_a_command_back_at_the_instant_it_began_is_not_seen_starting(tmp_path, robot_at, seen):
    # tue-0000-scene-02: "Put it back" fired on a pickup that came back out of
    # reach at once, and the cup was never in hand. From floor-0 the cup on
    # surface-2 is 2.5 m away; from floor-4 the same pickup takes time.
    from test_walk import START, world

    from ludius.scene import PersonInScene, RobotInScene, Scene, ThingInScene

    model = UserModel.model_validate(
        {
            "reactions": [
                {
                    "id": "correction",
                    "on": {
                        "kind": "robot_command_observed",
                        "command": "pickup",
                        "phase": "started",
                    },
                    "response": {
                        "mode": "fixed",
                        "actions": [{"kind": "say", "text": "Put it back."}],
                    },
                }
            ]
        }
    )
    emily = PersonInScene(
        avatar="Female_Adult_01",
        place="hall",
        at="floor-2",
        posture="standing",
        mood="neutral",
        occupation="home",
    )
    scene = Scene(
        at=START,
        house_key="k",
        robot=RobotInScene(place="hall", at=robot_at, facing="floor-1", holding={}),
        people={"emily": emily},
        things={"cup-0": ThingInScene(kind="cup", place="hall", at="surface-2")},
    )
    sim = Simulator(
        scene,
        END,
        {"emily": model},
        RunLog(tmp_path / "run.jsonl", {}),
        world=world(tmp_path, ["cup"]),
    )
    sim.advance(until=START)
    sim.issue("pickup", {"target": "the cup"})
    while sim.advance() is not None:
        pass
    assert bool(sim.reactions.uses) is seen


@pytest.mark.parametrize("visible", [False, True])
def test_a_silent_command_is_seen_wherever_sight_reaches(tmp_path, monkeypatch, visible):
    # Theo week block-08-pair-4-probe: Aria, 4.0 m across the open living room,
    # never saw the robot take the globe she was using. Here Emily is 3.5 m
    # down the corridor, past the old 3 m cap: sight alone decides.
    from test_walk import START, world

    from ludius.scene import PersonInScene, RobotInScene, Scene
    from ludius.simulator.perception import observes_robot_command

    w = world(tmp_path, [])
    if not visible:
        monkeypatch.setattr(
            type(w), "sees", lambda self, scene, source, target, *, body=False: False
        )
    emily = PersonInScene(
        avatar="Female_Adult_01",
        place="hall",
        at="floor-7",
        posture="standing",
        mood="neutral",
        occupation="home",
    )
    scene = Scene(
        at=START,
        house_key="k",
        robot=RobotInScene(place="hall", at="floor-0", facing="floor-1", holding={}),
        people={"emily": emily},
    )
    assert observes_robot_command(w, scene, "pickup", "emily") is visible
