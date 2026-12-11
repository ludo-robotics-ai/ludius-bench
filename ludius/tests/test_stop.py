"""Stopping a command, and the reading every running command gives the engine.

The two are one mechanism: at every event the engine asks each running command
what it has done so far and applies the answer; finishing is that reading at
the full duration plus the word that comes back, and stopping is the same
reading at now. `stop` is the engine's, written once — nothing about `say`
knows it can be stopped.
"""

from __future__ import annotations

from datetime import datetime

import pytest
from speech_fixtures import simple_world

from ludius.scene import PersonInScene, RobotInScene, Scene
from ludius.simulator.commands import COMMANDS, Command
from ludius.simulator.engine import BadCommand, Simulator
from ludius.simulator.log import RunLog

START = datetime(2026, 8, 24, 8, 0)
END = datetime(2026, 8, 24, 9, 0)

LONG_LINE = "this line is long enough that nobody waits for the end of it " * 3


def _sim(tmp_path) -> Simulator:
    scene = Scene(
        at=START,
        house_key="c334dde679d1c02d",
        robot=RobotInScene(place="living-room", at="floor-0", facing="floor-1"),
        people={
            "emily": PersonInScene(
                avatar="Female_Adult_01",
                place="living-room",
                at="floor-1",
                posture="standing",
                mood="neutral",
                occupation="home",
            )
        },
    )
    sim = Simulator(
        scene,
        END,
        {},
        RunLog(tmp_path / "run.jsonl", {"scenario": "test"}),
        world=simple_world(tmp_path),
    )
    assert sim.event() is None
    return sim


# -- stop ----------------------------------------------------------------------


def test_stop_ends_the_line_where_it_is(tmp_path) -> None:
    sim = _sim(tmp_path)
    said = sim.issue("say", {"text": LONG_LINE})
    stopped = sim.issue("stop", {"command_id": said})

    first = sim.advance()
    assert first.kind == "command_result" and first.command_id == stopped
    assert first.output == "success"
    assert first.time == sim.scene.at  # no time passed

    second = sim.advance()
    assert second.kind == "command_result" and second.command_id == said
    assert second.command == "say"
    assert second.output == "failed"  # cut short, the overview's own word for it
    assert second.time == first.time

    # The line's own finish was dropped: nothing else ever comes back for it.
    while (event := sim.advance()) is not None:
        assert getattr(event, "command_id", None) != said


def test_stopping_frees_the_voice_at_that_instant(tmp_path) -> None:
    sim = _sim(tmp_path)
    said = sim.issue("say", {"text": LONG_LINE})
    sim.issue("stop", {"command_id": said})
    sim.advance()  # stop's own result
    sim.advance()  # the cut line's result
    sim.issue("say", {"text": "again"})  # does not raise: the voice is free


def test_a_stop_frees_what_its_target_held_before_any_advance(tmp_path) -> None:
    """A solver that stops a line to say another does both in one turn. The
    voice is free from the stop's issue, not from the cut's event two advances
    later: waiting for that made the very next `say` a refusal (ep-2-1)."""
    sim = _sim(tmp_path)
    said = sim.issue("say", {"text": LONG_LINE})
    stopped = sim.issue("stop", {"command_id": said})
    again = sim.issue("say", {"text": "again"})  # does not raise
    # Both results still come back, in the order they always did, and the cut
    # line says why it failed: the robot stopped it itself.
    first, second = sim.advance(), sim.advance()
    assert (first.command_id, first.output) == (stopped, "success")
    assert (second.command_id, second.output, second.reason) == (said, "failed", "stopped")
    third = sim.advance()
    assert (third.command_id, third.output) == (again, "success")
    heard = [
        line
        for line in (tmp_path / "run.jsonl").read_text().splitlines()
        if '"utterance_interrupted"' in line or '"utterance_finished"' in line
    ]
    assert len(heard) == 2 and '"reason": "stop"' in heard[0]


def test_a_stop_frees_the_legs_as_it_frees_the_voice(tmp_path, monkeypatch) -> None:
    monkeypatch.setitem(COMMANDS, "creep", Creep)
    sim = _sim(tmp_path)
    crept = sim.issue("creep", {})
    sim.issue("stop", {"command_id": crept})
    sim.issue("creep", {})  # does not raise: the legs are free


def test_stop_naming_nothing_running_is_refused(tmp_path) -> None:
    sim = _sim(tmp_path)
    with pytest.raises(BadCommand, match="c9"):
        sim.issue("stop", {"command_id": "c9"})
    refusals = [
        line for line in (tmp_path / "run.jsonl").read_text().splitlines() if "refused" in line
    ]
    assert refusals, "a refusal is a thing the control system did, and the log has it"


def test_a_second_stop_on_the_same_target_is_refused_not_a_crash(tmp_path) -> None:
    """The target stays in `running` until the cut resolves, so without its own
    guard a duplicate stop passed the running-check and later crashed the
    engine looking for a finish that was already dropped."""
    sim = _sim(tmp_path)
    said = sim.issue("say", {"text": LONG_LINE})
    sim.issue("stop", {"command_id": said})
    with pytest.raises(BadCommand, match="already being stopped"):
        sim.issue("stop", {"command_id": said})
    # And the world still runs to a clean end.
    assert sim.advance().output == "success"
    assert sim.advance().output == "failed"


def test_stopping_a_stop_is_refused(tmp_path) -> None:
    """A stop is over in the same instant it is issued; there is nothing to
    stop, and trying is refused rather than reaching the duplicate's crash."""
    sim = _sim(tmp_path)
    said = sim.issue("say", {"text": LONG_LINE})
    stopping = sim.issue("stop", {"command_id": said})
    with pytest.raises(BadCommand, match="instant"):
        sim.issue("stop", {"command_id": stopping})


def test_stop_naming_a_finished_command_is_refused(tmp_path) -> None:
    sim = _sim(tmp_path)
    said = sim.issue("say", {"text": "hi"})
    sim.advance()  # the line finishes
    with pytest.raises(BadCommand):
        sim.issue("stop", {"command_id": said})


def test_a_stop_racing_the_targets_own_finish_loses_gracefully(tmp_path, monkeypatch) -> None:
    """The target can be due to finish at the very instant the stop is issued,
    and its finish holds the older queue ticket, so it resolves first — a
    normal end. The stop then finds its work already done: success, no cut,
    and above all no crash.
    """
    monkeypatch.setitem(COMMANDS, "creep", Creep)
    sim = _sim(tmp_path)
    sim.issue("creep", {})  # 10.0 s on the legs
    # A line of exactly ten seconds — 25 words at 0.4 s each — so both commands
    # end at the same instant, and the creep, issued first, resolves first.
    said = sim.issue("say", {"text": " ".join(["word"] * 25)})

    first = sim.advance()
    assert first.command == "creep"
    assert any(c.command_id == said for c in sim.scene.running)

    stopping = sim.issue("stop", {"command_id": said})
    natural = sim.advance()  # the say's own finish holds the older ticket
    assert (natural.command_id, natural.output) == (said, "success")

    late = sim.advance()  # the stop resolves after its target already ended
    assert (late.command_id, late.output) == (stopping, "success")

    # No cut ever comes for the line, and the engine runs to a clean end.
    while (event := sim.advance()) is not None:
        assert getattr(event, "command_id", None) != said


# -- the reading ---------------------------------------------------------------


class Creep(Command):
    """A test-only command that takes time and visibly moves the world part-way:
    after half its ten seconds, the robot faces the other anchor."""

    RESOURCES = frozenset({"legs"})

    def seconds(self, scene) -> float:
        return 10.0

    def partway(self, topology, running, at):
        scene = topology.scene
        if (at - running.started_at).total_seconds() >= 5.0:
            robot = scene.robot.model_copy(update={"facing": "floor-9"})
            return scene.model_copy(update={"robot": robot})
        return scene

    def finish(self, scene, running):
        return scene, "success"


def test_every_running_command_is_read_at_every_event(tmp_path, monkeypatch) -> None:
    monkeypatch.setitem(COMMANDS, "creep", Creep)
    sim = _sim(tmp_path)
    sim.issue("creep", {})
    sim.issue(
        "say",
        {
            "text": "a line that lasts a good deal longer than five seconds when it is said out loud slowly"
        },
    )

    result = sim.advance()  # the say finishing, mid-creep
    assert result.command == "say"
    # The creep was read at the say's instant — past halfway, so the world shows it.
    assert sim.scene.robot.facing == "floor-9"
    # And the creep is still running: reading is not finishing.
    assert any(c.name == "creep" for c in sim.scene.running)


def test_a_command_with_no_reading_is_not_allowed() -> None:
    class Mute(Command):
        RESOURCES = frozenset()

        def seconds(self, scene) -> float:
            return 1.0

        def finish(self, scene, running):
            return scene, "success"

    scene_less = None
    with pytest.raises(NotImplementedError):
        Mute().partway(scene_less, None, START)
