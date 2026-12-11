"""The clock, the queue and the one guard, driven by hand."""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest
from pydantic import ValidationError
from speech_fixtures import simple_world
from start_fixtures import combine_models, initial_models, runtime_models

from ludius.episodes.reactions import UserModel
from ludius.scene import PersonInScene, RobotInScene, Scene
from ludius.simulator.commands import utterance_seconds
from ludius.simulator.engine import BadCommand, ResourceHeld, Simulator
from ludius.simulator.events import CommandResult, Trigger
from ludius.simulator.log import RunLog

START = datetime(2026, 8, 24, 8, 0)
END = datetime(2026, 8, 24, 9, 0)
REPLY = "oh — hello. I did not know you could talk."


OPENING = "Hi — I'm Emily."


def _sim(
    tmp_path, *, emily_place: str = "living-room", models=None, opens=None, log=None
) -> Simulator:
    scene = Scene(
        at=START,
        house_key="c334dde679d1c02d",
        robot=RobotInScene(place="living-room", at="floor-0", facing="floor-1"),
        people={
            "emily": PersonInScene(
                avatar="Female_Adult_01",
                place=emily_place,
                at="floor-1",
                posture="standing",
                mood="neutral",
                occupation="home",
            )
        },
    )
    if opens is None:
        opens = initial_models(person="emily", text=OPENING, emotion="neutral")
    if models is None:
        models = {
            "emily": UserModel.model_validate(
                {
                    "reactions": [
                        {
                            "id": "reply",
                            "on": {
                                "kind": "speech_finished",
                                "speaker": "robot",
                                "heard_by": "emily",
                            },
                            "response": {
                                "mode": "fixed",
                                "actions": [{"kind": "say", "text": REPLY, "emotion": "joy"}],
                            },
                        }
                    ]
                }
            )
        }
    return Simulator(
        scene,
        END,
        runtime_models(combine_models(opens, models)),
        RunLog(tmp_path / "run.jsonl", {"scenario": "test"}) if log is None else log,
        world=simple_world(tmp_path),
    )


def _running(tmp_path, **kw) -> Simulator:
    """Command/clock tests start silently at the authored initial time."""
    return _sim(tmp_path, opens={}, **kw)


def test_an_episode_begins_speaking_without_disclosing_the_sentence(tmp_path):
    sim = _sim(tmp_path)
    assert sim.event() is None
    end = START + timedelta(seconds=utterance_seconds(OPENING))
    assert sim.scene.people["emily"].speaking_until == end
    event = sim.advance()
    assert event.trigger == "speech"
    assert event.output["text"] == OPENING
    assert event.time == end


def test_the_initial_line_does_not_trigger_her_own_reply(tmp_path):
    sim = _sim(tmp_path)
    assert sim.advance().output["text"] == OPENING
    assert sim.advance() is None
    assert sim.reactions.uses == {"initial-instruction": 1}


def test_the_introduction_exchange(tmp_path):
    sim = _sim(tmp_path)
    sim.advance()
    at = sim.scene.at
    sim.issue("say", {"text": "good morning, I am the robot"})
    first = sim.advance()
    assert (first.command, first.output) == ("say", "success")
    assert first.time == at + timedelta(seconds=utterance_seconds("good morning, I am the robot"))
    second = sim.advance()
    assert second.output == {
        "text": REPLY,
        "speaker": "emily",
    }
    assert second.time == first.time + timedelta(seconds=utterance_seconds(REPLY))
    assert sim.scene.people["emily"].speaking_until == second.time
    assert sim.scene.people["emily"].mood == "joy"
    assert sim.advance() is None


def test_saying_nothing_produces_no_reply(tmp_path):
    sim = _sim(tmp_path)
    opening = sim.advance()
    assert sim.advance() is None
    assert sim.event() == opening


def test_out_of_earshot_she_does_not_hear_it(tmp_path) -> None:
    sim = _running(tmp_path, emily_place="kitchen")
    sim.issue("say", {"text": "good morning"})
    assert isinstance(sim.advance(), CommandResult)
    assert sim.advance() is None


def test_a_line_that_would_finish_after_the_hours_never_comes_back(tmp_path) -> None:
    """The episode owns 08:00-09:00. A line that runs past it is left unfinished,
    and the log shows it issued with no result rather than a result in an hour
    the episode does not own."""
    import json

    sim = _running(tmp_path)
    sim.scene = sim.scene.model_copy(update={"at": END - timedelta(seconds=5)})
    sim.issue("say", {"text": " ".join(["word"] * 200)})  # 80 s of talking
    assert sim.advance() is None
    assert sim.scene.at == END
    # Nothing will happen, so nothing is pending: reaching the end interrupted
    # the unfinished command and emptied the queue.
    assert sim.pending == 0
    assert sim.advance() is None and sim.pending == 0

    # The claim above, actually read off the log rather than assumed.
    records = [json.loads(line) for line in sim.log.path.read_text().splitlines()]
    # The opening trigger is on the line between them: it happened, and the
    # command that never came back was issued after it.
    assert [r["record"] for r in records if r["record"] in {"run", "event", "issued"}] == [
        "run",
        "issued",
    ]
    assert next(r for r in records if r["record"] == "issued")["command_id"] == "c1"


def test_the_voice_is_held_and_does_not_queue(tmp_path) -> None:
    sim = _running(tmp_path)
    sim.issue("say", {"text": "one"})
    with pytest.raises(ResourceHeld):
        sim.issue("say", {"text": "two"})


def test_the_voice_frees_when_the_line_is_out(tmp_path) -> None:
    sim = _running(tmp_path)
    sim.issue("say", {"text": "one"})
    sim.advance()
    sim.issue("say", {"text": "two"})  # no raise


def test_a_reaction_use_limit_fires_once(tmp_path) -> None:
    sim = _running(tmp_path)
    sim.advance(until=START + timedelta(seconds=2))
    sim.issue("say", {"text": "hello"})
    assert isinstance(sim.advance(), CommandResult)
    assert isinstance(sim.advance(), Trigger)
    sim.advance(until=sim.scene.at + timedelta(seconds=20))
    sim.issue("say", {"text": "hello again"})
    assert isinstance(sim.advance(), CommandResult)
    assert sim.advance() is None
    assert sim.reactions.uses == {"reply": 1}


def test_reading_the_scene_moves_no_clock(tmp_path) -> None:
    sim = _running(tmp_path)
    sim.issue("say", {"text": "hello"})
    before = sim.scene.at
    for _ in range(5):
        sim.scene_observation()
        sim.event()
    assert sim.scene.at == before


def test_a_line_with_no_words_is_refused_without_spending_an_id(tmp_path) -> None:
    """A single space must fail the argument check, not the timing: failing
    after the id is taken leaves the gap the two counters exist to avoid."""
    sim = _running(tmp_path)
    with pytest.raises(BadCommand):
        sim.issue("say", {"text": "   "})
    assert sim.issue("say", {"text": "hello"}) == "c1"


def test_a_beat_line_with_no_words_is_refused_at_load(tmp_path) -> None:
    """A beat is validated when the scenario loads, so this is refused there
    rather than inside advance(), mid-run."""
    with pytest.raises(ValidationError):
        runtime_models(initial_models(person="emily", text="   ", emotion="joy"))


def test_an_unknown_command_is_a_crash_not_a_shrug(tmp_path) -> None:
    sim = _running(tmp_path)
    with pytest.raises(BadCommand):
        sim.issue("teleport", {"to": "kitchen"})


def test_every_refusal_is_in_the_log(tmp_path) -> None:
    """A scorer reads the log and nothing else.

    A refusal that raised before anything was written would mean a control
    system that spent its turn firing commands the world would not start left a
    log identical to one that sat still — and the scorer would read the second.
    No `command_id` on any of them: none of these commands ran.
    """
    import json

    sim = _running(tmp_path)
    sim.issue("say", {"text": "one"})
    with pytest.raises(ResourceHeld):
        sim.issue("say", {"text": "two"})
    with pytest.raises(BadCommand):
        sim.issue("teleport", {"to": "kitchen"})
    with pytest.raises(BadCommand):
        sim.issue("say", {"text": "   "})

    records = [json.loads(line) for line in sim.log.path.read_text().splitlines()]
    refused = [r for r in records if r["record"] == "refused"]
    assert not [r for r in records if r["record"] == "runtime_error"]
    assert [r["command"] for r in refused] == ["say", "teleport", "say"]
    assert "voice" in refused[0]["why"]
    assert [r["arguments"] for r in refused] == [
        {"text": "two"},
        {"to": "kitchen"},
        {"text": "   "},
    ]
    assert all("command_id" not in r for r in refused)
    # The clock did not move for any of them, and the first command still holds.
    assert all(r["at"] == START.isoformat() for r in refused)
    assert [c.command_id for c in sim.scene.running] == ["c1"]


def test_issue_bug_is_a_runtime_error_not_a_refusal(tmp_path, monkeypatch) -> None:
    import json

    class BrokenCommand:
        RESOURCES = frozenset()

        def plan(self, scene, world):
            raise RuntimeError("plan broke")

    monkeypatch.setattr("ludius.simulator.engine.core.build", lambda *_: BrokenCommand())
    sim = _running(tmp_path)
    with pytest.raises(RuntimeError, match="plan broke"):
        sim.issue("say", {"text": "hello"})

    records = [json.loads(line) for line in sim.log.path.read_text().splitlines()]
    assert not [r for r in records if r["record"] == "refused"]
    failures = [r for r in records if r["record"] == "runtime_error"]
    assert len(failures) == 1
    assert failures[0]["operation"] == "issue"


def test_a_value_error_past_the_refusals_is_a_runtime_error(tmp_path, monkeypatch) -> None:
    import json

    class BrokenSeconds:
        RESOURCES = frozenset()

        def plan(self, scene, world):
            return None

        def seconds(self, scene):
            raise ValueError("seconds broke")

    monkeypatch.setattr("ludius.simulator.engine.core.build", lambda *_: BrokenSeconds())
    sim = _running(tmp_path)
    with pytest.raises(ValueError, match="seconds broke"):
        sim.issue("say", {"text": "hello"})

    records = [json.loads(line) for line in sim.log.path.read_text().splitlines()]
    assert not [r for r in records if r["record"] == "refused"]
    assert [r["operation"] for r in records if r["record"] == "runtime_error"] == ["issue"]


def test_a_line_with_no_words_has_no_length() -> None:
    with pytest.raises(ValueError):
        utterance_seconds("   ")


def test_the_floor_covers_a_one_word_line() -> None:
    assert utterance_seconds("hi") == 0.8
    assert utterance_seconds("one two three four five six") == pytest.approx(2.4)


def test_two_simulators_on_one_log_never_repeat_an_id(tmp_path) -> None:
    log = RunLog(tmp_path / "shared.jsonl", {})
    first = _sim(tmp_path, log=log)
    assert first.advance().event_id == "e1"
    first.issue("say", {"text": "hello"})
    said = first.advance()
    assert (said.event_id, said.command_id) == ("e2", "c1")

    (tmp_path / "second").mkdir()
    second = _sim(tmp_path / "second", log=log)
    opening = second.advance()
    assert opening.event_id == "e3"  # continuing, not a second e1
    second.issue("say", {"text": "back again"})
    assert second.advance().command_id == "c2"


def test_a_runtime_row_spells_a_clock_value_and_holds_nothing_else_unknown(tmp_path) -> None:
    import json

    log = RunLog(tmp_path / "run.jsonl", {})
    log.record_runtime(dict(record="episode_ended", at=START))
    assert json.loads(log.path.read_text().splitlines()[-1])["at"] == "2026-08-24 08:00:00"
    with pytest.raises(TypeError, match="set"):
        log.record_runtime(dict(record="episode_ended", at=START, people={"emily"}))


# -- advance(until=...) — the brake ------------------------------------------------


def test_advance_until_parks_the_clock_and_consumes_nothing(tmp_path) -> None:
    s = _running(tmp_path)
    s.issue("say", {"text": "one two three four five"})
    assert s.advance(until=START + timedelta(seconds=1)) is None
    assert s.scene.at == START + timedelta(seconds=1)
    # The declined event was not consumed: the next advance still returns it.
    assert s.advance().command == "say"


def test_an_event_due_exactly_at_until_wins_the_tie(tmp_path) -> None:
    s = _running(tmp_path)
    s.issue("say", {"text": "one two three four five"})
    due = s.scene.running[0].ends_at
    event = s.advance(until=due)
    assert event is not None and event.command == "say"


def test_until_never_parks_past_the_hours(tmp_path) -> None:
    s = _running(tmp_path)
    assert s.advance(until=END + timedelta(hours=1)) is None
    assert s.scene.at == END


def test_until_before_the_clock_is_refused(tmp_path) -> None:
    s = _running(tmp_path)
    with pytest.raises(ValueError, match="before the clock"):
        s.advance(until=START - timedelta(seconds=1))
    import json

    records = [json.loads(line) for line in s.log.path.read_text().splitlines()]
    assert not [r for r in records if r["record"] == "runtime_error"]
