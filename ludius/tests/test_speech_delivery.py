"""The solver receives complete speech at an uninterrupted audible end, and the
words it heard, marked `heard: partway`, when it lost the speaker partway; a
line waits while someone else it can hear has the turn."""

from datetime import timedelta

import pytest
from hearing_fixtures import separate_listener
from reaction_fixtures import END, START, errand_world, scene_with
from start_fixtures import combine_models, initial_models, runtime_models
from test_reactions import records

from ludius.episodes.termination import HeardTermination, Termination
from ludius.simulator.engine import Simulator
from ludius.simulator.log import RunLog


def make(tmp_path, *, ends_at=END):
    return Simulator(
        scene_with({}),
        ends_at,
        runtime_models(
            combine_models(
                initial_models(person="emily", text="one two three", emotion="neutral"), {}
            )
        ),
        RunLog(tmp_path / "run.jsonl", {}),
        world=errand_world(tmp_path),
    )


def test_start_does_not_disclose_full_text_and_finish_delivers_once(tmp_path):
    sim = make(tmp_path)
    assert sim.event() is None
    ends = sim.speech.active["emily"].ends_at
    assert sim.advance(until=ends - timedelta(microseconds=1)) is None
    event = sim.advance(until=ends)
    assert event.trigger == "speech"
    assert event.output["text"] == "one two three"
    assert event.time == ends
    assert sim.advance(until=ends) is None
    assert (
        len(
            [
                r
                for r in records(sim)
                if r["record"] == "event" and r["event"].get("trigger") == "speech"
            ]
        )
        == 1
    )


def test_episode_end_before_finish_never_delivers_sentence(tmp_path):
    sim = make(tmp_path, ends_at=START + timedelta(seconds=0.1))
    assert sim.event() is None
    assert sim.advance() is None
    assert any(r["record"] == "utterance_interrupted" for r in records(sim))


@pytest.mark.parametrize(
    "seconds,expected", [(0.1, ""), (0.4, "one"), (0.79, "one"), (0.8, "one two")]
)
def test_interruption_records_only_completed_words(tmp_path, seconds, expected):
    sim = make(tmp_path, ends_at=START + timedelta(seconds=seconds))
    assert sim.advance() is None
    ended = next(r for r in records(sim) if r["record"] == "utterance_interrupted")
    assert ended["spoken_text"] == expected
    assert ended["heard_text"]["robot"] == expected


def test_inaudible_checkpoint_is_not_repaired_by_returning(tmp_path, monkeypatch):
    import ludius.simulator.speech as speech
    from ludius.simulator.perception import HearingResult

    sim = make(tmp_path)
    actual = speech.hearing_between
    monkeypatch.setattr(speech, "hearing_between", lambda *args: HearingResult(False, "occluded"))
    sim.advance(until=START + timedelta(seconds=0.1))
    monkeypatch.setattr(speech, "hearing_between", actual)
    assert sim.advance() is None


def test_a_line_the_robot_lost_partway_is_the_words_it_heard(tmp_path, monkeypatch):
    import ludius.simulator.speech as speech
    from ludius.simulator.perception import HearingResult

    sim = make(tmp_path)
    ends = sim.speech.active["emily"].ends_at
    sim.advance(until=START + timedelta(seconds=0.8))
    monkeypatch.setattr(
        speech, "hearing_between", lambda *args: HearingResult(False, "out_of_range")
    )
    # Hearing is measured at the world's checkpoints; this one finds it lost.
    assert sim.advance(until=START + timedelta(seconds=0.81)) is None
    event = sim.advance(until=ends)
    assert (event.trigger, event.time) == ("speech", ends)
    assert event.output == {"text": "one two", "speaker": "emily", "heard": "partway"}


def test_normal_finish_wins_exact_episode_boundary(tmp_path):
    sim = make(tmp_path)
    ends = sim.speech.active["emily"].ends_at
    sim.ending.ends_at = ends
    event = sim.advance()
    assert event.time == ends
    assert event.output["text"] == "one two three"
    assert sim.advance() is None


@pytest.mark.parametrize("obstruction", ["distance", "door"])
def test_real_hearing_gap_suppresses_character_delivery_even_after_return(tmp_path, obstruction):
    from test_doors import leaf
    from test_people_prompts import far_world

    from ludius.house.doors import Doors

    world, scene = separate_listener(far_world(tmp_path), scene_with({}))
    door = leaf().model_copy(
        update={
            "rooms": ("hall", "bedroom"),
            "center": (0.875, 0.125, 1.0),
            "approaches": {"hall": "hall/floor-2", "bedroom": "bedroom/floor-0"},
            "reachable": ("hall/floor-2", "bedroom/floor-0"),
        }
    )
    if obstruction == "door":
        world = world.model_copy(update={"doors": Doors(house_key="k", leaves=(door,))})
    sim = Simulator(
        scene,
        END,
        runtime_models(initial_models("emily", "one two three four five")),
        RunLog(tmp_path / "run.jsonl", {}),
        world=world,
    )
    sim.advance(until=START + timedelta(seconds=0.1))
    before = sim.scene
    blocked = (
        before.model_copy(update={"robot": before.robot.model_copy(update={"at": "floor-8"})})
        if obstruction == "distance"
        else before.model_copy(update={"closed_doors": (door.id,)})
    )
    sim.state_transition(blocked)
    sim.advance(until=START + timedelta(seconds=0.2))
    sim.state_transition(before.model_copy(update={"at": sim.scene.at}))
    assert sim.advance() is None
    line = next(iter(sim.speech.utterances.values()))
    assert line.status == "finished"
    assert not line.listeners["robot"].uninterrupted
    assert line.listeners["robot"].first_failure_reason == (
        "out_of_range" if obstruction == "distance" else "occluded"
    )


def two_speakers(
    tmp_path, emily_lines, on, *, before=(), allow_overlap=False, mina_reply=None, termination=None
):
    """Mina, beside Emily, opens; Emily does `before`, then says her lines in
    one go on `on`, and Mina, given `mina_reply`, says it the moment Emily
    finishes."""
    scene = scene_with({})
    scene = scene.model_copy(
        update={
            "people": {
                **scene.people,
                "mina": scene.people["emily"].model_copy(
                    update={"avatar": "Female_Adult_05", "at": "floor-3"}
                ),
            }
        }
    )
    emily = {
        "emily": {
            "reactions": [
                {
                    "id": "emily-lines",
                    "on": {"kind": on, "speaker": "mina", "heard_by": "emily"},
                    "response": {
                        "mode": "fixed",
                        "allow_overlap": allow_overlap,
                        "actions": [
                            *before,
                            *({"kind": "say", "text": text} for text in emily_lines),
                        ],
                    },
                }
            ]
        }
    }
    mina = initial_models("mina", "bring me the red mug")
    if mina_reply is not None:
        mina["mina"]["reactions"].append(
            {
                "id": "mina-reply",
                "on": {"kind": "speech_finished", "speaker": "emily", "heard_by": "mina"},
                "response": {"mode": "fixed", "actions": [{"kind": "say", "text": mina_reply}]},
            }
        )
    return Simulator(
        scene,
        END,
        runtime_models(combine_models(mina, emily)),
        RunLog(tmp_path / "run.jsonl", {}),
        world=errand_world(tmp_path),
        termination=termination,
    )


def utterance_end(sim, speaker, index=0):
    return [
        r["at"]
        for r in records(sim)
        if r["record"] == "utterance_finished" and r["speaker"] == speaker
    ][index]


@pytest.mark.parametrize(
    "before",
    [(), ({"kind": "look", "at": "robot"},), ({"kind": "gesture", "gesture": "head_tilt"},)],
    ids=["says", "looks-first", "gestures-first"],
)
def test_a_request_answered_at_once_waits_for_the_answer(tmp_path, before):
    sim = two_speakers(tmp_path, ["and the green one for me"], "speech_finished", before=before)
    first, second = sim.advance(), sim.advance()
    assert [(e.output["speaker"], e.output["text"]) for e in (first, second)] == [
        ("mina", "bring me the red mug"),
        ("emily", "and the green one for me"),
    ]
    emily_done = utterance_end(sim, "emily")
    assert str(first.time) == str(second.time) == emily_done
    assert utterance_end(sim, "mina") < emily_done


def test_an_exchange_reaches_the_robot_when_it_ends(tmp_path):
    sim = two_speakers(
        tmp_path, ["and the green one for me"], "speech_finished", mina_reply="both of them"
    )
    events = [sim.advance() for _ in range(3)]
    assert [e.output["text"] for e in events] == [
        "bring me the red mug",
        "and the green one for me",
        "both of them",
    ]
    assert {str(e.time) for e in events} == {utterance_end(sim, "mina", 1)}


def test_a_line_ending_under_another_waits_for_it(tmp_path):
    sim = two_speakers(
        tmp_path,
        ["one two three four five six seven eight"],
        "speech_started",
        allow_overlap=True,
    )
    first, second = sim.advance(), sim.advance()
    assert [e.output["speaker"] for e in (first, second)] == ["mina", "emily"]
    assert str(first.time) == utterance_end(sim, "emily")


def test_a_heard_termination_counts_a_held_line_from_its_delivery(tmp_path):
    sim = two_speakers(
        tmp_path,
        ["and the green one for me"],
        "speech_finished",
        termination=Termination(
            max_simulated_seconds=60,
            max_robot_commands=5,
            after_heard=HeardTermination(action_ids=("initial-instruction-say",), grace_seconds=1),
        ),
    )
    first = sim.advance()
    assert first.output["text"] == "bring me the red mug"
    while sim.advance() is not None:
        pass
    assert sim.ending.reason == "disclosure_complete"
    assert sim.scene.at == first.time + timedelta(seconds=1)


def test_a_speaker_going_straight_on_does_not_hold_her_first_line(tmp_path):
    sim = Simulator(
        scene_with({}),
        END,
        runtime_models(
            {
                "emily": {
                    "reactions": [
                        {
                            "id": "emily-lines",
                            "on": {"kind": "episode_started"},
                            "response": {
                                "mode": "fixed",
                                "actions": [
                                    {"kind": "say", "text": "wait, not that one"},
                                    {"kind": "say", "text": "the other one is mine"},
                                ],
                            },
                        }
                    ]
                }
            }
        ),
        RunLog(tmp_path / "run.jsonl", {}),
        world=errand_world(tmp_path),
    )
    first, second = sim.advance(), sim.advance()
    assert [e.output["text"] for e in (first, second)] == [
        "wait, not that one",
        "the other one is mine",
    ]
    assert str(first.time) == utterance_end(sim, "emily", 0)
    assert str(second.time) == utterance_end(sim, "emily", 1)


def test_an_answer_the_robot_cannot_hear_does_not_hold_the_line(tmp_path, monkeypatch):
    import ludius.simulator.speech as speech
    from ludius.simulator.perception import HearingResult

    actual = speech.hearing_between

    def hearing(world, scene, speaker, listener):
        if {speaker, listener} == {"emily", "robot"}:
            return HearingResult(False, "out_of_range")
        return actual(world, scene, speaker, listener)

    monkeypatch.setattr(speech, "hearing_between", hearing)
    sim = two_speakers(tmp_path, ["and the green one for me"], "speech_finished")
    event = sim.advance()
    assert event.output["speaker"] == "mina"
    assert str(event.time) == utterance_end(sim, "mina")
    assert sim.advance() is None
