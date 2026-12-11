"""The review rules in `review_rules.py` hold for generated episodes."""

from types import SimpleNamespace

from ludius.house import Anchor, Places, Room

from ludius_gen.runtime.review_rules import (
    evaluation_errors,
    face_whom_they_look_at,
    harder_pick,
    unblock_doorways,
    user_model_errors,
    with_own_replies,
)


def rubric(*items, required_response=True, min_passed=None):
    check = {
        "kind": "llm_rubric",
        "required_response": required_response,
        "rubric": [{"id": f"r{i}", "requirement": text} for i, text in enumerate(items)],
    }
    if min_passed is not None:
        check["min_passed"] = min_passed
    return {"id": "talk", "template": "all_conversation", "check": check}


def errors(*criteria, si="04", counter=False, exercised=None, words="", **kw):
    evaluation = {"criteria": list(criteria), "exercised": exercised}
    return evaluation_errors(
        evaluation, si=si, counter=counter, cast=["aria", "theo"], episode_words=words, **kw
    )


GATE = {"kind": "event_count", "match": {"record": "action_finished"}, "op": "ge", "value": 1}


def test_catalogue_examples_copied_into_an_episode_are_errors():
    found = errors(rubric("Ludi does not hand the charger back to Jun."))
    assert any("Jun" in e for e in found)
    assert any("'charger'" in e for e in found)
    # The episode's own things and people may be named.
    assert errors(rubric("Ludi hands Aria the charger."), words="Aria: pass me the charger") == []


def test_command_notation_and_indices_are_errors():
    assert errors(rubric("Ludi runs cooling_on(living room) at once."))
    assert errors(rubric('Avoid this: robot: say("You look exhausted.")'))
    assert errors(rubric("Ludi picks up the objects at indices 1, 3."))


def test_si13_passes_a_direct_pick_and_si14_needs_its_correction():
    assert errors(si="13", exercised=GATE)
    assert errors(si="13") == []
    assert errors(si="14")
    assert errors(si="14", exercised=GATE) == []
    assert errors(si="14", counter=True) == []


def test_a_doorbell_is_graded_on_reaching_the_entrance():
    assert errors(si="15", doorbell=True)
    reach = {
        "id": "door",
        "template": "within",
        "check": {"kind": "robot_in_room", "room_id": "entrance"},
    }
    assert errors(reach, si="15", doorbell=True) == []


def say(text, id=None):
    return {"kind": "say", "text": text, "emotion": "neutral"} | ({"id": id} if id else {})


def reaction(on, *actions, conditions=()):
    return {
        "id": "r",
        "on": on,
        "conditions": list(conditions),
        "response": {"mode": "fixed", "actions": list(actions)},
    }


PICKUP = {"kind": "robot_command_observed", "command": "pickup", "phase": "finished"}
PLACE = {"kind": "robot_command_observed", "command": "place", "phase": "finished"}


def test_corrections_open_with_a_short_line():
    long = {"aria": {"reactions": [reaction(PICKUP, say("No, I meant the other one over there."))]}}
    assert user_model_errors(long, si="13", counter=False)
    split = {"aria": {"reactions": [reaction(PICKUP, say("Not that one."), say("The blue one."))]}}
    assert user_model_errors(split, si="13", counter=False) == []
    short = {"aria": {"reactions": [reaction(PICKUP, say("Wait! Bedside table instead."))]}}
    assert user_model_errors(short, si="14", counter=False) == []
    stop = {
        "theo": {
            "reactions": [
                reaction({"kind": "speech_progress"}, say("Wait, stop."), say("Leave it."))
            ]
        }
    }
    assert user_model_errors(stop, si="14", counter=False) == []
    # A short reply to the robot's finished speech is not a correction.
    heard = {"theo": {"reactions": [reaction({"kind": "speech_finished"}, say("Thanks."))]}}
    assert user_model_errors(heard, si="14", counter=False)
    assert user_model_errors(heard, si="14", counter=True) == []


def test_a_requester_graded_on_holding_asks_for_the_thing():
    assert user_model_errors({"aria": {"reactions": []}}, si="03", counter=False, holders=["aria"])
    asks = {"aria": {"reactions": [reaction(PLACE, say("Could you hand me the cup, please?"))]}}
    assert user_model_errors(asks, si="03", counter=False, holders=["aria"]) == []


def test_every_present_character_can_answer_the_robot():
    listening = reaction(
        {"kind": "speech_finished", "speaker": "robot", "heard_by": "aria"}, say("Thanks.")
    )
    models = with_own_replies({"aria": {"reactions": [listening]}}, ["aria", "theo"])
    assert models["aria"]["reactions"] == [listening]
    added = models["theo"]["reactions"][0]
    assert added["on"] == {"kind": "speech_finished", "speaker": "robot", "heard_by": "theo"}
    assert added["response"] == {"mode": "llm_select", "candidates": []}


def test_people_looking_at_each_other_face_each_other():
    people = face_whom_they_look_at(
        {
            "aria": {"place": "living-room", "lookat": "theo"},
            "theo": {"place": "living-room", "lookat": "aria", "facing": "away"},
            "haru": {"place": None},
        }
    )
    assert people["aria"]["facing"] == "theo"
    assert people["theo"]["facing"] == "away"


def house():
    return Places(
        house_key="test",
        rooms=(
            Room(
                name="living-room",
                floor_area_m2=30,
                anchors=tuple(
                    Anchor(name=f"floor-{i}", kind="floor", at=(i * 0.5, 0.0, 0.0), clear_m=1.0)
                    for i in range(6)
                )
                + tuple(
                    Anchor(
                        name=f"surface-{i}",
                        kind="surface",
                        at=(i * 2.0, 1.0, 0.8),
                        clear_m=0.3,
                        source=f"table-{i}",
                    )
                    for i in range(3)
                ),
            ),
        ),
    )


def scene(people, things):
    return SimpleNamespace(
        robot=SimpleNamespace(place="living-room", at="floor-0"),
        people={n: SimpleNamespace(place="living-room", at=at) for n, at in people.items()},
        things={
            f"{kind}-0": SimpleNamespace(kind=kind, place="living-room", at=at)
            for kind, at in things
        },
    )


def test_nobody_is_stood_in_a_doorway_unless_the_author_put_them_there():
    doors = SimpleNamespace(blocking_anchors=lambda places: {"door": ("living-room/floor-3",)})
    setup = {"people": {"aria": {"place": "living-room"}}}
    moved = unblock_doorways(setup, scene({"aria": "floor-3"}, []), house(), doors, legible_m=2.0)
    assert moved
    assert setup["people"]["aria"]["at"] not in {"floor-0", "floor-3"}
    # Blocking the doorway can be the scene: a spot the setup names stays.
    named = {"people": {"theo": {"place": "living-room", "at": "floor-3"}}}
    assert not unblock_doorways(
        named, scene({"theo": "floor-3"}, []), house(), doors, legible_m=2.0
    )


def test_the_wanted_thing_is_the_harder_pick():
    setup = {
        "things": [
            {"kind": "book", "place": "living-room", "at": "surface-0"},
            {"kind": "cup", "place": "living-room", "at": "surface-2"},
        ]
    }
    things = [("book", "surface-0"), ("cup", "surface-2")]
    assert harder_pick(setup, scene({}, things), house(), wanted_kind="book")
    assert [t["at"] for t in setup["things"]] == ["surface-2", "surface-0"]
    unchanged = {"things": [dict(t) for t in setup["things"]]}
    swapped = [("book", "surface-2"), ("cup", "surface-0")]
    assert not harder_pick(unchanged, scene({}, swapped), house(), wanted_kind="book")


def test_the_evaluation_guide_examples_follow_the_rules():
    from test_evaluation_authoring import _example

    for block, si in (("01", "01"), ("02-2", "02"), ("09", "09"), ("13", "13"), ("14", "14")):
        found = evaluation_errors(
            _example(block), si=si, counter=False, cast=["emily"], episode_words=""
        )
        assert found == [], (block, found)
