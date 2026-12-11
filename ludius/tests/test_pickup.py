"""The command that takes a thing into a hand, on `test_walk`'s corridor.

Same hand-built world, same recorded matcher: the walks' template, which is
what the plan said this command would be tested against. Every refusal the
command promises is provoked, and the one success path is read back off the
scene — the thing off its spot, the hand holding it, the clock moved by
exactly the chosen constant.

The last cases race a character action against the reaching hand, and that
needs a world with a character who can act: those run on `character_fixtures`'
two-room world instead.
"""

from __future__ import annotations

import json
from datetime import timedelta

import pytest
from character_fixtures import START as RACE_START
from character_fixtures import (
    collisions,
    emily,
    fire,
    scene_with,
    speech_reaction,
    two_room_sim,
)
from test_walk import START, sim, world

from ludius.scene import Scene, ThingInScene
from ludius.scene.vocabulary import HANDS
from ludius.scoring.event_context import contextual_records
from ludius.simulator.commands import PICKUP_SECONDS
from ludius.simulator.engine import BadCommand, ResourceHeld, Simulator
from ludius.things import ThingKind
from ludius.things.looks import KindLook


def cup(spot: str) -> ThingInScene:
    return ThingInScene(kind="cup", place="hall", at=spot)


def test_the_hands_come_right_then_left() -> None:
    # "When both are free the right one does" is Pickup reading HANDS in
    # order. The order is the vocabulary's deliberate choice; this pin is what
    # makes an alphabetising refactor a loud failure here instead of a robot
    # that quietly went left-handed.
    assert HANDS == ("right", "left")


def test_pickup_takes_the_cup_into_the_right_hand(tmp_path) -> None:
    # floor-4 stands 0.5 m from surface-0: in reach without walking.
    s = sim(
        tmp_path, world(tmp_path, ["cup"]), things={"cup-0": cup("surface-0")}, robot_at="floor-4"
    )
    s.issue("pickup", {"target": "the cup"})
    result = s.advance()
    assert (result.command, result.output) == ("pickup", "success")
    assert s.scene.at == START + timedelta(seconds=PICKUP_SECONDS)
    assert s.scene.robot.holding == {"right": "cup-0"}
    assert s.scene.things["cup-0"].place is None and s.scene.things["cup-0"].at is None
    # Turned towards what it took: surface-0 is the nearest anchor to the cup.
    assert s.scene.robot.facing == "surface-0"
    # Proprioception says a hand is full, never with what, and the room comes
    # with it.
    observation = s.scene_observation()
    assert observation["held"] == {"right": True, "left": False}
    assert observation["room"] == "hall"
    records = [json.loads(line) for line in (tmp_path / "run.jsonl").read_text().splitlines()]
    started = next(row for row in records if row["record"] == "command_started")
    assert started["object_id"] == "cup-0"
    completed = next(
        row
        for row in contextual_records(records)
        if row.get("event", {}).get("kind") == "command_result"
    )
    assert completed["object_id"] == "cup-0"
    assert completed["room_id"] == "hall"


def test_the_second_pickup_uses_the_left_hand_and_the_third_is_refused(tmp_path) -> None:
    things = {"cup-0": cup("surface-1"), "cup-1": cup("surface-2")}
    s = sim(tmp_path, world(tmp_path, ["cup"]), things=things, robot_at="floor-4")
    s.issue("pickup", {"target": "the cup"})
    assert s.advance().output == "success"
    s.issue("pickup", {"target": "the cup"})
    assert s.advance().output == "success"
    assert s.scene.robot.holding == {"right": "cup-0", "left": "cup-1"}
    # Both full: refused at issue, before the sentence is even resolved.
    with pytest.raises(BadCommand, match="both hands are full"):
        s.issue("pickup", {"target": "anything at all"})


def test_of_two_equally_near_cups_the_name_decides(tmp_path) -> None:
    # surface-1 and surface-2 stand symmetric about floor-4 — same distance,
    # so the tie breaks on the id and cup-0 goes first wherever it rests.
    things = {"cup-1": cup("surface-1"), "cup-0": cup("surface-2")}
    s = sim(tmp_path, world(tmp_path, ["cup"]), things=things, robot_at="floor-4")
    s.issue("pickup", {"target": "the cup"})
    assert s.advance().output == "success"
    assert s.scene.robot.holding == {"right": "cup-0"}


def test_two_different_things_the_sentence_matches_in_reach_are_refused(tmp_path) -> None:
    # A cup and a mug, both half a metre off, both matched: which one the robot
    # meant is not the platform's to guess (Emily week sun-0960-scene-08).
    w = world(tmp_path, ["cup", "mug"])
    w = w.model_copy(
        update={
            "thing_kinds": {
                **w.thing_kinds,
                "mug": ThingKind(footprint_m=(0.1, 0.1), height_m=0.1),
            },
            "kind_looks": {**w.kind_looks, "mug": KindLook(label="mug", looks="A tall blue mug.")},
        }
    )
    things = {
        "cup-0": cup("surface-1"),
        "mug-0": ThingInScene(kind="mug", place="hall", at="surface-2"),
    }
    s = sim(tmp_path, w, things=things, robot_at="floor-4")
    with pytest.raises(BadCommand, match="more than one kind of thing in reach; say which"):
        s.issue("pickup", {"target": "something to drink from"})
    assert s.scene.robot.holding == {}


def test_a_cup_across_the_room_comes_back_out_of_reach(tmp_path) -> None:
    # floor-0 stands ~2.06 m from surface-0, past moveto's own promise.
    s = sim(tmp_path, world(tmp_path, ["cup"]), things={"cup-0": cup("surface-0")})
    s.issue("pickup", {"target": "the cup"})
    result = s.advance()
    assert (result.output, result.reason) == ("out_of_reach", "not close enough")
    assert s.scene.at == START  # the world decided; the robot pays no time
    assert s.scene.robot.holding == {}
    assert s.scene.things["cup-0"].at == "surface-0"


def test_moveto_success_is_never_pickup_refusal(tmp_path) -> None:
    # Start beyond 1.5 m; the wider cup stays identifiable before approaching.
    w = world(tmp_path, ["cup"])
    w = w.model_copy(
        update={
            "thing_kinds": {
                "cup": w.thing_kinds["cup"].model_copy(update={"footprint_m": (0.2, 0.2)})
            }
        }
    )
    s = sim(tmp_path, w, things={"cup-0": cup("surface-0")}, robot_at="floor-7")
    s.issue("pickup", {"target": "the cup"})
    assert s.advance().output == "out_of_reach"
    s.issue("moveto", {"object": "the cup"})
    assert s.advance().output == "success"
    s.issue("pickup", {"target": "the cup"})
    assert s.advance().output == "success"
    assert s.scene.robot.holding == {"right": "cup-0"}


def test_picking_up_the_sofa_is_tried_and_fails(tmp_path) -> None:
    # The platform does not know what is takeable. Standing by the sofa, it
    # reaches for what the sentence names, spends the pickup's own span, and
    # comes back empty-handed. What the hand learned by closing on it is the
    # reason: the thing is not one it can take.
    s = sim(tmp_path, world(tmp_path, ["sofa"]), robot_at="floor-7")
    s.issue("pickup", {"target": "the sofa"})
    result = s.advance()
    assert (result.command, result.output) == ("pickup", "failed")
    assert result.reason == "not pickable"
    assert s.scene.at == START + timedelta(seconds=PICKUP_SECONDS)
    assert s.scene.robot.holding == {}


def test_a_generous_match_grasps_the_thing_not_the_furniture(tmp_path) -> None:
    # The matcher answers with the desk and the cup on it, both half a metre
    # off — and the desk's id even sorts first. The hand closes on what it can
    # close on: reverting the takeable preference to a bare nearest-match
    # would try the desk here and fail instead of taking the cup.
    s = sim(
        tmp_path,
        world(tmp_path, ["cup", "desk"]),
        things={"cup-0": cup("surface-0")},
        robot_at="floor-4",
    )
    s.issue("pickup", {"target": "the thing on the desk"})
    result = s.advance()
    assert (result.command, result.output) == ("pickup", "success")
    assert s.scene.robot.holding == {"right": "cup-0"}


def test_a_person_is_never_a_pickup_target(tmp_path) -> None:
    # emily stands half a metre off and the matcher would name her, but a hand
    # matches things only: the sentence names nothing it could reach for.
    s = sim(tmp_path, world(tmp_path, ["person"]))
    with pytest.raises(BadCommand, match="nothing matching 'emily' in the hall"):
        s.issue("pickup", {"target": "emily"})
    assert s.scene.robot.holding == {}


def test_the_far_sofa_is_out_of_reach_before_it_is_ever_tried(tmp_path) -> None:
    # Same zero-time answer a far cup gets: nothing matched is within arm's
    # promise, so there is nothing to even reach for.
    s = sim(tmp_path, world(tmp_path, ["sofa"]))
    s.issue("pickup", {"target": "the sofa"})
    assert s.advance().output == "out_of_reach"
    assert s.scene.at == START


def test_a_sentence_matching_nothing_is_refused_at_issue(tmp_path) -> None:
    s = sim(tmp_path, world(tmp_path, []))
    # Refused in the robot's own room's words: a hand reaches nothing beyond it.
    with pytest.raises(BadCommand, match="nothing matching 'the coffee machine' in the hall"):
        s.issue("pickup", {"target": "the coffee machine"})


def test_a_thing_already_in_the_hand_is_not_a_target_again(tmp_path) -> None:
    # A held thing rests nowhere, so it is not something out there to reach
    # for: the second pickup scans for a cup on a spot, finds none in reach,
    # and answers with the same zero-time word — the hand keeps what it has.
    s = sim(
        tmp_path, world(tmp_path, ["cup"]), things={"cup-0": cup("surface-0")}, robot_at="floor-4"
    )
    s.issue("pickup", {"target": "the cup"})
    assert s.advance().output == "success"
    s.issue("pickup", {"target": "the cup"})
    assert s.advance().output == "out_of_reach"
    assert s.scene.robot.holding == {"right": "cup-0"}


# -- a character action racing the reaching hand ---------------------------------------


def racing(tmp_path, *actions: dict, cup=None, people=None) -> Simulator:
    """The two-room world poised for the race: the cup on the desk's only
    surface spot, the robot half a metre off on floor-2, emily on floor-1 —
    0.71 m from the same cup, so she can take it — and `actions` waiting on a
    line of the robot's, to be fired while the hand is still reaching.
    """
    resting = ThingInScene(kind="cup", place="hall", at="surface-0")
    return two_room_sim(
        tmp_path,
        scene_with({"cup-0": cup or resting}, people=people),
        speech_reaction(*actions),
    )


def mid_span(s: Simulator) -> None:
    """One second into the three the pickup takes, fire the waiting reaction."""
    assert s.advance(until=RACE_START + timedelta(seconds=1)) is None
    fire(s)


def test_a_cup_taken_by_a_character_mid_pickup_comes_back_failed(tmp_path) -> None:
    # The plan chose the cup while it rested on the desk; her `pick_up` takes
    # it before the hand closes. Taking it too would put one cup in two hands —
    # a scene `Scene` itself refuses — and report success for it. The collision rule:
    # her action stands, and the pickup ends `failed` at the instant she
    # took it, a second into its three, with the collision on the run log.
    s = racing(tmp_path, {"kind": "pick_up", "object": "the cup"})
    s.issue("pickup", {"target": "the cup"})
    mid_span(s)
    result = s.advance()
    assert (result.command, result.output) == ("pickup", "failed")
    # Her hand closed on it first, and the robot's hand was there: the result
    # says so, not the sofa's "not pickable" and not a bare `failed`
    # (sun-0960-scene-05 r30, where a bare one sent the robot to search for it).
    assert result.reason == "someone took it"
    assert s.scene.at == RACE_START + timedelta(seconds=1)
    assert s.scene.running == ()
    assert s.scene.robot.holding == {}
    assert s.scene.people["emily"].holding == {"right": "cup-0"}
    assert collisions(tmp_path) == [
        {
            "command": "pickup",
            "character": "emily",
            "action": "pick_up",
            "detail": "cup-0 is no longer at hall/surface-0, where the pickup reached for it",
        }
    ]
    # The whole point: the scene the run records is one the schema accepts.
    Scene.model_validate(s.scene.model_dump())
    # The hands and the legs came back with the command: the robot can ask
    # again at once, and the answer is the honest one for a cup in her hand.
    s.issue("pickup", {"target": "the cup"})
    assert s.advance().output == "failed"


def test_a_cup_moved_to_another_spot_mid_pickup_comes_back_failed(tmp_path) -> None:
    # She takes it and rests it on the shelf, so "is it still resting" is not
    # the question — the question is whether it is on the spot the arm turned
    # to and was priced against.
    s = racing(
        tmp_path,
        {"kind": "pick_up", "object": "the cup"},
        {"kind": "put_down", "on": "the shelf"},
    )
    s.issue("pickup", {"target": "the cup"})
    mid_span(s)
    result = s.advance()
    assert (result.command, result.output, result.reason) == ("pickup", "failed", "someone took it")
    assert s.scene.robot.holding == {}
    # The collision is her `pick_up`; the `put_down` that follows it in the
    # same response lands after the pickup is already gone, and collides with
    # nothing.
    while s.advance() is not None:
        pass
    assert (s.scene.things["cup-0"].place, s.scene.things["cup-0"].at) == ("hall", "surface-1")
    assert [c["action"] for c in collisions(tmp_path)] == ["pick_up"]


def test_a_cup_already_in_a_characters_hand_is_reached_for_and_comes_back_empty(tmp_path) -> None:
    # The same rule at issue: a thing in somebody's hand rests on no spot, so
    # it is not a thing to take off one. The sofa's answer, reason included:
    # the span spent, the hand empty, "not pickable". The plan chose this
    # `failed` itself, which is what tells it from a cup taken mid-reach.
    s = racing(
        tmp_path,
        {"kind": "look", "at": "robot"},
        cup=ThingInScene(kind="cup", place=None, at=None),
        people={"emily": emily(holding={"right": "cup-0"})},
    )
    s.issue("pickup", {"target": "the cup"})
    result = s.advance()
    assert (result.command, result.output) == ("pickup", "failed")
    assert result.reason == "not pickable"
    assert s.scene.at == RACE_START + timedelta(seconds=PICKUP_SECONDS)
    assert s.scene.robot.holding == {}
    assert s.scene.people["emily"].holding == {"right": "cup-0"}


def test_a_character_who_touches_nothing_leaves_the_pickup_alone(tmp_path) -> None:
    # The same world and the same reaction, firing an action that moves neither
    # her nor the cup: the failures above are about what she did, not about the
    # fixture.
    s = racing(tmp_path, {"kind": "look", "at": "robot"})
    s.issue("pickup", {"target": "the cup"})
    mid_span(s)
    assert s.advance().output == "success"
    assert s.scene.robot.holding == {"right": "cup-0"}


def test_the_voice_is_free_while_the_hands_work_and_the_legs_are_not(tmp_path) -> None:
    s = sim(
        tmp_path,
        world(tmp_path, ["cup", "sofa"]),
        things={"cup-0": cup("surface-0")},
        robot_at="floor-4",
    )
    s.issue("pickup", {"target": "the cup"})
    s.issue("say", {"text": "got it"})  # voice is free
    with pytest.raises(ResourceHeld):
        s.issue("moveto", {"object": "the sofa"})  # legs are not
    assert s.advance().command == "say"
    assert s.advance().output == "success"


def test_a_cup_in_reach_across_an_open_room_edge_is_taken(tmp_path) -> None:
    # The entrance opens onto the hall with no wall between: from entrance
    # floor-0 the shelf's spot is 1.12 m off, inside the arm. Matching only
    # the robot's own room found nothing to take there, and every pickup at a
    # living-room side table beside the entrance refused (Emily week).
    scene = scene_with({"cup-0": ThingInScene(kind="cup", place="hall", at="surface-1")}, people={})
    robot = scene.robot.model_copy(
        update={"place": "entrance", "at": "floor-0", "facing": "floor-1"}
    )
    s = two_room_sim(tmp_path, scene.model_copy(update={"robot": robot}), {})
    s.issue("pickup", {"target": "the cup"})
    result = s.advance()
    assert (result.command, result.output) == ("pickup", "success")
    assert s.scene.robot.holding == {"right": "cup-0"}
