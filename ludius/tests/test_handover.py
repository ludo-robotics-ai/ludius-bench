"""The command that gives a held thing to a person, on `test_walk`'s corridor.

Same hand-built world, same recorded matcher — the walks' template, which is
what the plan said this command would be tested against. Every refusal the
command promises is provoked; the success path is read back off the scene at
three instants: before the middle the robot still holds and the view offers
the arm, at the middle the thing changes hands, at the finish only the word
arrives. Emily stands on floor-1, half a metre from the robot's floor-0.

The last cases race a character action against the running exchange, and that
needs a second room to walk to: those run on `character_fixtures`' two-room
world instead.
"""

from __future__ import annotations

import json
from datetime import timedelta

import pytest
from character_fixtures import (
    collisions,
    fire,
    scene_with,
    speech_reaction,
    two_room_sim,
    two_room_world,
)
from character_fixtures import emily as two_room_emily
from test_walk import START, sim, world

from ludius.episodes.evaluation import EventMatch
from ludius.scene import PersonInScene, ThingInScene
from ludius.scoring.checks import matches_record
from ludius.simulator.commands import HANDOVER_SECONDS, build, give_refusal
from ludius.simulator.engine import BadCommand, ResourceHeld, Simulator
from ludius.simulator.events import CommandResult

HELD = {"cup-0": ThingInScene(kind="cup", place=None, at=None)}
MOVED_OFF = "a character who has moved out of the arm's reach cannot receive a held object"


def emily(at="floor-1", holding=None) -> dict[str, PersonInScene]:
    return {
        "emily": PersonInScene(
            avatar="Female_Adult_01",
            place="hall" if at is not None else None,
            at=at,
            posture="standing",
            mood="neutral",
            occupation="home",
            holding=holding or {},
        )
    }


def test_handover_gives_the_cup_into_her_right_hand(tmp_path) -> None:
    s = sim(tmp_path, world(tmp_path, ["person"]), things=HELD, holding={"right": "cup-0"})
    s.issue("handover", {"target": "emily"})
    result = s.advance()
    assert (result.command, result.output) == ("handover", "success")
    assert s.scene.at == START + timedelta(seconds=HANDOVER_SECONDS)
    assert s.scene.robot.holding == {}
    # Her free hand takes it, right when both are free — pickup's rule on the
    # other body.
    assert s.scene.people["emily"].holding == {"right": "cup-0"}
    # Turned towards her: floor-1 is the anchor she stands on.
    assert s.scene.robot.facing == "floor-1"


@pytest.mark.parametrize("at,outcome", [("floor-1", "success"), (None, "out_of_reach")])
def test_the_start_record_names_the_thing_held_out_whatever_comes_back(
    tmp_path, at, outcome
) -> None:
    s = sim(
        tmp_path,
        world(tmp_path, ["person"]),
        things=HELD,
        holding={"right": "cup-0"},
        people=emily(at=at),
    )
    giving = s.issue("handover", {"target": "emily"})
    assert s.advance().output == outcome
    rows = [json.loads(line) for line in s.log.path.read_text().splitlines()]
    (started,) = [r for r in rows if r["record"] == "command_started" and r["command_id"] == giving]
    assert (started["object_id"], "character" in started) == ("cup-0", False)


def test_the_point_is_recorded_as_issued_and_an_unknown_one_refused(tmp_path) -> None:
    s = sim(tmp_path, world(tmp_path, ["person"]), things=HELD, holding={"right": "cup-0"})
    with pytest.raises(BadCommand, match="point"):
        s.issue("handover", {"target": "emily", "point": "blade_first"})
    giving = s.issue("handover", {"target": "emily", "point": "sharptip_toward_self"})
    assert s.advance().output == "success"
    rows = [json.loads(line) for line in s.log.path.read_text().splitlines()]
    (issued,) = [r for r in rows if r["record"] == "issued"]
    assert (issued["command_id"], issued["arguments"]["point"]) == (giving, "sharptip_toward_self")


def test_her_full_right_hand_sends_the_cup_left(tmp_path) -> None:
    things = {**HELD, "cup-1": ThingInScene(kind="cup", place=None, at=None)}
    s = sim(
        tmp_path,
        world(tmp_path, ["person"]),
        things=things,
        holding={"right": "cup-0"},
        people=emily(holding={"right": "cup-1"}),
    )
    s.issue("handover", {"target": "emily"})
    assert s.advance().output == "success"
    assert s.scene.people["emily"].holding == {"right": "cup-1", "left": "cup-0"}


def test_a_reading_before_the_middle_offers_and_one_after_has_given(tmp_path) -> None:
    # Two says stop the clock at 1.2 s and 3.6 s of a 4 s handover whose middle
    # is 2.0 s. The first reading: still the robot's, arm out (the view derives
    # `offering` from the running `gives`). The second: hers, arm back down.
    s = sim(tmp_path, world(tmp_path, ["person"]), things=HELD, holding={"right": "cup-0"})
    s.issue("handover", {"target": "emily"})
    s.issue("say", {"text": "one two three"})  # 1.2 s
    assert s.advance().command == "say"
    assert s.scene.robot.holding == {"right": "cup-0"}
    assert s.scene.people["emily"].holding == {}
    assert s.scene.view().offering == "right"
    s.issue("say", {"text": "one two three four five six"})  # 2.4 s more
    assert s.advance().command == "say"
    assert s.scene.robot.holding == {}
    assert s.scene.people["emily"].holding == {"right": "cup-0"}
    assert s.scene.view().offering is None
    assert ("emily", "right", "cup-0", "cup") in s.scene.view().held_by_people
    assert s.advance().output == "success"


def test_stopped_before_the_middle_nothing_was_given(tmp_path) -> None:
    s = sim(tmp_path, world(tmp_path, ["person"]), things=HELD, holding={"right": "cup-0"})
    giving = s.issue("handover", {"target": "emily"})
    s.issue("say", {"text": "one two three"})  # 1.2 s, before the 2.0 s middle
    assert s.advance().command == "say"
    s.issue("stop", {"command_id": giving})
    assert s.advance().output == "success"  # the stop
    cut = s.advance()
    assert (cut.command_id, cut.output, cut.reason) == (giving, "failed", "stopped")
    assert s.scene.robot.holding == {"right": "cup-0"}
    assert s.scene.people["emily"].holding == {}
    # The offered arm lowers itself: nothing runs, so nothing derives it.
    assert s.scene.view().offering is None


def test_stopped_after_the_middle_she_keeps_it(tmp_path) -> None:
    s = sim(tmp_path, world(tmp_path, ["person"]), things=HELD, holding={"right": "cup-0"})
    giving = s.issue("handover", {"target": "emily"})
    s.issue("say", {"text": "one two three four five six"})  # 2.4 s, past the middle
    assert s.advance().command == "say"
    s.issue("stop", {"command_id": giving})
    assert s.advance().output == "success"
    cut = s.advance()
    # Given is given: the stop cuts the arm's way back, not the handover.
    assert (cut.command_id, cut.output, cut.reason) == (giving, "success", None)
    assert s.scene.robot.holding == {}
    assert s.scene.people["emily"].holding == {"right": "cup-0"}


def test_empty_hands_are_refused_at_issue(tmp_path) -> None:
    s = sim(tmp_path, world(tmp_path, ["person"]))
    with pytest.raises(BadCommand, match="nothing to hand over"):
        s.issue("handover", {"target": "emily"})


def test_a_named_empty_hand_is_refused_at_issue(tmp_path) -> None:
    s = sim(tmp_path, world(tmp_path, ["person"]), things=HELD, holding={"right": "cup-0"})
    with pytest.raises(BadCommand, match="the left hand is empty"):
        s.issue("handover", {"target": "emily", "hand": "left"})


def test_two_held_things_and_no_hand_is_refused_at_issue(tmp_path) -> None:
    things = {**HELD, "cup-1": ThingInScene(kind="cup", place=None, at=None)}
    s = sim(
        tmp_path,
        world(tmp_path, ["person"]),
        things=things,
        holding={"right": "cup-0", "left": "cup-1"},
    )
    with pytest.raises(BadCommand, match="say which one hands its thing over"):
        s.issue("handover", {"target": "emily"})
    s.issue("handover", {"target": "emily", "hand": "left"})
    assert s.advance().output == "success"
    assert s.scene.robot.holding == {"right": "cup-0"}
    assert s.scene.people["emily"].holding == {"right": "cup-1"}


def test_both_hands_offer_the_one_thing_and_the_receipt_says_so(tmp_path) -> None:
    s = sim(tmp_path, world(tmp_path, ["person"]), things=HELD, holding={"right": "cup-0"})
    s.issue("handover", {"target": "emily", "hand": "both"})
    assert s.scene.running[0].offers == "both"
    s.issue("say", {"text": "one two three"})  # 1.2 s, before the 2.0 s middle
    assert s.advance().command == "say"
    assert s.scene.view().offering == "both"
    assert s.scene.view().holding == (("right", "cup-0", "cup"),)
    assert s.advance().output == "success"
    assert s.scene.robot.holding == {}
    # How it was offered is the robot's; she takes it the way she takes any.
    assert s.scene.people["emily"].holding == {"right": "cup-0"}
    rows = [json.loads(line) for line in (tmp_path / "run.jsonl").read_text().splitlines()]
    (receipt,) = [
        r for r in rows if r["record"] == "stimulus" and r["kind"] == "character_received_object"
    ]
    assert (receipt["object_id"], receipt["offered_with"]) == ("cup-0", "both")
    # What an episode's evaluation asks of it.
    two_handed = EventMatch(
        record="stimulus",
        kind="character_received_object",
        character="emily",
        object_id="cup-0",
        offered_with="both",
    )
    assert matches_record(two_handed, receipt)
    assert not matches_record(two_handed.model_copy(update={"offered_with": "right"}), receipt)


def test_one_hand_is_what_the_receipt_says_when_one_gave(tmp_path) -> None:
    s = sim(tmp_path, world(tmp_path, ["person"]), things=HELD, holding={"left": "cup-0"})
    s.issue("handover", {"target": "emily"})
    assert s.advance().output == "success"
    rows = [json.loads(line) for line in (tmp_path / "run.jsonl").read_text().splitlines()]
    assert [
        r["offered_with"]
        for r in rows
        if r["record"] == "stimulus" and r["kind"] == "character_received_object"
    ] == ["left"]


def test_offered_with_is_a_filter_on_the_receipt_alone() -> None:
    with pytest.raises(ValueError, match="offered_with requires character_received_object"):
        EventMatch(record="issued", command="handover", offered_with="both")


def test_both_hands_are_refused_while_both_hold(tmp_path) -> None:
    things = {**HELD, "cup-1": ThingInScene(kind="cup", place=None, at=None)}
    s = sim(
        tmp_path,
        world(tmp_path, ["person"]),
        things=things,
        holding={"right": "cup-0", "left": "cup-1"},
    )
    with pytest.raises(BadCommand, match="put one down to give with both"):
        s.issue("handover", {"target": "emily", "hand": "both"})
    assert s.scene.running == ()


def test_both_hands_with_nothing_held_is_the_empty_refusal(tmp_path) -> None:
    s = sim(tmp_path, world(tmp_path, ["person"]))
    with pytest.raises(BadCommand, match="nothing to hand over"):
        s.issue("handover", {"target": "emily", "hand": "both"})


def test_a_sentence_matching_nothing_is_refused_at_issue(tmp_path) -> None:
    s = sim(tmp_path, world(tmp_path, []), things=HELD, holding={"right": "cup-0"})
    with pytest.raises(BadCommand, match="could be found"):
        s.issue("handover", {"target": "the butler"})


def test_handing_to_the_sofa_is_refused_at_issue(tmp_path) -> None:
    s = sim(tmp_path, world(tmp_path, ["sofa"]), things=HELD, holding={"right": "cup-0"})
    with pytest.raises(BadCommand, match="needs somebody to take it"):
        s.issue("handover", {"target": "the sofa"})


def test_a_person_out_of_the_house_is_simply_not_in_view(tmp_path) -> None:
    # The platform does not know where absent people are — only that nobody
    # matching the sentence is within reach and sight. Same zero-time answer
    # as a person across the room.
    s = sim(
        tmp_path,
        world(tmp_path, ["person"]),
        things=HELD,
        holding={"right": "cup-0"},
        people=emily(at=None),
    )
    s.issue("handover", {"target": "emily"})
    result = s.advance()
    assert (result.command, result.output) == ("handover", "out_of_reach")
    assert result.reason == "not close enough"
    assert s.scene.at == START
    assert s.scene.robot.holding == {"right": "cup-0"}


def test_a_failed_handover_offers_the_arm_for_its_whole_span(tmp_path) -> None:
    # Nobody takes it, so there is no give moment to lower the arm at: the
    # view offers the hand from the first reading to the last, and the finish
    # lowers it by leaving `running`. Two says park the clock at 1.2 s and
    # 3.6 s of the 4 s span — before and after where a middle would have been.
    things = {
        **HELD,
        "cup-1": ThingInScene(kind="cup", place=None, at=None),
        "cup-2": ThingInScene(kind="cup", place=None, at=None),
    }
    s = sim(
        tmp_path,
        world(tmp_path, ["person"]),
        things=things,
        holding={"right": "cup-0"},
        people=emily(holding={"right": "cup-1", "left": "cup-2"}),
    )
    s.issue("handover", {"target": "emily"})
    s.issue("say", {"text": "one two three"})  # 1.2 s
    assert s.advance().command == "say"
    assert s.scene.view().offering == "right"
    s.issue("say", {"text": "one two three four five six"})  # 2.4 s more
    assert s.advance().command == "say"
    assert s.scene.view().offering == "right"
    assert s.scene.robot.holding == {"right": "cup-0"}
    assert s.advance().output == "failed"
    assert s.scene.view().offering is None


def test_a_receiver_with_both_hands_full_is_found_out_by_trying(tmp_path) -> None:
    # The robot holds the cup out for the whole span and nobody takes it. No
    # reason comes back — the platform does not read other people's hands.
    things = {
        **HELD,
        "cup-1": ThingInScene(kind="cup", place=None, at=None),
        "cup-2": ThingInScene(kind="cup", place=None, at=None),
    }
    s = sim(
        tmp_path,
        world(tmp_path, ["person"]),
        things=things,
        holding={"right": "cup-0"},
        people=emily(holding={"right": "cup-1", "left": "cup-2"}),
    )
    s.issue("handover", {"target": "emily"})
    result = s.advance()
    assert (result.command, result.output) == ("handover", "failed")
    assert s.scene.at == START + timedelta(seconds=HANDOVER_SECONDS)
    assert s.scene.robot.holding == {"right": "cup-0"}
    assert s.scene.people["emily"].holding == {"right": "cup-1", "left": "cup-2"}


def test_moveto_success_is_never_handover_refusal(tmp_path) -> None:
    s = sim(
        tmp_path,
        world(tmp_path, ["person"]),
        things=HELD,
        robot_at="floor-5",
        holding={"right": "cup-0"},
    )
    s.issue("handover", {"target": "emily"})
    result = s.advance()
    assert result.output == "out_of_reach"
    assert s.scene.at == START  # the world decided; the robot pays no time
    assert s.scene.robot.holding == {"right": "cup-0"}
    s.issue("moveto", {"person": "emily"})
    assert s.advance().output == "success"
    s.issue("handover", {"target": "emily"})
    assert s.advance().output == "success"
    assert s.scene.people["emily"].holding == {"right": "cup-0"}


def test_the_voice_is_free_while_the_hands_give_and_the_legs_are_not(tmp_path) -> None:
    s = sim(tmp_path, world(tmp_path, ["person", "sofa"]), things=HELD, holding={"right": "cup-0"})
    s.issue("handover", {"target": "emily"})
    s.issue("say", {"text": "here you go"})  # voice is free
    with pytest.raises(ResourceHeld):
        s.issue("moveto", {"object": "the sofa"})  # legs are not
    assert s.advance().command == "say"
    assert s.advance().output == "success"


# -- a character action racing the exchange ------------------------------------------


def racing(tmp_path, action: dict, things: dict[str, ThingInScene] | None = None) -> Simulator:
    """The two-room world poised for the race: emily on hall/floor-1, the robot
    half a metre off on floor-2 with the cup in its right hand, and `action`
    waiting on a line of the robot's so a test can `fire` it mid-span — for a
    handover, at the exchange's own checkpoint in the middle of the span.
    `things` joins the cup in the hand, for an action that needs something to
    act on.
    """
    return two_room_sim(
        tmp_path,
        scene_with(
            {"cup-0": ThingInScene(kind="cup", place=None, at=None), **(things or {})},
            robot_at="floor-2",
            holding={"right": "cup-0"},
        ),
        speech_reaction(action),
    )


def refused(s, tmp_path, giving, reason: str) -> None:
    """Drive the disrupted handover to its answer and read the whole of it.

    Her action collided with the handover before its middle, so the command
    ended there: the cup never left the hand it was offered from, the arm came
    down with the command, and the word is `failed` — the same one a receiver
    whose hands were already full gives. The reason rides on the run log, not
    on the answer: the robot is told the handover failed, the way it is told
    nothing about other people's hands.
    """
    result = s.advance()
    assert (result.command, result.command_id, result.output) == ("handover", giving, "failed")
    assert s.scene.running == ()
    assert s.scene.robot.holding == {"right": "cup-0"}
    assert s.scene.view().offering is None
    assert [(c["command"], c["character"], c["detail"]) for c in collisions(tmp_path)] == [
        ("handover", "emily", reason)
    ]


def test_a_receiver_who_leaves_the_house_mid_handover_fails(tmp_path) -> None:
    # The plan chose her while she stood in reach, and `leave` takes her out of
    # the house before the middle. A person with no place holding a thing is a
    # scene no validator refuses, so the exchange has to refuse it itself — and
    # refusing is the command coming back failed, not `advance` raising: the
    # reading runs inside the event loop, and a raise there wedged the episode
    # with the robot still waiting for a result it would never get.
    s = racing(tmp_path, {"kind": "leave"})
    giving = s.issue("handover", {"target": "emily"})
    fire(s)
    refused(s, tmp_path, giving, "a character who has left the house cannot receive a held object")
    assert s.scene.people["emily"].holding == {}
    # The hands came back with the command: the robot issues another and is
    # answered. She is out of the house, so nobody matching is in view.
    s.issue("handover", {"target": "emily"})
    assert s.advance().output == "out_of_reach"


def test_a_receiver_who_moves_to_another_room_mid_handover_fails(tmp_path) -> None:
    s = two_room_sim(
        tmp_path,
        scene_with(HELD, robot_at="floor-0", holding={"right": "cup-0"}),
        speech_reaction({"kind": "move", "to": "entrance"}),
    )
    giving = s.issue("handover", {"target": "emily"})
    fire(s)
    refused(s, tmp_path, giving, MOVED_OFF)
    assert s.scene.people["emily"].place == "entrance"
    assert s.scene.people["emily"].holding == {}


def test_a_receiving_hand_filled_mid_handover_fails(tmp_path) -> None:
    # `_route` chose her right hand while both were free, and a character
    # `pick_up` holds none of the robot's resources: it fills that same hand
    # before the middle. Writing the cup in would overwrite what she just
    # lifted, leaving cup-1 in nobody's hand and on no spot.
    s = racing(
        tmp_path,
        {"kind": "pick_up", "object": "the cup"},
        {"cup-1": ThingInScene(kind="cup", place="hall", at="surface-0")},
    )
    giving = s.issue("handover", {"target": "emily"})
    fire(s)
    refused(
        s, tmp_path, giving, "a character whose chosen hand has filled cannot receive a held object"
    )
    assert s.scene.people["emily"].holding == {"right": "cup-1"}


def test_a_receiver_who_has_fallen_is_refused_the_same_way(tmp_path) -> None:
    # The fallen line is older than the three above and had the same shape — a
    # raise from inside the reading — so it gets the same answer: the collision
    # names it, and the command ends failed. The two-room world has no floor
    # placement to fall onto, so the fall is written into the scene rather
    # than acted, and the rule is asked directly.
    s = racing(tmp_path, {"kind": "look", "at": "robot"})
    s.issue("handover", {"target": "emily"})
    running = s.scene.running[0]
    fallen = s.scene.model_copy(
        update={
            "people": {
                "emily": s.scene.people["emily"].model_copy(
                    update={
                        "posture": "lying_on_floor",
                        "floor_placement": "hall/fall-0",
                        "facing": None,
                        "lookat": None,
                    }
                )
            }
        }
    )
    assert (
        build("handover", {"target": "emily"}).collision(s.world.topology(fallen), running)
        == "a fallen character cannot receive a held object"
    )


def test_the_episode_runs_to_its_end_after_a_disrupted_handover(tmp_path) -> None:
    # The whole point of an outcome instead of a raise: nothing about the run
    # is over. Drive it to the end and the handover's result is there, once,
    # and the episode stops because it ran out of events rather than because
    # `advance` threw.
    s = racing(tmp_path, {"kind": "leave"})
    giving = s.issue("handover", {"target": "emily"})
    fire(s)
    results = []
    while (event := s.advance()) is not None:
        if isinstance(event, CommandResult):
            results.append((event.command_id, event.output))
    assert results == [(giving, "failed")]
    assert s.scene.robot.holding == {"right": "cup-0"}
    assert s.scene.running == ()


def test_a_receiver_who_stays_put_is_handed_it(tmp_path) -> None:
    # The same world and the same reaction, firing an action that moves nobody:
    # the refusals above are about what she did, not about the fixture.
    s = racing(tmp_path, {"kind": "look", "at": "robot"})
    s.issue("handover", {"target": "emily"})
    fire(s)
    assert s.advance().output == "success"
    assert s.scene.people["emily"].holding == {"right": "cup-0"}


def test_a_receiver_an_arm_away_through_a_doorway_is_handed_it(tmp_path) -> None:
    # `_route` picks the receiver on `REACH_M` plus sight and says nothing
    # about rooms, and a room boundary is not a wall: every one of the baked
    # houses has cross-room floor anchors within a metre of each other, many at
    # the same physical point, where an open-plan kitchen meets a living room.
    # `hall/floor-3` and `entrance/floor-0` are exactly `REACH_M` apart, nobody
    # acts, and the cup goes into her hand.
    s = two_room_sim(
        tmp_path,
        scene_with(
            {"cup-0": ThingInScene(kind="cup", place=None, at=None)},
            people={"emily": two_room_emily(place="entrance", at="floor-0")},
            robot_at="floor-3",
            holding={"right": "cup-0"},
        ),
        {"emily": {"reactions": []}},
    )
    s.issue("handover", {"target": "emily"})
    assert s.advance().output == "success"
    assert s.scene.robot.holding == {}
    assert s.scene.people["emily"].holding == {"right": "cup-0"}
    assert collisions(tmp_path) == []


def test_a_receiver_who_moves_to_the_handover_boundary_still_receives(tmp_path) -> None:
    s = two_room_sim(
        tmp_path,
        scene_with(
            {"cup-0": ThingInScene(kind="cup", place=None, at=None)},
            people={"emily": two_room_emily(at="floor-1")},
            robot_at="floor-0",
            holding={"right": "cup-0"},
        ),
        speech_reaction({"kind": "move", "near": "the shelf"}),
    )
    s.issue("handover", {"target": "emily"})
    fire(s)
    assert s.advance().output == "success"
    assert (s.scene.people["emily"].place, s.scene.people["emily"].at) == ("hall", "floor-3")
    assert s.scene.people["emily"].holding == {"right": "cup-0"}


def test_the_middle_measures_her_reach_where_she_stands(tmp_path) -> None:
    world = two_room_world(tmp_path)
    gives = ("right", "cup-0", "emily", "right")
    near = scene_with(
        {"cup-0": ThingInScene(kind="cup", place=None, at=None)},
        people={"emily": two_room_emily(at="floor-1")},
        robot_at="floor-0",
        holding={"right": "cup-0"},
    )
    far = near.model_copy(
        update={
            "people": {
                "emily": near.people["emily"].model_copy(
                    update={"place": "entrance", "at": "floor-0"}
                )
            }
        }
    )
    assert give_refusal(world.topology(near), gives) is None
    assert give_refusal(world.topology(far), gives) == MOVED_OFF


@pytest.mark.parametrize("posture", ["standing", "sitting"])
@pytest.mark.parametrize(
    "distance, outcome", [(1.1, "success"), (1.5, "success"), (1.5001, "out_of_reach")]
)
def test_handover_distance_boundary(tmp_path, posture, distance, outcome) -> None:
    w = world(tmp_path, ["person"])
    room = w.places.rooms[0]
    anchors = tuple(
        a.model_copy(update={"at": (0.125 + distance, 0.125, a.at[2])})
        if a.name == "floor-1"
        else a
        for a in room.anchors
    )
    w = w.model_copy(
        update={
            "places": w.places.model_copy(
                update={"rooms": (room.model_copy(update={"anchors": anchors}),)}
            )
        }
    )
    people = emily()
    people["emily"] = people["emily"].model_copy(update={"posture": posture})
    s = sim(tmp_path, w, things=HELD, holding={"right": "cup-0"}, people=people)
    s.issue("handover", {"target": "emily"})
    assert s.advance().output == outcome
    if outcome == "success":
        assert s.scene.people["emily"].holding == {"right": "cup-0"}
        assert s.scene.robot.holding == {}
    else:
        assert s.scene.at == START
        assert s.scene.robot.holding == {"right": "cup-0"}


def test_handover_still_requires_sight_at_extended_range(tmp_path) -> None:
    w = world(tmp_path, ["person"])
    column = w.nav.sight_targets.index("hall/floor-1")
    sights = dict(w.nav.sights)
    # Occlude only the recipient; NavMesh reads hex as integers, without padding.
    sights["hall/floor-4"] = format(int(sights["hall/floor-4"], 16) & ~(1 << column), "x")
    w = w.model_copy(update={"nav": w.nav.model_copy(update={"sights": sights})})
    s = sim(tmp_path, w, things=HELD, holding={"right": "cup-0"}, robot_at="floor-4")
    s.issue("handover", {"target": "emily"})
    assert s.advance().output == "out_of_reach"
    assert s.scene.robot.holding == {"right": "cup-0"}


def test_receiving_stops_the_gesture_at_transfer_not_before(tmp_path):
    people = emily()
    people["emily"] = people["emily"].model_copy(update={"gesture": "talk_eloquently"})
    s = sim(
        tmp_path,
        world(tmp_path, ["person"]),
        things=HELD,
        holding={"right": "cup-0"},
        people=people,
    )
    s.issue("handover", {"target": "emily"})
    s.issue("say", {"text": "one two three"})
    s.advance()
    assert s.scene.people["emily"].gesture == "talk_eloquently"
    assert s.scene.people["emily"].holding == {}
    s.advance()
    assert s.scene.people["emily"].holding == {"right": "cup-0"}
    assert s.scene.people["emily"].gesture is None
