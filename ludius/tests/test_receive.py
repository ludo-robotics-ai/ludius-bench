"""The command that takes a held thing from a person, on `test_walk`'s corridor.

`test_handover`'s world run backwards: Emily stands on floor-1, half a metre
from the robot's floor-0, holding the cup; the robot reaches out and the cup
changes hands at the middle of the span.
"""

from __future__ import annotations

import json
from datetime import timedelta

import pytest
from character_fixtures import collisions, fire, scene_with, speech_reaction, two_room_sim
from character_fixtures import emily as standing
from test_handover import emily
from test_walk import START, sim, world

from ludius.episodes.evaluation import EventMatch
from ludius.scene import ThingInScene
from ludius.scoring.checks import matches_record
from ludius.simulator.commands import HANDOVER_SECONDS, build
from ludius.simulator.engine import BadCommand
from ludius.things import ThingKind
from ludius.things.looks import KindLook

CUP = {"cup-0": ThingInScene(kind="cup", place=None, at=None)}


def holding_cup(tmp_path, robot_holding=None, hand="right"):
    things = dict(CUP)
    if robot_holding:
        things["cup-1"] = ThingInScene(kind="cup", place=None, at=None)
    return sim(
        tmp_path,
        world(tmp_path, ["person"]),
        things=things,
        holding={robot_holding: "cup-1"} if robot_holding else None,
        people=emily(holding={hand: "cup-0"}),
    )


def receipts(tmp_path) -> list[dict]:
    rows = [json.loads(line) for line in (tmp_path / "run.jsonl").read_text().splitlines()]
    return [r for r in rows if r["record"] == "stimulus" and r["kind"] == "character_gave_object"]


def test_receive_takes_her_cup_into_a_free_hand(tmp_path) -> None:
    s = holding_cup(tmp_path)
    s.issue("receive", {"target": "emily"})
    result = s.advance()
    assert (result.command, result.output) == ("receive", "success")
    assert s.scene.at == START + timedelta(seconds=HANDOVER_SECONDS)
    assert s.scene.robot.holding == {"right": "cup-0"}
    assert s.scene.people["emily"].holding == {}
    assert s.scene.robot.facing == "floor-1"
    ((row),) = receipts(tmp_path)
    assert (row["character"], row["object_id"], row["received_with"]) == ("emily", "cup-0", "right")


def test_both_hands_reach_out_until_the_middle_and_the_record_says_so(tmp_path) -> None:
    s = holding_cup(tmp_path, hand="both")
    s.issue("receive", {"target": "emily", "hand": "both"})
    s.issue("say", {"text": "one two three"})  # 1.2 s, before the 2.0 s middle
    assert s.advance().command == "say"
    assert s.scene.view().receiving == "both"
    assert s.scene.robot.holding == {}
    assert s.advance().output == "success"
    assert s.scene.view().receiving is None
    assert s.scene.robot.holding == {"right": "cup-0"}
    (row,) = receipts(tmp_path)
    two_handed = EventMatch(
        record="stimulus",
        kind="character_gave_object",
        character="emily",
        object_id="cup-0",
        received_with="both",
    )
    assert matches_record(two_handed, row)
    assert not matches_record(two_handed.model_copy(update={"received_with": "right"}), row)


def test_both_hands_are_refused_while_one_holds(tmp_path) -> None:
    s = holding_cup(tmp_path, robot_holding="left")
    with pytest.raises(BadCommand, match="put it down to receive with both"):
        s.issue("receive", {"target": "emily", "hand": "both"})
    s.issue("receive", {"target": "emily"})
    assert s.advance().output == "success"
    assert s.scene.robot.holding == {"left": "cup-1", "right": "cup-0"}


def test_a_named_full_hand_is_refused(tmp_path) -> None:
    s = holding_cup(tmp_path, robot_holding="right")
    with pytest.raises(BadCommand, match="the right hand is holding something"):
        s.issue("receive", {"target": "emily", "hand": "right"})


def test_a_person_holding_nothing_is_found_out_by_trying(tmp_path) -> None:
    s = sim(tmp_path, world(tmp_path, ["person"]), people=emily())
    s.issue("receive", {"target": "emily", "hand": "both"})
    result = s.advance()
    assert (result.output, result.reason) == ("failed", None)
    assert s.scene.at == START + timedelta(seconds=HANDOVER_SECONDS)
    assert receipts(tmp_path) == []


def cup_and_apple(tmp_path, kinds: list[str]):
    """Emily holds the cup in her right hand and an apple in her left; the
    matcher picks the catalogue lines whose kind is one of `kinds`."""
    w = world(tmp_path, kinds)
    w = w.model_copy(
        update={
            "thing_kinds": {
                **w.thing_kinds,
                "apple": ThingKind(footprint_m=(0.08, 0.08), height_m=0.08),
            },
            "kind_looks": {
                **w.kind_looks,
                "apple": KindLook(label="apple", looks="A brown, soft apple."),
            },
        }
    )
    return sim(
        tmp_path,
        w,
        things={**CUP, "apple-0": ThingInScene(kind="apple", place=None, at=None)},
        people=emily(holding={"right": "cup-0", "left": "apple-0"}),
    )


def test_holding_two_things_object_says_which_one_to_take(tmp_path) -> None:
    s = cup_and_apple(tmp_path, ["person", "apple"])
    s.issue("receive", {"target": "emily", "object": "the brown apple"})
    assert s.advance().output == "success"
    assert s.scene.robot.holding == {"right": "apple-0"}
    assert s.scene.people["emily"].holding == {"right": "cup-0"}


def test_holding_two_things_without_object_is_found_out_by_trying(tmp_path) -> None:
    s = cup_and_apple(tmp_path, ["person", "apple"])
    s.issue("receive", {"target": "emily"})
    assert (s.advance().output, s.scene.robot.holding) == ("failed", {})
    assert s.scene.at == START + timedelta(seconds=HANDOVER_SECONDS)


def test_an_object_she_does_not_hold_is_found_out_by_trying(tmp_path) -> None:
    s = cup_and_apple(tmp_path, ["person"])
    s.issue("receive", {"target": "emily", "object": "the banana"})
    assert (s.advance().output, s.scene.robot.holding) == ("failed", {})
    assert s.scene.people["emily"].holding == {"right": "cup-0", "left": "apple-0"}
    assert receipts(tmp_path) == []


def test_a_person_out_of_reach_is_the_zero_time_answer(tmp_path) -> None:
    s = sim(
        tmp_path,
        world(tmp_path, ["person"]),
        things=CUP,
        people=emily(at=None, holding={"right": "cup-0"}),
    )
    s.issue("receive", {"target": "emily"})
    result = s.advance()
    assert (result.output, result.reason) == ("out_of_reach", "not close enough")
    assert s.scene.at == START


def test_stopped_before_the_middle_nothing_was_taken(tmp_path) -> None:
    s = holding_cup(tmp_path)
    taking = s.issue("receive", {"target": "emily"})
    s.issue("say", {"text": "one two three"})
    assert s.advance().command == "say"
    s.issue("stop", {"command_id": taking})
    assert s.advance().output == "success"
    cut = s.advance()
    assert (cut.command_id, cut.output, cut.reason) == (taking, "failed", "stopped")
    assert s.scene.robot.holding == {}
    assert s.scene.people["emily"].holding == {"right": "cup-0"}
    assert s.scene.view().receiving is None


def test_stopped_after_the_middle_the_robot_keeps_it_and_succeeds(tmp_path) -> None:
    s = holding_cup(tmp_path)
    taking = s.issue("receive", {"target": "emily"})
    s.issue("say", {"text": "one two three four five six"})
    assert s.advance().command == "say"
    s.issue("stop", {"command_id": taking})
    assert s.advance().output == "success"
    cut = s.advance()
    assert (cut.command_id, cut.output, cut.reason) == (taking, "success", None)
    assert s.scene.robot.holding == {"right": "cup-0"}
    assert s.scene.people["emily"].holding == {}


def test_received_with_is_a_filter_on_the_giving_alone() -> None:
    with pytest.raises(ValueError, match="received_with requires character_gave_object"):
        EventMatch(kind="character_received_object", received_with="both")


def offering(tmp_path, action: dict, robot_at: str = "floor-2"):
    """The two-room world with Emily on hall/floor-1 holding the cup in her
    right hand, the robot's hands empty, and `action` waiting on a line of the
    robot's so a test can `fire` it in the middle of a receive."""
    return two_room_sim(
        tmp_path,
        scene_with(
            dict(CUP),
            people={"emily": standing(holding={"right": "cup-0"})},
            robot_at=robot_at,
        ),
        speech_reaction(action),
    )


def not_taken(s, tmp_path, taking, reason: str) -> None:
    """Her action collided with the receive before its middle: the command
    ends `failed` there, nothing reached the robot's hands, the arms came
    down, and the reason rides on the run log."""
    result = s.advance()
    assert (result.command, result.command_id, result.output) == ("receive", taking, "failed")
    assert s.scene.running == ()
    assert s.scene.robot.holding == {}
    assert s.scene.view().receiving is None
    assert [(c["command"], c["character"], c["detail"]) for c in collisions(tmp_path)] == [
        ("receive", "emily", reason)
    ]
    assert receipts(tmp_path) == []


def test_a_giver_who_leaves_the_house_mid_receive_gives_nothing(tmp_path) -> None:
    s = offering(tmp_path, {"kind": "leave"})
    taking = s.issue("receive", {"target": "emily", "hand": "both"})
    fire(s)
    not_taken(s, tmp_path, taking, "a character who has left the house cannot give a held object")


def test_a_giver_who_walks_out_of_reach_mid_receive_gives_nothing(tmp_path) -> None:
    s = offering(tmp_path, {"kind": "move", "to": "entrance"}, robot_at="floor-0")
    taking = s.issue("receive", {"target": "emily"})
    fire(s)
    not_taken(
        s,
        tmp_path,
        taking,
        "a character who has moved out of the arm's reach cannot give a held object",
    )
    assert s.scene.people["emily"].holding == {"right": "cup-0"}


def test_a_giver_who_puts_it_down_mid_receive_gives_nothing(tmp_path) -> None:
    s = offering(tmp_path, {"kind": "put_down", "on": "the desk"})
    taking = s.issue("receive", {"target": "emily"})
    fire(s)
    not_taken(s, tmp_path, taking, "a character who no longer holds the object cannot give it")
    assert s.scene.things["cup-0"].place == "hall"


def test_a_giver_who_has_fallen_is_refused_the_same_way(tmp_path) -> None:
    # The two-room world has no floor placement to fall onto, so the fall is
    # written into the scene and the rule asked directly, as for a handover.
    s = offering(tmp_path, {"kind": "look", "at": "robot"})
    s.issue("receive", {"target": "emily"})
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
        build("receive", {"target": "emily"}).collision(s.world.topology(fallen), running)
        == "a fallen character cannot give a held object"
    )
