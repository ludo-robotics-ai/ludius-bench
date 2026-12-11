"""Applying the body character actions: move, leave, arrive, stand, gesture and look."""

from __future__ import annotations

import pytest
from character_fixtures import DESK, SOFA, emily, scene_with, two_room_world
from floor_fixtures import placements

from ludius.episodes.reactions import (
    ArriveAction,
    GestureAction,
    LeaveAction,
    LookAction,
    MoveAction,
    StandAction,
)
from ludius.scene import ThingInScene
from ludius.simulator.character_actions import apply


def test_two_room_world_resolves_furniture_and_people(tmp_path):
    world = two_room_world(tmp_path)
    scene = scene_with()
    assert set(world.spots()) == {
        "hall/floor-0",
        "hall/floor-1",
        "hall/floor-2",
        "hall/floor-3",
        "entrance/floor-0",
        "entrance/floor-1",
    }
    assert world.resolve("the desk", scene, category="object").ids == (DESK,)
    assert world.resolve("the sofa", scene, category="object").ids == (SOFA,)
    assert world.resolve("emily", scene, category="person").ids == ("emily",)
    assert emily(posture="sitting", at="seat-0").at == "seat-0"


def test_move_to_a_room_takes_the_nearest_free_floor_spot(tmp_path):
    world = two_room_world(tmp_path)
    changed, effect = apply(
        MoveAction(kind="move", to="entrance", facing="away"), "emily", scene_with(), world
    )
    person = changed.people["emily"]
    assert (person.place, person.at, person.posture, person.facing) == (
        "entrance",
        "floor-0",
        "standing",
        "away",
    )
    assert effect == {
        "people": {
            "emily": {
                "place": {"from": "hall", "to": "entrance"},
                "at": {"from": "floor-1", "to": "floor-0"},
                "facing": {"from": None, "to": "away"},
            }
        }
    }


def test_move_skips_spots_people_and_the_robot_stand_on(tmp_path):
    world = two_room_world(tmp_path)
    # Emily comes in from entrance/floor-0 (2.625, 0.125). The two hall anchors
    # nearest her are taken — bob on floor-3 (1.0 m away) and the robot on
    # floor-2 (1.5 m) — so she takes floor-1, the nearest of what is left.
    # She is in another room, so her own anchor is not among the candidates.
    people = {
        "emily": emily(place="entrance", at="floor-0"),
        "bob": emily(avatar="Male_Adult_01", at="floor-3"),
    }
    changed, _ = apply(
        MoveAction(kind="move", to="hall"), "emily", scene_with(people=people), world
    )
    assert changed.people["emily"].at == "floor-1"


def test_move_near_resolves_through_the_matcher_and_sights_the_target(tmp_path):
    world = two_room_world(tmp_path)
    scene = scene_with(robot_at="floor-3")
    changed, _ = apply(MoveAction(kind="move", near="the shelf"), "emily", scene, world)
    # The shelf sits at x=1.625; floor-3 is the robot's, so floor-2 is the nearest free spot.
    assert changed.people["emily"].at == "floor-2"
    assert world.resolutions_path.is_file()
    assert "the shelf" in world.resolutions_path.read_text()


def test_move_near_nothing_raises(tmp_path):
    world = two_room_world(tmp_path)
    with pytest.raises(KeyError, match="nothing matching 'the piano'"):
        apply(MoveAction(kind="move", near="the piano"), "emily", scene_with(), world)


@pytest.mark.parametrize("robot_at, expected", [("floor-2", "floor-1"), ("floor-3", "floor-2")])
def test_move_near_robot_uses_its_current_anchor_without_matching(tmp_path, robot_at, expected):
    # Hall anchors are 0.5 m apart. Excluding the robot's own anchor, floor-2
    # ties floor-1 with floor-3 and picks the lower name; floor-3 picks floor-2.
    world = two_room_world(tmp_path)
    scene = scene_with(robot_at=robot_at, people={"emily": emily(place="entrance", at="floor-0")})
    changed, _ = apply(MoveAction(kind="move", near="robot"), "emily", scene, world)
    assert (changed.people["emily"].place, changed.people["emily"].at) == ("hall", expected)
    assert changed.robot == scene.robot
    assert not world.resolutions_path.exists()


def test_move_from_out_of_the_house_raises(tmp_path):
    world = two_room_world(tmp_path)
    out = {"emily": emily(place=None, at=None, occupation="out")}
    with pytest.raises(ValueError, match="emily is not in the house"):
        apply(MoveAction(kind="move", to="hall"), "emily", scene_with(people=out), world)


def test_move_stands_a_seated_person_up_and_clears_gaze(tmp_path):
    world = two_room_world(tmp_path)
    seated = {"emily": emily(posture="sitting", at="seat-0", lookat="robot")}
    changed, _ = apply(
        MoveAction(kind="move", to="entrance"), "emily", scene_with(people=seated), world
    )
    person = changed.people["emily"]
    assert (person.posture, person.lookat, person.gesture) == ("standing", None, None)


def test_leave_takes_the_person_and_their_things_out(tmp_path):
    world = two_room_world(tmp_path)
    scene = scene_with(
        {"cup-0": ThingInScene(kind="cup", place=None, at=None)},
        people={"emily": emily(holding={"right": "cup-0"}, facing="robot")},
    )
    changed, effect = apply(LeaveAction(kind="leave"), "emily", scene, world)
    person = changed.people["emily"]
    assert (person.place, person.at, person.occupation, person.facing) == (None, None, "out", None)
    assert person.holding == {"right": "cup-0"}
    assert effect["people"]["emily"]["occupation"] == {"from": "home", "to": "out"}
    assert "things" not in effect


def test_leave_when_already_out_raises(tmp_path):
    world = two_room_world(tmp_path)
    out = {"emily": emily(place=None, at=None, occupation="out")}
    with pytest.raises(ValueError, match="emily is not in the house"):
        apply(LeaveAction(kind="leave"), "emily", scene_with(people=out), world)


def test_arrive_places_the_person_on_the_first_free_entrance_spot(tmp_path):
    world = two_room_world(tmp_path)
    people = {
        "emily": emily(place=None, at=None, occupation="out"),
        "bob": emily(avatar="Male_Adult_01", place="entrance", at="floor-0"),
    }
    changed, effect = apply(
        ArriveAction(kind="arrive", facing="robot"), "emily", scene_with(people=people), world
    )
    person = changed.people["emily"]
    assert (person.place, person.at, person.occupation, person.facing) == (
        "entrance",
        "floor-1",
        "home",
        "robot",
    )
    assert effect["people"]["emily"]["occupation"] == {"from": "out", "to": "home"}


def test_arrive_at_a_named_spot_takes_it_and_refuses_a_taken_one(tmp_path):
    world = two_room_world(tmp_path)
    people = {
        "emily": emily(place=None, at=None, occupation="out"),
        "bob": emily(avatar="Male_Adult_01", place="entrance", at="floor-0"),
    }
    out = scene_with(people={"emily": people["emily"]})
    changed, _ = apply(ArriveAction(kind="arrive", at="floor-1"), "emily", out, world)
    assert (changed.people["emily"].place, changed.people["emily"].at) == ("entrance", "floor-1")
    with pytest.raises(ValueError, match="entrance/floor-0 is not a free entrance floor spot"):
        apply(ArriveAction(kind="arrive", at="floor-0"), "emily", scene_with(people=people), world)


def test_arrive_when_inside_raises(tmp_path):
    world = two_room_world(tmp_path)
    with pytest.raises(ValueError, match="emily is already in the house"):
        apply(ArriveAction(kind="arrive"), "emily", scene_with(), world)


def test_arrive_with_a_full_entrance_raises(tmp_path):
    world = two_room_world(tmp_path)
    people = {
        "emily": emily(place=None, at=None, occupation="out"),
        "bob": emily(avatar="Male_Adult_01", place="entrance", at="floor-0"),
        "cat": emily(avatar="Male_Adult_01", place="entrance", at="floor-1"),
    }
    with pytest.raises(ValueError, match="entrance has no free floor spot"):
        apply(ArriveAction(kind="arrive"), "emily", scene_with(people=people), world)


def test_stand_moves_to_the_nearest_free_floor_spot_of_the_room(tmp_path):
    world = two_room_world(tmp_path)
    seated = {"emily": emily(posture="sitting", at="seat-0", lookat="robot")}
    changed, effect = apply(StandAction(kind="stand"), "emily", scene_with(people=seated), world)
    person = changed.people["emily"]
    # The seat is at (0.125, 0.625); floor-0 at (0.125, 0.125) is closest.
    assert (person.place, person.at, person.posture, person.lookat) == (
        "hall",
        "floor-0",
        "standing",
        None,
    )
    assert effect["people"]["emily"]["posture"] == {"from": "sitting", "to": "standing"}


def test_stand_while_standing_raises(tmp_path):
    world = two_room_world(tmp_path)
    with pytest.raises(ValueError, match="stand requires a sitting character; emily is standing"):
        apply(StandAction(kind="stand"), "emily", scene_with(), world)


def test_gesture_sets_and_clears(tmp_path):
    world = two_room_world(tmp_path)
    posed, effect = apply(
        GestureAction(kind="gesture", gesture="arms_crossed"), "emily", scene_with(), world
    )
    assert posed.people["emily"].gesture == "arms_crossed"
    assert effect == {"people": {"emily": {"gesture": {"from": None, "to": "arms_crossed"}}}}
    cleared, _ = apply(GestureAction(kind="gesture", gesture="none"), "emily", posed, world)
    assert cleared.people["emily"].gesture is None


def test_gesture_from_out_of_the_house_raises(tmp_path):
    world = two_room_world(tmp_path)
    out = {"emily": emily(place=None, at=None, occupation="out")}
    with pytest.raises(ValueError, match="emily is not in the house"):
        apply(
            GestureAction(kind="gesture", gesture="shrug"),
            "emily",
            scene_with(people=out),
            world,
        )


def test_look_from_out_of_the_house_raises(tmp_path):
    world = two_room_world(tmp_path)
    out = {"emily": emily(place=None, at=None, occupation="out")}
    with pytest.raises(ValueError, match="emily is not in the house"):
        apply(LookAction(kind="look", at="robot"), "emily", scene_with(people=out), world)


def test_arrive_clears_a_gaze_and_a_gesture_carried_out_of_the_house(tmp_path):
    # `_move`, `_leave` and `_stand` all clear both; `arrive` is the one that
    # puts a body back in a room, so a stale shrug would be drawn on it.
    world = two_room_world(tmp_path)
    people = {
        "emily": emily(place=None, at=None, occupation="out", lookat="bob", gesture="shrug"),
        "bob": emily(avatar="Male_Adult_01", at="floor-3"),
    }
    changed, effect = apply(ArriveAction(kind="arrive"), "emily", scene_with(people=people), world)
    person = changed.people["emily"]
    assert (person.lookat, person.gesture) == (None, None)
    assert effect["people"]["emily"]["gesture"] == {"from": "shrug", "to": None}
    assert effect["people"]["emily"]["lookat"] == {"from": "bob", "to": None}


def test_gesture_while_holding_raises_but_clearing_is_allowed(tmp_path):
    world = two_room_world(tmp_path)
    scene = scene_with(
        {"cup-0": ThingInScene(kind="cup", place=None, at=None)},
        people={"emily": emily(holding={"right": "cup-0"})},
    )
    with pytest.raises(ValueError, match="emily is holding something; a gesture needs free hands"):
        apply(GestureAction(kind="gesture", gesture="shrug"), "emily", scene, world)
    cleared, _ = apply(GestureAction(kind="gesture", gesture="none"), "emily", scene, world)
    assert cleared.people["emily"].gesture is None


def test_gesture_while_seated_raises(tmp_path):
    world = two_room_world(tmp_path)
    seated = {"emily": emily(posture="sitting", at="seat-0")}
    with pytest.raises(ValueError, match="gesture requires a standing character; emily is sitting"):
        apply(
            GestureAction(kind="gesture", gesture="arms_crossed"),
            "emily",
            scene_with(people=seated),
            world,
        )


def test_look_at_robot_away_and_a_sentence(tmp_path):
    world = two_room_world(tmp_path)
    scene = scene_with({"cup-0": ThingInScene(kind="cup", place="hall", at="surface-0")})
    at_robot, _ = apply(LookAction(kind="look", at="robot"), "emily", scene, world)
    assert at_robot.people["emily"].lookat == "robot"
    away, effect = apply(LookAction(kind="look", at="away"), "emily", at_robot, world)
    assert away.people["emily"].lookat is None
    assert effect == {"people": {"emily": {"lookat": {"from": "robot", "to": None}}}}
    at_cup, _ = apply(LookAction(kind="look", at="the cup"), "emily", scene, world)
    assert at_cup.people["emily"].lookat == "cup-0"


def test_look_at_a_person(tmp_path):
    world = two_room_world(tmp_path)
    people = {"emily": emily(), "bob": emily(avatar="Male_Adult_01", at="floor-3")}
    changed, _ = apply(LookAction(kind="look", at="bob"), "emily", scene_with(people=people), world)
    assert changed.people["emily"].lookat == "bob"


def test_look_at_furniture_is_refused(tmp_path):
    world = two_room_world(tmp_path)
    with pytest.raises(KeyError, match="nothing matching 'the desk' is a person or a thing"):
        apply(LookAction(kind="look", at="the desk"), "emily", scene_with(), world)


def test_move_skips_a_spot_blocked_by_a_fallen_body(tmp_path):
    world = two_room_world(tmp_path).model_copy(update={"floor_placements": placements()})
    people = {
        "emily": emily(at="floor-1"),
        "bob": emily(posture="lying_on_floor", at="floor-0", floor_placement="hall/fall-0"),
    }
    scene = scene_with(people=people, robot_at="seat-0")
    # Emily's own floor-1 is a candidate for her own move — the move vacates
    # it — so at zero distance it would win outright. The body at floor-0 has
    # bounds_min=(-0.5, -0.05, 0.01), bounds_max=(0.65, 0.3, 0.35);
    # robot_motion_blocked expands those by ROBOT_R_M=0.445 in x and y, giving
    # x in [-0.945, 1.095] and y in [-0.495, 0.745]. floor-1 (0.625, 0.125)
    # falls inside that box and is blocked, own spot or not; floor-2's x=1.125
    # is just outside it (1.125 > 1.095), so floor-2 is the nearest spot left.
    changed, _ = apply(MoveAction(kind="move", to="hall"), "emily", scene, world)
    assert changed.people["emily"].at == "floor-2"


def test_move_while_lying_on_the_floor_is_refused(tmp_path):
    # `_move` writes `posture="standing", floor_placement=None`, the same back
    # door out of a fall `_leave` was closed against.
    world = two_room_world(tmp_path).model_copy(update={"floor_placements": placements()})
    people = {"emily": emily(posture="lying_on_floor", at="floor-0", floor_placement="hall/fall-0")}
    with pytest.raises(
        ValueError, match="move requires a standing or sitting character; emily is lying_on_floor"
    ):
        apply(MoveAction(kind="move", to="entrance"), "emily", scene_with(people=people), world)


def test_leave_while_lying_on_the_floor_is_refused(tmp_path):
    # `_leave` writes `posture="standing"`, so without this check it would be a
    # fall recovery the spec puts out of scope.
    world = two_room_world(tmp_path).model_copy(update={"floor_placements": placements()})
    people = {"emily": emily(posture="lying_on_floor", at="floor-0", floor_placement="hall/fall-0")}
    with pytest.raises(
        ValueError, match="leave requires a standing or sitting character; emily is lying_on_floor"
    ):
        apply(LeaveAction(kind="leave"), "emily", scene_with(people=people), world)


def test_look_while_lying_on_the_floor_is_refused(tmp_path):
    world = two_room_world(tmp_path)
    people = {"emily": emily(posture="lying_on_floor", at="floor-0", floor_placement="hall/fall-0")}
    with pytest.raises(ValueError, match="emily is lying on the floor and cannot look"):
        apply(LookAction(kind="look", at="robot"), "emily", scene_with(people=people), world)


def test_move_to_a_room_may_land_on_the_movers_own_spot(tmp_path):
    # Every hall anchor is taken: bob on floor-0, the robot on floor-2, cat on
    # floor-3 — and emily herself on floor-1. The move vacates floor-1 as it
    # runs, so hers is the one free anchor of the room and she stays on it.
    world = two_room_world(tmp_path)
    people = {
        "emily": emily(at="floor-1"),
        "bob": emily(avatar="Male_Adult_01", at="floor-0"),
        "cat": emily(avatar="Male_Adult_01", at="floor-3"),
    }
    changed, effect = apply(
        MoveAction(kind="move", to="hall"), "emily", scene_with(people=people), world
    )
    person = changed.people["emily"]
    assert (person.place, person.at, person.posture) == ("hall", "floor-1", "standing")
    assert effect == {}


def test_move_near_may_land_on_the_movers_own_spot(tmp_path):
    # Both rooms are full but for emily's own hall/floor-1, which sights the
    # shelf: the move is satisfied where she already stands.
    world = two_room_world(tmp_path)
    people = {
        "emily": emily(at="floor-1"),
        "bob": emily(avatar="Male_Adult_01", at="floor-0"),
        "cat": emily(avatar="Male_Adult_01", at="floor-3"),
        "dan": emily(avatar="Male_Adult_01", place="entrance", at="floor-0"),
        "eve": emily(avatar="Male_Adult_01", place="entrance", at="floor-1"),
    }
    changed, _ = apply(
        MoveAction(kind="move", near="the shelf"), "emily", scene_with(people=people), world
    )
    person = changed.people["emily"]
    assert (person.place, person.at) == ("hall", "floor-1")


def test_look_takes_the_in_house_match_over_one_carried_away(tmp_path):
    # "the cup" matches both cups. cup-0 went out of the house in bob's hand,
    # so nothing can say where it is; cup-1 is on the desk and is the answer.
    world = two_room_world(tmp_path)
    scene = scene_with(
        {
            "cup-0": ThingInScene(kind="cup", place=None, at=None),
            "cup-1": ThingInScene(kind="cup", place="hall", at="surface-0"),
        },
        people={"emily": emily(), "bob": _gone_with_the_cup()},
    )
    changed, _ = apply(LookAction(kind="look", at="the cup"), "emily", scene, world)
    assert changed.people["emily"].lookat == "cup-1"


def test_look_at_only_a_thing_carried_away_finds_nothing(tmp_path):
    # The one match cannot be located, so the action is the not-found refusal
    # every unmatched sentence gets, not locate's "not in the house right now".
    world = two_room_world(tmp_path)
    scene = scene_with(
        {"cup-0": ThingInScene(kind="cup", place=None, at=None)},
        people={"emily": emily(), "bob": _gone_with_the_cup()},
    )
    with pytest.raises(KeyError, match="nothing matching 'the cup' could be found"):
        apply(LookAction(kind="look", at="the cup"), "emily", scene, world)


def _gone_with_the_cup():
    """Out of the house, still holding cup-0: `leave` keeps `holding`."""
    return emily(
        avatar="Male_Adult_01",
        place=None,
        at=None,
        occupation="out",
        holding={"right": "cup-0"},
    )
