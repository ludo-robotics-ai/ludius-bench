"""Applying the hand character actions: `put_down` and `pick_up`."""

from __future__ import annotations

import pytest
from character_fixtures import cup_in_hand, emily, scene_with, two_room_world
from floor_fixtures import placements

from ludius.episodes.reactions import PickUpAction, PutDownAction
from ludius.scene import ThingInScene
from ludius.simulator.character_actions import apply


def distant_desk_world(tmp_path):
    # Desk distances: floor-0 1.803 m, floor-2 1.5 m, floor-3 1.581 m.
    world = two_room_world(tmp_path)
    rooms = tuple(
        room.model_copy(
            update={
                "anchors": tuple(
                    anchor.model_copy(update={"at": (1.125, 1.625, 0.8)})
                    if room.name == "hall" and anchor.name == "surface-0"
                    else anchor
                    for anchor in room.anchors
                )
            }
        )
        for room in world.places.rooms
    )
    return world.model_copy(update={"places": world.places.model_copy(update={"rooms": rooms})})


def test_put_down_in_reach_rests_the_thing_and_stays_put(tmp_path):
    world = two_room_world(tmp_path)
    # floor-2 is (1.125, 0.125); the desk's surface-0 is (1.125, 0.625): half a metre.
    changed, effect = apply(
        PutDownAction(kind="put_down", on="the desk"), "emily", cup_in_hand("floor-2"), world
    )
    thing = changed.things["cup-0"]
    assert (thing.place, thing.at) == ("hall", "surface-0")
    assert changed.people["emily"].holding == {}
    assert changed.people["emily"].at == "floor-2"
    assert effect == {
        "people": {"emily": {"holding": {"from": {"right": "cup-0"}, "to": {}}}},
        "things": {
            "cup-0": {
                "place": {"from": None, "to": "hall"},
                "at": {"from": None, "to": "surface-0"},
            }
        },
    }


def test_put_down_out_of_reach_approaches_first(tmp_path):
    world = distant_desk_world(tmp_path)
    changed, effect = apply(
        PutDownAction(kind="put_down", on="the desk"), "emily", cup_in_hand("floor-0"), world
    )
    assert changed.people["emily"].at == "floor-2"
    assert (changed.things["cup-0"].place, changed.things["cup-0"].at) == ("hall", "surface-0")
    assert effect["people"]["emily"]["at"] == {"from": "floor-0", "to": "floor-2"}


def test_put_down_takes_the_nearest_surface_not_the_first_matched(tmp_path):
    # The stub matches every catalogue line whose kind is in the sentence, so
    # "the desk and the shelf" matches both. From floor-3 (1.625, 0.125) the
    # shelf's surface-1 (1.625, 0.625) is 0.5 m away and the desk's surface-0
    # (1.125, 0.625) is 0.707 m: both inside the 1.5 m reach, so only the order
    # decides. `SimpleDeskFactory…` sorts before `SimpleShelfFactory…`, so a
    # first-matched rule would rest it on the desk.
    world = two_room_world(tmp_path)
    changed, _ = apply(
        PutDownAction(kind="put_down", on="the desk and the shelf"),
        "emily",
        cup_in_hand("floor-3", robot_at="floor-2"),
        world,
    )
    assert (changed.things["cup-0"].place, changed.things["cup-0"].at) == ("hall", "surface-1")
    assert changed.people["emily"].at == "floor-3"


def test_put_down_stands_a_seated_person_up_and_steps(tmp_path):
    # A seat is not a floor spot, so `_approach` cannot measure reach from it:
    # a seated character always stands and steps, even with the surface an
    # arm's length away. The action docstrings the generator reads say so.
    world = two_room_world(tmp_path)
    scene = scene_with(
        {"cup-0": ThingInScene(kind="cup", place=None, at=None)},
        people={"emily": emily(posture="sitting", at="seat-0", holding={"right": "cup-0"})},
        robot_at="floor-3",
    )
    changed, effect = apply(PutDownAction(kind="put_down", on="the desk"), "emily", scene, world)
    person = changed.people["emily"]
    assert (person.place, person.at, person.posture) == ("hall", "floor-2", "standing")
    assert (changed.things["cup-0"].place, changed.things["cup-0"].at) == ("hall", "surface-0")
    assert effect["people"]["emily"]["posture"] == {"from": "sitting", "to": "standing"}


def test_put_down_with_no_spot_in_reach_of_any_free_floor_raises(tmp_path):
    world = distant_desk_world(tmp_path)
    scene = scene_with(
        {"cup-0": ThingInScene(kind="cup", place=None, at=None)},
        people={
            "emily": emily(at="floor-0", holding={"right": "cup-0"}),
            "bob": emily(avatar="Male_Adult_01", at="floor-2"),
            "cat": emily(avatar="Male_Adult_01", at="floor-3"),
        },
        robot_at="floor-1",
    )
    with pytest.raises(
        ValueError, match="no free floor spot puts hall/surface-0 within emily's reach"
    ):
        apply(PutDownAction(kind="put_down", on="the desk"), "emily", scene, world)


def test_put_down_on_a_full_surface_raises(tmp_path):
    world = two_room_world(tmp_path)
    scene = scene_with(
        {
            "cup-0": ThingInScene(kind="cup", place=None, at=None),
            "cup-1": ThingInScene(kind="cup", place="hall", at="surface-0"),
        },
        people={"emily": emily(at="floor-2", holding={"right": "cup-0"})},
        robot_at="floor-3",
    )
    with pytest.raises(ValueError, match="nothing matching 'the desk' has a free surface spot"):
        apply(PutDownAction(kind="put_down", on="the desk"), "emily", scene, world)


def test_put_down_with_empty_hands_raises(tmp_path):
    world = two_room_world(tmp_path)
    with pytest.raises(KeyError, match="both hands are empty"):
        apply(PutDownAction(kind="put_down", on="the desk"), "emily", scene_with(), world)


def test_pick_up_in_reach_takes_the_right_hand_first(tmp_path):
    world = two_room_world(tmp_path)
    scene = scene_with(
        {"cup-0": ThingInScene(kind="cup", place="hall", at="surface-0")},
        people={"emily": emily(at="floor-2")},
        robot_at="floor-3",
    )
    changed, effect = apply(PickUpAction(kind="pick_up", object="the cup"), "emily", scene, world)
    assert changed.people["emily"].holding == {"right": "cup-0"}
    assert (changed.things["cup-0"].place, changed.things["cup-0"].at) == (None, None)
    assert effect["things"]["cup-0"]["place"] == {"from": "hall", "to": None}


def test_pick_up_out_of_reach_approaches_first(tmp_path):
    world = distant_desk_world(tmp_path)
    scene = scene_with(
        {"cup-0": ThingInScene(kind="cup", place="hall", at="surface-0")},
        people={"emily": emily(at="floor-0")},
        robot_at="floor-3",
    )
    changed, _ = apply(PickUpAction(kind="pick_up", object="the cup"), "emily", scene, world)
    assert changed.people["emily"].at == "floor-2"
    assert changed.people["emily"].holding == {"right": "cup-0"}


def test_pick_up_skips_things_in_anyones_hand(tmp_path):
    world = two_room_world(tmp_path)
    scene = scene_with(
        {"cup-0": ThingInScene(kind="cup", place=None, at=None)},
        people={
            "emily": emily(at="floor-1"),
            "bob": emily(avatar="Male_Adult_01", at="floor-3", holding={"left": "cup-0"}),
        },
    )
    with pytest.raises(KeyError, match="nothing matching 'the cup' is resting anywhere"):
        apply(PickUpAction(kind="pick_up", object="the cup"), "emily", scene, world)


def test_pick_up_with_both_hands_full_raises(tmp_path):
    world = two_room_world(tmp_path)
    scene = scene_with(
        {
            "cup-0": ThingInScene(kind="cup", place=None, at=None),
            "cup-1": ThingInScene(kind="cup", place=None, at=None),
            "cup-2": ThingInScene(kind="cup", place="hall", at="surface-0"),
        },
        people={"emily": emily(at="floor-2", holding={"right": "cup-0", "left": "cup-1"})},
        robot_at="floor-3",
    )
    with pytest.raises(ValueError, match="emily has no free hand"):
        apply(PickUpAction(kind="pick_up", object="the cup"), "emily", scene, world)


def test_pick_up_in_reach_clears_an_arm_gesture(tmp_path):
    # The renderer refuses an arm gesture on a carrying hand, so a hand that
    # fills drops the gesture whether or not the actor had to step first.
    world = two_room_world(tmp_path)
    scene = scene_with(
        {"cup-0": ThingInScene(kind="cup", place="hall", at="surface-0")},
        people={"emily": emily(at="floor-2", gesture="arms_crossed")},
        robot_at="floor-3",
    )
    changed, effect = apply(PickUpAction(kind="pick_up", object="the cup"), "emily", scene, world)
    assert changed.people["emily"].at == "floor-2"
    assert changed.people["emily"].gesture is None
    assert effect["people"]["emily"]["gesture"] == {"from": "arms_crossed", "to": None}


def test_pick_up_out_of_reach_clears_an_arm_gesture_too(tmp_path):
    world = distant_desk_world(tmp_path)
    scene = scene_with(
        {"cup-0": ThingInScene(kind="cup", place="hall", at="surface-0")},
        people={"emily": emily(at="floor-0", gesture="arms_crossed")},
        robot_at="floor-3",
    )
    changed, effect = apply(PickUpAction(kind="pick_up", object="the cup"), "emily", scene, world)
    assert changed.people["emily"].at == "floor-2"
    assert changed.people["emily"].gesture is None
    assert effect["people"]["emily"]["gesture"] == {"from": "arms_crossed", "to": None}


def test_pick_up_while_lying_on_the_floor_is_refused(tmp_path):
    world = two_room_world(tmp_path).model_copy(update={"floor_placements": placements()})
    scene = scene_with(
        {"cup-0": ThingInScene(kind="cup", place="hall", at="surface-0")},
        people={
            "emily": emily(posture="lying_on_floor", at="floor-0", floor_placement="hall/fall-0")
        },
        robot_at="floor-3",
    )
    with pytest.raises(
        ValueError,
        match="pick_up requires a standing or sitting character; emily is lying_on_floor",
    ):
        apply(PickUpAction(kind="pick_up", object="the cup"), "emily", scene, world)


def test_put_down_in_reach_keeps_the_facing_and_gaze_she_already_had(tmp_path):
    # `_approach` answers "in reach from where she stands" before it considers
    # stepping, so the spot emily is on never becomes a step and `_stepped` is
    # never handed it: `facing` and `lookat` survive the action. That is why
    # `_free_floor` is called there without the mover's own spot added back —
    # a target in reach from it has already returned on the first loop.
    world = two_room_world(tmp_path)
    scene = scene_with(
        {"cup-0": ThingInScene(kind="cup", place=None, at=None)},
        people={
            "emily": emily(at="floor-2", holding={"right": "cup-0"}, facing="robot", lookat="robot")
        },
        robot_at="floor-3",
    )
    changed, effect = apply(PutDownAction(kind="put_down", on="the desk"), "emily", scene, world)
    person = changed.people["emily"]
    assert (person.at, person.facing, person.lookat) == ("floor-2", "robot", "robot")
    assert set(effect["people"]["emily"]) == {"holding"}
