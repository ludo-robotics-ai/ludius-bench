"""Authoring-time validation of character actions: what `validate_references` refuses.

The sequences with a fall in them are `test_character_fall_authoring`.
"""

from __future__ import annotations

import pytest
from character_fixtures import (
    DESK,
    SOFA,
    emily,
    model,
    two_reactions,
    two_room_world,
    validate,
)

from ludius.episodes.model import UserModel
from ludius.episodes.reactions import CHARACTER_ACTIONS, validate_references
from ludius.house.places import Anchor
from ludius.scene import ThingInScene
from ludius.simulator.commands import surface_spots


def test_every_character_action_kind_parses_and_is_listed():
    kinds = [
        {"kind": "move", "to": "entrance"},
        {"kind": "move", "near": "the desk", "facing": "robot"},
        {"kind": "leave"},
        {"kind": "arrive", "facing": "away"},
        {"kind": "stand"},
        {"kind": "gesture", "gesture": "arms_crossed"},
        {"kind": "gesture", "gesture": "none"},
        {"kind": "look", "at": "robot"},
        {"kind": "put_down", "on": "the desk"},
        {"kind": "put_down", "on": "the desk", "hand": "left"},
        {"kind": "pick_up", "object": "the cup"},
    ]
    actions = model(*kinds)["emily"].reactions[0].response.actions
    assert [a.kind for a in actions] == [k["kind"] for k in kinds]
    assert {cls.model_fields["kind"].annotation.__args__[0] for cls in CHARACTER_ACTIONS} == {
        "move",
        "leave",
        "arrive",
        "stand",
        "gesture",
        "look",
        "put_down",
        "pick_up",
    }


def test_move_needs_exactly_one_destination():
    with pytest.raises(ValueError, match="exactly one of to, near"):
        model({"kind": "move"})
    with pytest.raises(ValueError, match="exactly one of to, near"):
        model({"kind": "move", "to": "hall", "near": "the desk"})


def test_move_to_an_unknown_room_is_refused(tmp_path):
    with pytest.raises(KeyError, match="no room 'attic'"):
        validate(tmp_path, model({"kind": "move", "to": "attic"}))


def test_facing_must_be_robot_away_or_a_cast_member(tmp_path):
    validate(tmp_path, model({"kind": "move", "to": "entrance", "facing": "away"}))
    with pytest.raises(ValueError, match="act: facing 'bob'"):
        validate(tmp_path, model({"kind": "move", "to": "entrance", "facing": "bob"}))
    with pytest.raises(ValueError, match="act: facing 'emily'"):
        validate(
            tmp_path,
            model({"kind": "arrive", "facing": "emily"}),
            people={"emily": emily(place=None, at=None, occupation="out")},
        )


def test_arrive_needs_a_measured_entrance(tmp_path):
    world = two_room_world(tmp_path)
    without = world.places.model_copy(
        update={"rooms": tuple(r for r in world.places.rooms if r.name != "entrance")}
    )
    with pytest.raises(KeyError, match="no room 'entrance'"):
        validate_references(
            model({"kind": "arrive"}),
            {"emily": emily(place=None, at=None, occupation="out")},
            without,
            {},
        )


def test_arrive_at_names_an_entrance_floor_spot(tmp_path):
    out = {"emily": emily(place=None, at=None, occupation="out")}
    validate(tmp_path, model({"kind": "arrive", "at": "floor-1"}), people=out)
    with pytest.raises(KeyError, match="no anchor 'floor-9' in entrance"):
        validate(tmp_path, model({"kind": "arrive", "at": "floor-9"}), people=out)
    world = two_room_world(tmp_path)
    shelf = Anchor(name="surface-0", kind="surface", at=(0, 0, 0.8), clear_m=0.2, source="desk")
    places = world.places.model_copy(
        update={
            "rooms": tuple(
                r.model_copy(update={"anchors": (*r.anchors, shelf)}) if r.name == "entrance" else r
                for r in world.places.rooms
            )
        }
    )
    with pytest.raises(ValueError, match="act: arrive at entrance/surface-0, which is not a floor"):
        validate_references(model({"kind": "arrive", "at": "surface-0"}), out, places, {})


def test_stand_is_refused_on_a_standing_setup(tmp_path):
    with pytest.raises(ValueError, match="act: stand requires a sitting owner"):
        validate(tmp_path, model({"kind": "stand"}))
    validate(
        tmp_path, model({"kind": "stand"}), people={"emily": emily(posture="sitting", at="seat-0")}
    )


def test_gesture_is_refused_on_a_seated_setup(tmp_path):
    with pytest.raises(ValueError, match="act: gesture requires a standing owner"):
        validate(
            tmp_path,
            model({"kind": "gesture", "gesture": "arms_crossed"}),
            people={"emily": emily(posture="sitting", at="seat-0")},
        )


def test_gesture_is_refused_on_a_setup_holding_something(tmp_path):
    held = {"emily": emily(holding={"right": "cup-0"})}
    things = {"cup-0": ThingInScene(kind="cup", place=None, at=None)}
    with pytest.raises(ValueError, match="act: gesture requires free hands"):
        validate(
            tmp_path,
            model({"kind": "gesture", "gesture": "arms_crossed"}),
            people=held,
            things=things,
        )
    # Clearing needs no hand: `_gesture` only refuses a gesture that is not `none`.
    validate(tmp_path, model({"kind": "gesture", "gesture": "none"}), people=held, things=things)


def test_put_down_is_refused_on_empty_hands(tmp_path):
    with pytest.raises(ValueError, match="act: put_down requires something in hand"):
        validate(tmp_path, model({"kind": "put_down", "on": "the desk"}))


def test_put_down_with_two_things_needs_a_hand(tmp_path):
    held = {"emily": emily(holding={"right": "cup-0", "left": "cup-1"})}
    things = {
        "cup-0": ThingInScene(kind="cup", place=None, at=None),
        "cup-1": ThingInScene(kind="cup", place=None, at=None),
    }
    with pytest.raises(ValueError, match="act: put_down must name the hand"):
        validate(
            tmp_path, model({"kind": "put_down", "on": "the desk"}), people=held, things=things
        )
    with pytest.raises(ValueError, match="act: the left hand is empty"):
        validate(
            tmp_path,
            model({"kind": "put_down", "on": "the desk", "hand": "left"}),
            people={"emily": emily(holding={"right": "cup-0"})},
            things={"cup-0": ThingInScene(kind="cup", place=None, at=None)},
        )


def test_pick_up_needs_a_free_hand(tmp_path):
    held = {"emily": emily(holding={"right": "cup-0", "left": "cup-1"})}
    things = {
        "cup-0": ThingInScene(kind="cup", place=None, at=None),
        "cup-1": ThingInScene(kind="cup", place=None, at=None),
    }
    with pytest.raises(ValueError, match="act: pick_up requires a free hand"):
        validate(
            tmp_path, model({"kind": "pick_up", "object": "the cup"}), people=held, things=things
        )


def test_stand_then_gesture_validates_against_the_updated_posture(tmp_path):
    validate(
        tmp_path,
        model({"kind": "stand"}, {"kind": "gesture", "gesture": "arms_crossed"}),
        people={"emily": emily(posture="sitting", at="seat-0")},
    )


def test_pick_up_twice_from_empty_hands_validates_then_a_third_is_refused(tmp_path):
    validate(
        tmp_path,
        model(
            {"kind": "pick_up", "object": "the cup"},
            {"kind": "pick_up", "object": "the cup"},
        ),
        people={"emily": emily(holding={})},
    )
    with pytest.raises(ValueError, match="act: pick_up requires a free hand"):
        validate(
            tmp_path,
            model(
                {"kind": "pick_up", "object": "the cup"},
                {"kind": "pick_up", "object": "the cup"},
                {"kind": "pick_up", "object": "the cup"},
            ),
            people={"emily": emily(holding={})},
        )


def test_put_down_twice_with_one_thing_held_refuses_the_second(tmp_path):
    with pytest.raises(ValueError, match="act: put_down requires something in hand"):
        validate(
            tmp_path,
            model({"kind": "put_down", "on": "the desk"}, {"kind": "put_down", "on": "the desk"}),
            people={"emily": emily(holding={"right": "cup-0"})},
            things={"cup-0": ThingInScene(kind="cup", place=None, at=None)},
        )


def test_stand_twice_refuses_the_second(tmp_path):
    with pytest.raises(ValueError, match="act: stand requires a sitting owner"):
        validate(
            tmp_path,
            model({"kind": "stand"}, {"kind": "stand"}),
            people={"emily": emily(posture="sitting", at="seat-0")},
        )


def test_a_sibling_reaction_that_stands_the_owner_up_lifts_the_setup_posture_seed(tmp_path):
    # Reactions fire on events in an order authoring cannot know: `r2` after
    # `r1` is legal at run time, and refusing it blocks the beat the design
    # cites — stand up in one beat, gesture in a later one.
    validate(
        tmp_path,
        two_reactions([{"kind": "stand"}], [{"kind": "gesture", "gesture": "shrug"}]),
        people={"emily": emily(posture="sitting", at="seat-0")},
    )


def test_a_sibling_reaction_that_fills_a_hand_lifts_the_setup_hand_seed(tmp_path):
    validate(
        tmp_path,
        two_reactions(
            [{"kind": "pick_up", "object": "the cup"}], [{"kind": "put_down", "on": "the desk"}]
        ),
        people={"emily": emily(holding={})},
    )


def test_a_sibling_reaction_that_moves_neither_leaves_both_seeds_in_place(tmp_path):
    # `say` moves no posture and no hand, so the setup seed still decides and
    # the seated owner's gesture is refused: the check is narrowed, not gone.
    with pytest.raises(ValueError, match="r2: gesture requires a standing owner"):
        validate(
            tmp_path,
            two_reactions(
                [{"kind": "say", "text": "Hello"}], [{"kind": "gesture", "gesture": "shrug"}]
            ),
            people={"emily": emily(posture="sitting", at="seat-0")},
        )


def test_ring_doorbell_after_an_arrive_in_one_response_is_refused(tmp_path):
    # `arrive` puts the owner in the entrance, so the sequence names a ringer
    # inside the house and authoring refuses it before rollout rather than
    # leaving it to the engine mid-episode.
    with pytest.raises(ValueError, match="act: ring_doorbell owner must be out of the house"):
        validate(
            tmp_path,
            model({"kind": "arrive"}, {"kind": "ring_doorbell"}),
            people={"emily": emily(place=None, at=None, occupation="out")},
        )


def test_ring_doorbell_after_a_leave_in_one_response_is_accepted(tmp_path):
    validate(
        tmp_path,
        model({"kind": "leave"}, {"kind": "ring_doorbell"}),
        people={"emily": emily(at="floor-1")},
    )


def test_gesture_after_a_leave_in_one_response_is_refused(tmp_path):
    # `leave` writes posture "standing", so the posture check alone lets a
    # gesture through that the engine then refuses mid-episode for having no
    # body in the house.
    with pytest.raises(ValueError, match="act: gesture requires an owner in the house"):
        validate(
            tmp_path,
            model({"kind": "leave"}, {"kind": "gesture", "gesture": "arms_crossed"}),
            people={"emily": emily(at="floor-1")},
        )


def test_look_after_a_leave_in_one_response_is_refused(tmp_path):
    with pytest.raises(ValueError, match="act: look requires an owner in the house"):
        validate(
            tmp_path,
            model({"kind": "leave"}, {"kind": "look", "at": "robot"}),
            people={"emily": emily(at="floor-1")},
        )


def test_move_after_a_leave_in_one_response_is_refused(tmp_path):
    # `leave` writes posture "standing" and `move` reads posture only, so the
    # posture check alone let `[leave, move]` through to the engine's "not in
    # the house" mid-episode. Same for a reach or a put-down.
    with pytest.raises(ValueError, match="act: move requires an owner in the house"):
        validate(
            tmp_path,
            model({"kind": "leave"}, {"kind": "move", "to": "entrance"}),
            people={"emily": emily(at="floor-1")},
        )
    with pytest.raises(ValueError, match="act: pick_up requires an owner in the house"):
        validate(
            tmp_path,
            model({"kind": "leave"}, {"kind": "pick_up", "object": "the cup"}),
            people={"emily": emily(at="floor-1")},
            things={"cup-0": ThingInScene(kind="cup", place="hall", at="surface-0")},
        )


def test_arrive_on_an_owner_in_the_house_is_refused(tmp_path):
    # The mirror of `ring_doorbell`: the engine refuses an `arrive` by somebody
    # already inside, and authoring says so before rollout.
    with pytest.raises(ValueError, match="act: arrive owner must be out of the house"):
        validate(tmp_path, model({"kind": "arrive"}), people={"emily": emily(at="floor-1")})
    with pytest.raises(ValueError, match="act: arrive owner must be out of the house"):
        validate(
            tmp_path,
            model({"kind": "leave"}, {"kind": "arrive"}, {"kind": "arrive"}),
            people={"emily": emily(at="floor-1")},
        )


def received(*actions: dict) -> dict[str, UserModel]:
    return {
        "emily": UserModel.model_validate(
            {
                "reactions": [
                    {
                        "id": "act",
                        "on": {
                            "kind": "character_received_object",
                            "character": "emily",
                            "thing_kind": "cup",
                        },
                        "response": {"mode": "fixed", "actions": list(actions)},
                    }
                ]
            }
        )
    }


def test_a_receipt_starts_with_the_received_thing_in_hand(tmp_path):
    # A reaction on `character_received_object` fires with one hand more full
    # than the setup shows: the one the robot just filled. With a cup
    # already in the other hand, a `pick_up` has no hand left; with both free
    # in the setup, one is.
    things = {
        "cup-0": ThingInScene(kind="cup", place=None, at=None),
        "cup-1": ThingInScene(kind="cup", place="hall", at="surface-0"),
    }
    with pytest.raises(ValueError, match="act: pick_up requires a free hand"):
        validate(
            tmp_path,
            received({"kind": "pick_up", "object": "the cup"}),
            people={"emily": emily(holding={"right": "cup-0"})},
            things=things,
        )
    validate(
        tmp_path,
        received({"kind": "pick_up", "object": "the cup"}),
        people={"emily": emily()},
        things=things,
    )
    # `put_down` with nothing named: the setup's empty hands plus the receipt
    # is one thing held, so the hand needs no naming.
    validate(tmp_path, received({"kind": "put_down", "on": "the desk"}), things=things)


@pytest.mark.parametrize("held,received_hand", [("left", "right"), ("right", "left")])
def test_receipt_can_put_down_the_newly_filled_hand(tmp_path, held, received_hand):
    people = {"emily": emily(holding={held: "cup-0"})}
    things = {
        "cup-0": ThingInScene(kind="cup", place=None, at=None),
        "cup-1": ThingInScene(kind="cup", place="hall", at="surface-0"),
    }
    action = {"kind": "put_down", "on": "the desk", "hand": received_hand}
    validate(tmp_path, received(action), people=people, things=things)
    with pytest.raises(ValueError, match="hand is empty"):
        validate(tmp_path, model(action), people=people, things=things)
    with pytest.raises(ValueError, match="must name the hand"):
        validate(
            tmp_path,
            received({"kind": "put_down", "on": "the desk"}),
            people=people,
            things=things,
        )


def test_gesture_and_look_after_an_arrive_are_accepted(tmp_path):
    # `arrive` puts the owner back in the entrance, so the same two actions
    # are legal there.
    validate(
        tmp_path,
        model(
            {"kind": "arrive"},
            {"kind": "gesture", "gesture": "arms_crossed"},
            {"kind": "look", "at": "robot"},
        ),
        people={"emily": emily(place=None, at=None, occupation="out")},
    )


def test_a_sibling_reaction_that_crosses_the_front_door_lifts_the_ring_place_seed(tmp_path):
    # The owner the setup puts in the house may be out of it by the time `r2`
    # fires, so the ring is not refused here. The engine checks it instead:
    # `test_a_ring_from_inside_the_house_fails_mid_episode`.
    validate(
        tmp_path,
        two_reactions([{"kind": "leave"}], [{"kind": "ring_doorbell"}]),
        people={"emily": emily(at="floor-1")},
    )


def test_a_sibling_reaction_that_crosses_the_front_door_lifts_the_gesture_place_seed(tmp_path):
    # `r1` before `r2` is legal at run time, so an owner the setup leaves out
    # of the house is not out of it by the time `r2` fires.
    validate(
        tmp_path,
        two_reactions(
            [{"kind": "arrive"}],
            [{"kind": "gesture", "gesture": "arms_crossed"}, {"kind": "look", "at": "robot"}],
        ),
        people={"emily": emily(place=None, at=None, occupation="out")},
    )


def test_surface_spots_group_by_furniture_in_bake_order(tmp_path):
    grouped = surface_spots(two_room_world(tmp_path).places)
    assert [(room, a.name) for room, a in grouped[DESK]] == [("hall", "surface-0")]
    assert [(room, a.name) for room, a in grouped["SimpleShelfFactory(1).spawn_asset(1)"]] == [
        ("hall", "surface-1")
    ]
    assert SOFA not in grouped
