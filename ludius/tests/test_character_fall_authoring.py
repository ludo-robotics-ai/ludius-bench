"""Authoring-time validation of a fall in a character-action sequence."""

from __future__ import annotations

import pytest
from character_fixtures import emily, model, two_reactions, validate
from floor_fixtures import placements

from ludius.scene import ThingInScene


def test_pick_up_after_a_fall_in_one_response_is_refused(tmp_path):
    with pytest.raises(ValueError, match="act: pick_up requires a standing or sitting owner"):
        validate(
            tmp_path,
            model(
                {"kind": "fall", "placement": "hall/fall-0"},
                {"kind": "pick_up", "object": "the cup"},
            ),
            people={"emily": emily(at="floor-0")},
            floor_placements=placements(),
        )


def test_put_down_after_a_fall_in_one_response_is_refused(tmp_path):
    cup = {"cup-0": ThingInScene(kind="cup", place=None, at=None)}
    # A hand the setup fills is refused at the fall itself, which comes first.
    with pytest.raises(ValueError, match="act: fall requires empty hands"):
        validate(
            tmp_path,
            model(
                {"kind": "fall", "placement": "hall/fall-0"},
                {"kind": "put_down", "on": "the desk"},
            ),
            people={"emily": emily(at="floor-0", holding={"right": "cup-0"})},
            things=cup,
            floor_placements=placements(),
        )
    # A hand a sibling reaction may have filled leaves the hand count unknown
    # at both actions, so the lying posture is what refuses the `put_down` —
    # the half no run-time check stands behind.
    with pytest.raises(ValueError, match="r2: put_down requires a standing or sitting owner"):
        validate(
            tmp_path,
            two_reactions(
                [{"kind": "pick_up", "object": "the cup"}],
                [
                    {"kind": "fall", "placement": "hall/fall-0"},
                    {"kind": "put_down", "on": "the desk"},
                ],
            ),
            people={"emily": emily(at="floor-0")},
            things=cup,
            floor_placements=placements(),
        )


def test_move_after_a_fall_in_one_response_is_refused(tmp_path):
    # `move` stands the owner up and clears the floor placement, so it is the
    # same back door out of a fall that `leave` is refused for.
    with pytest.raises(ValueError, match="act: move requires a standing or sitting owner"):
        validate(
            tmp_path,
            model({"kind": "fall", "placement": "hall/fall-0"}, {"kind": "move", "to": "entrance"}),
            people={"emily": emily(at="floor-0")},
            floor_placements=placements(),
        )


def test_leave_after_a_fall_in_one_response_is_refused(tmp_path):
    # Standing up is `stand`'s job, and only from sitting: `leave` must not be
    # the back door out of a fall.
    with pytest.raises(ValueError, match="act: leave requires a standing or sitting owner"):
        validate(
            tmp_path,
            model({"kind": "fall", "placement": "hall/fall-0"}, {"kind": "leave"}),
            people={"emily": emily(at="floor-0")},
            floor_placements=placements(),
        )


def test_look_after_a_fall_in_one_response_is_refused(tmp_path):
    # A lying character's eyes are refused at run time the way their hands are,
    # so authoring catches it here rather than leaving `[fall, look]` as the one
    # action-after-a-fall pair that only fails in an episode.
    with pytest.raises(ValueError, match="act: look requires a standing or sitting owner"):
        validate(
            tmp_path,
            model({"kind": "fall", "placement": "hall/fall-0"}, {"kind": "look", "at": "robot"}),
            people={"emily": emily(at="floor-0")},
            floor_placements=placements(),
        )


def test_fall_after_a_pick_up_in_one_response_is_refused(tmp_path):
    # The mirror of `[fall, pick_up]`: the run time refuses a fall from a hand
    # that carries anything, so the filled hand is an authoring fact here too.
    with pytest.raises(ValueError, match="act: fall requires empty hands"):
        validate(
            tmp_path,
            model(
                {"kind": "pick_up", "object": "the cup"},
                {"kind": "fall", "placement": "hall/fall-0"},
            ),
            people={"emily": emily(at="floor-0", holding={})},
            floor_placements=placements(),
        )


def test_fall_is_refused_on_a_seated_setup(tmp_path):
    # The run time takes a fall only from a standing character, so a seated
    # owner is an authoring fact rather than an `action_failed` mid-run.
    with pytest.raises(ValueError, match="act: fall requires a standing owner"):
        validate(
            tmp_path,
            model({"kind": "fall", "placement": "hall/fall-0"}),
            people={"emily": emily(posture="sitting", at="seat-0")},
            floor_placements=placements(),
        )
    # A `stand` ahead of it in the same response makes the owner standing.
    validate(
        tmp_path,
        model({"kind": "stand"}, {"kind": "fall", "placement": "hall/fall-0"}),
        people={"emily": emily(posture="sitting", at="seat-0")},
        floor_placements=placements(),
    )


def test_a_sibling_reaction_that_stands_the_owner_lifts_the_setup_posture_seed(tmp_path):
    # `r1` before `r2` is legal at run time, so the seated setup `r2`'s fall
    # would otherwise be refused against is no longer a fact.
    validate(
        tmp_path,
        two_reactions([{"kind": "stand"}], [{"kind": "fall", "placement": "hall/fall-0"}]),
        people={"emily": emily(posture="sitting", at="seat-0")},
        floor_placements=placements(),
    )


def test_fall_with_an_unknown_placement_key_is_refused_with_a_readable_message(tmp_path):
    # `floor_placements.get` raises before `_check_fall_placement` compares any
    # field, so a typoed key fails with its own readable message rather than a
    # bare `AttributeError` from a missing lookup result.
    with pytest.raises(ValueError, match=r"unknown floor placement 'hall/fall-7'"):
        validate(
            tmp_path,
            model({"kind": "fall", "placement": "hall/fall-7"}),
            people={"emily": emily(at="floor-0")},
            floor_placements=placements(),
        )


def test_fall_keeps_the_whole_setup_check_when_nothing_moved_the_owner(tmp_path):
    # Nothing earlier in the sequence and no sibling writer: avatar, room and
    # start anchor are all still the setup's, so all three are checked.
    validate(
        tmp_path,
        model({"kind": "fall", "placement": "hall/fall-0"}),
        people={"emily": emily(at="floor-0")},
        floor_placements=placements(),
    )
    with pytest.raises(ValueError, match=r"act: fall placement .* start anchor 'floor-0'"):
        validate(
            tmp_path,
            model({"kind": "fall", "placement": "hall/fall-0"}),
            people={"emily": emily(at="floor-1")},
            floor_placements=placements(),
        )


def test_fall_after_a_move_to_another_room_is_refused(tmp_path):
    # The placement is a key measured in one room; `move to:` names the room
    # the owner ends in, so a key belonging to another one cannot fire.
    with pytest.raises(ValueError, match="act: fall placement 'hall/fall-0' is not in 'entrance'"):
        validate(
            tmp_path,
            model({"kind": "move", "to": "entrance"}, {"kind": "fall", "placement": "hall/fall-0"}),
            people={"emily": emily(at="floor-0")},
            floor_placements=placements(),
        )


def test_fall_after_a_leave_is_refused(tmp_path):
    with pytest.raises(ValueError, match="act: fall requires an owner in the house"):
        validate(
            tmp_path,
            model({"kind": "leave"}, {"kind": "fall", "placement": "hall/fall-0"}),
            people={"emily": emily(at="floor-0")},
            floor_placements=placements(),
        )


def test_fall_after_a_stand_or_a_same_room_move_keeps_only_the_room_check(tmp_path):
    # `stand` and `move to:` both leave the owner in a room authoring knows on
    # an anchor the run time picks, so the room half still decides and the
    # anchor half is dropped rather than the whole sequence refused.
    validate(
        tmp_path,
        model({"kind": "stand"}, {"kind": "fall", "placement": "hall/fall-0"}),
        people={"emily": emily(posture="sitting", at="seat-0")},
        floor_placements=placements(),
    )
    validate(
        tmp_path,
        model({"kind": "move", "to": "hall"}, {"kind": "fall", "placement": "hall/fall-0"}),
        people={"emily": emily(at="floor-1")},
        floor_placements=placements(),
    )


def test_fall_after_a_move_near_keeps_neither_room_nor_anchor(tmp_path):
    # `move near:` picks its room from whichever free anchor sights the match,
    # so authoring knows only that the owner is still in the house.
    validate(
        tmp_path,
        model({"kind": "move", "near": "the desk"}, {"kind": "fall", "placement": "hall/fall-0"}),
        people={"emily": emily(at="floor-1")},
        floor_placements=placements(),
    )


def test_a_sibling_reaction_that_moves_the_owner_lifts_the_setup_place_seed(tmp_path):
    # `r1` before `r2` is legal at run time, so the setup anchor `r2`'s fall
    # would otherwise be checked against is no longer a fact.
    validate(
        tmp_path,
        two_reactions(
            [{"kind": "move", "to": "entrance"}], [{"kind": "fall", "placement": "hall/fall-0"}]
        ),
        people={"emily": emily(at="floor-1")},
        floor_placements=placements(),
    )
