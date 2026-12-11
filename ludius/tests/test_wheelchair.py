"""A wheelchair user: seated on a floor spot, and still seated wherever they go."""

from __future__ import annotations

import pytest
from character_fixtures import emily, model, scene_with, two_room_world, validate

from ludius.episodes.reactions import (
    ArriveAction,
    GestureAction,
    LeaveAction,
    MoveAction,
    StandAction,
)
from ludius.simulator.character_actions import apply


def _rolled(**over):
    return {"emily": emily(posture="wheelchair", **over)}


def test_moving_keeps_the_chair(tmp_path):
    world = two_room_world(tmp_path)
    changed, _ = apply(
        MoveAction(kind="move", to="entrance"), "emily", scene_with(people=_rolled()), world
    )
    person = changed.people["emily"]
    assert (person.place, person.posture) == ("entrance", "wheelchair")


def test_leaving_and_arriving_keep_the_chair(tmp_path):
    world = two_room_world(tmp_path)
    out, _ = apply(LeaveAction(kind="leave"), "emily", scene_with(people=_rolled()), world)
    assert out.people["emily"].posture == "wheelchair"
    back, _ = apply(ArriveAction(kind="arrive"), "emily", out, world)
    assert (back.people["emily"].place, back.people["emily"].posture) == (
        "entrance",
        "wheelchair",
    )


def test_standing_up_out_of_the_chair_is_refused(tmp_path):
    world = two_room_world(tmp_path)
    with pytest.raises(ValueError, match="stand requires a sitting character"):
        apply(StandAction(kind="stand"), "emily", scene_with(people=_rolled()), world)


def test_a_gesture_from_the_chair_is_refused(tmp_path):
    world = two_room_world(tmp_path)
    with pytest.raises(ValueError, match="gesture requires a standing character"):
        apply(
            GestureAction(kind="gesture", gesture="arms_crossed"),
            "emily",
            scene_with(people=_rolled()),
            world,
        )


def test_authoring_keeps_the_chair_across_a_move(tmp_path):
    # Were a move to stand the owner up, the gesture after it would pass here and
    # fail in the engine.
    with pytest.raises(ValueError, match="gesture requires a standing owner"):
        validate(
            tmp_path,
            model(
                {"kind": "move", "to": "entrance"}, {"kind": "gesture", "gesture": "arms_crossed"}
            ),
            people=_rolled(),
        )
