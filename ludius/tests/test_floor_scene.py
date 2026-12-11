"""A floor pose is bound to an authored placement, never a free posture label."""

import pytest
from pydantic import TypeAdapter
from reaction_fixtures import scene_with

from ludius.episodes.model import PersonSetup
from ludius.episodes.reactions import Action
from ludius.scene import PersonInScene, Scene


def person(**updates):
    return {**scene_with({}).people["emily"].model_dump(), **updates}


def test_floor_pose_requires_one_placement_and_carries_it_to_render_identity():
    body = PersonInScene.model_validate(
        person(posture="lying_on_floor", floor_placement="hall/fall-0")
    )
    first = Scene.model_validate({**scene_with({}).model_dump(), "people": {"emily": body}})
    second = Scene.model_validate(
        {
            **first.model_dump(),
            "people": {"emily": body.model_copy(update={"floor_placement": "hall/fall-1"})},
        }
    )
    assert first.view().floor_placements == (("emily", "hall/fall-0"),)
    assert first.view().digest() != second.view().digest()


@pytest.mark.parametrize(
    "updates",
    [
        {"posture": "lying_on_floor"},
        {"floor_placement": "hall/fall-0"},
        {"posture": "lying_on_floor", "floor_placement": "elsewhere/fall-0"},
        {
            "posture": "lying_on_floor",
            "floor_placement": "hall/fall-0",
            "holding": {"right": "cup-0"},
        },
        {"posture": "lying_on_floor", "floor_placement": "hall/fall-0", "gesture": "arms_crossed"},
        {"posture": "lying_on_floor", "floor_placement": "hall/fall-0", "facing": "robot"},
        {"posture": "lying_on_floor", "floor_placement": "hall/fall-0", "lookat": "robot"},
    ],
)
def test_invalid_floor_state_is_rejected(updates):
    with pytest.raises(ValueError):
        PersonInScene.model_validate(person(**updates))


def test_setup_and_fall_action_use_same_key():
    setup = PersonSetup.model_validate(
        {
            "posture": "lying_on_floor",
            "floor_placement": "hall/fall-0",
            "place": "hall",
            "at": "floor-0",
        }
    )
    action = TypeAdapter(Action).validate_python(
        {"kind": "fall", "placement": setup.floor_placement, "id": "collapse"}
    )
    assert action.placement == "hall/fall-0"
    with pytest.raises(ValueError):
        PersonSetup.model_validate({"posture": "lying_on_floor", "place": "hall", "at": "floor-0"})
    with pytest.raises(ValueError):
        PersonSetup.model_validate({"floor_placement": "hall/fall-0"})
