"""Two-hand human occupancy is one object reserving both physical hands."""

import pytest
from pydantic import ValidationError
from test_scene import _scene

from ludius.episodes.model import ThingSetup
from ludius.scene import PersonInScene, Scene, ThingInScene
from ludius.scene.vocabulary import occupied_hands
from ludius.simulator.commands.hands import giving_hand


def test_both_is_authored_without_downgrading_to_a_single_hand():
    prop = ThingSetup(kind="box", held_by="emily", hand="both")
    assert prop.hand == "both"
    original = _scene()
    person = original.people["emily"].model_copy(update={"holding": {"both": "box-0"}})
    scene = Scene.model_validate(
        original.model_copy(
            update={
                "people": {"emily": person},
                "things": {"box-0": ThingInScene(kind="box", place=None, at=None)},
            }
        ).model_dump()
    )
    assert occupied_hands(person.holding) == {"left", "right"}
    assert giving_hand(person.holding, None, "put down", "releases") == ("both", "box-0")
    assert scene.view().held_by_people == (("emily", "both", "box-0", "box"),)


def test_both_cannot_coexist_with_a_second_held_object():
    data = _scene().people["emily"].model_dump()
    data["holding"] = {"both": "box-0", "left": "cup-0"}
    with pytest.raises(ValidationError, match="both-hand holding"):
        PersonInScene.model_validate(data)


def test_put_down_releases_both_occupied_hands(tmp_path):
    from reaction_fixtures import errand_world, scene_with

    from ludius.episodes.reactions import PutDownAction
    from ludius.simulator.character_actions import apply

    world = errand_world(tmp_path)
    before = scene_with({"cup-0": ThingInScene(kind="cup", place=None, at=None)}, {"both": "cup-0"})
    after, effect = apply(
        PutDownAction(kind="put_down", on="the desk", hand="both"), "emily", before, world
    )
    assert after.people["emily"].holding == {}
    assert after.things["cup-0"].place == "hall"
    assert effect
    Scene.model_validate(after.model_dump())
