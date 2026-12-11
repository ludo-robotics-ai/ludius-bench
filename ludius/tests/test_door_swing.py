import json

import pytest
from test_doors import leaf
from test_doorway_people import fixture

from ludius.capabilities.build import door_swings
from ludius.house.door_swing import draft_hinges, load_door_swings, open_box, swung_spots
from ludius.house.doors import Doors
from ludius.house.nav import Edge
from ludius.scenarios.model import ScenarioFile


def test_open_leaf_turns_about_its_hinge_into_the_hinges_side():
    center, half, _ = open_box(leaf(), (0.0, 0.5))
    assert center == pytest.approx((-0.5, 0.5))
    assert half == leaf().half
    assert open_box(leaf(), (0.0, -0.5))[0] == pytest.approx((0.5, -0.5))


def test_the_hinge_end_decides_which_spots_the_leaf_stands_over(tmp_path):
    world, _ = fixture(tmp_path)
    assert swung_spots(leaf(), (0.0, 0.5), world.places) == ("hallway/floor-1",)
    assert swung_spots(leaf(), (0.0, -0.5), world.places) == ()


def draft(*doors):
    """Draft doors as (position, hinge) pairs, plus an entity that is no door."""
    return {
        "entities": [{"position": [*at, 0.0], "door_hinge_position": [*h, 0.0]} for at, h in doors]
        + [{"id": "sofa", "position": [0.0, 0.0, 0.0]}]
    }


def test_each_leaf_takes_its_own_doors_hinge_when_it_is_on_the_leafs_end():
    doors = Doors(house_key="k", leaves=(leaf(),))
    on_end = ((0.0, 0.0), (0.0, 0.5))
    assert draft_hinges(draft(on_end, ((5.0, 5.0), (5.0, 5.5))), doors) == {leaf().id: (0.0, 0.5)}
    with pytest.raises(ValueError, match="not on an end"):
        draft_hinges(draft(((0.0, 0.0), (5.0, 5.5))), doors)
    with pytest.raises(ValueError, match="not on an end"):
        draft_hinges(draft(((0.0, 0.0), (0.0, 0.1))), doors)
    with pytest.raises(ValueError, match="0 draft doors"):
        draft_hinges(draft(((5.0, 5.0), (5.0, 5.5))), doors)


def test_a_house_with_doors_needs_its_draft(tmp_path):
    world, _ = fixture(tmp_path)
    with pytest.raises(FileNotFoundError):
        load_door_swings(tmp_path, world.doors, world.places)
    assert load_door_swings(tmp_path, Doors(house_key="k", leaves=()), world.places) == {}
    (tmp_path / "draft.json").write_text(
        json.dumps(draft(((0.0, 0.0), (0.0, 0.5)), ((0.0, 3.0), (0.0, 3.5))))
    )
    assert load_door_swings(tmp_path, world.doors, world.places)[leaf().id] == ("hallway/floor-1",)


def test_open_leaf_blocks_the_spot_it_stands_over_until_shut(tmp_path):
    world, scene = fixture(tmp_path)
    world = world.model_copy(update={"door_swings": {"alternate": ("hallway/floor-4",)}})
    scene = scene.model_copy(update={"people": {}})
    swing_edge = Edge(a="hallway/floor-0", b="hallway/floor-4", d_m=2)
    assert swing_edge not in world.topology(scene).movement_edges("hallway/floor-2")
    assert "hallway/floor-4" not in world.topology(scene).free_floor()
    shut = scene.model_copy(update={"closed_doors": ("alternate",)})
    assert swing_edge in world.topology(shut).movement_edges("hallway/floor-2")


def test_the_scenario_flag_decides_whether_hinges_are_read(tmp_path):
    world, _ = fixture(tmp_path)
    assert ScenarioFile.model_fields["door_swings"].default is False
    assert door_swings(False, world, tmp_path) == {}
    with pytest.raises(FileNotFoundError):
        door_swings(True, world, tmp_path)
    (tmp_path / "draft.json").write_text(json.dumps(draft(((0.0, 0.0), (0.0, 0.5)))))
    with pytest.raises(ValueError, match="alternate: 0 draft doors"):
        door_swings(True, world, tmp_path)
