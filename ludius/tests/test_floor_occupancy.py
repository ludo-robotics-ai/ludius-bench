import pytest
from floor_fixtures import placements
from reaction_fixtures import errand_world, scene_with

from ludius.house.occupancy import actor_geometry, validate_floor_occupancy, validate_robot_motion
from ludius.scene import PersonInScene


def fallen(scene):
    body = PersonInScene.model_validate(
        {
            **scene.people["emily"].model_dump(),
            "posture": "lying_on_floor",
            "floor_placement": "hall/fall-0",
            "at": "floor-0",
        }
    )
    return scene.model_copy(update={"people": {"emily": body}})


def test_whole_body_occupancy_extends_beyond_start_anchor(tmp_path):
    world = errand_world(tmp_path)
    scene = fallen(scene_with({}))
    catalog = placements()
    geometry = actor_geometry("emily", scene, world.places, catalog)
    assert geometry.key == "hall/fall-0"
    assert geometry.head == (0.6, 0.125, 0.25)
    validate_floor_occupancy(scene, world.places, catalog, world.doors)
    blocked = scene.model_copy(update={"robot": scene.robot.model_copy(update={"at": "floor-1"})})
    with pytest.raises(ValueError, match="robot"):
        validate_floor_occupancy(blocked, world.places, catalog, world.doors)


def test_motion_cannot_cross_fallen_body_even_if_destination_is_free(tmp_path):
    scene = fallen(scene_with({}))
    with pytest.raises(ValueError, match="floor"):
        validate_robot_motion(scene, (1.2, 0.125, 0), (-1, 0.125, 0), placements())
    validate_robot_motion(scene, (1.2, 1.2, 0), (-1, 1.2, 0), placements())


def test_missing_or_mismatched_placement_is_not_a_standing_fallback(tmp_path):
    world = errand_world(tmp_path)
    scene = fallen(scene_with({}))
    with pytest.raises(ValueError, match="floor"):
        actor_geometry("emily", scene, world.places, None)
    scene = scene.model_copy(
        update={"people": {"emily": scene.people["emily"].model_copy(update={"at": "floor-1"})}}
    )
    with pytest.raises(ValueError, match="anchor"):
        actor_geometry("emily", scene, world.places, placements())


def test_door_sweep_and_present_character_use_full_floor_bounds(tmp_path):
    from ludius.house.occupancy import validate_door_motion

    scene = fallen(scene_with({}))
    catalog = placements(
        door_bounds={
            "door": {
                "open": ((2, 2, 0), (3, 3, 2)),
                "closed": ((2, 2, 0), (3, 3, 2)),
                "sweep": ((0, 0, 0), (1, 1, 2)),
            }
        }
    )
    with pytest.raises(ValueError, match="sweep"):
        validate_door_motion(scene, "door", catalog)
    world = errand_world(tmp_path)
    extra = scene_with({}).people["emily"].model_copy(update={"at": "floor-1"})
    changed = scene.model_copy(update={"people": {**scene.people, "other": extra}})
    with pytest.raises(ValueError, match="other"):
        validate_floor_occupancy(changed, world.places, placements(), world.doors)
