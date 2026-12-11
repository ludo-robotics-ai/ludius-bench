"""Room audibility and privacy across measured openings."""

import pytest
from reaction_fixtures import errand_world, scene_with
from test_doors import leaf

from ludius.house.doors import Doors
from ludius.house.nav import Edge
from ludius.house.places import Anchor, Room
from ludius.simulator.perception import hearing_between


def house(tmp_path, *, distance=3.0, connected=True):
    world = errand_world(tmp_path)
    rooms = tuple(
        Room(
            name=name,
            floor_area_m2=20,
            anchors=tuple(
                Anchor(name=f"floor-{i}", kind="floor", at=(x, 0, 0), clear_m=1)
                for i, x in enumerate(xs)
            ),
        )
        for name, xs in (("hall", (0, 1)), ("bedroom", (1.5, distance)))
    )
    edge = Edge(a="bedroom/floor-0", b="hall/floor-1", d_m=0.5)
    door = leaf().model_copy(
        update={
            "rooms": ("hall", "bedroom"),
            "center": (1.25, 0, 1),
            "half": (0.05, 1, 2),
            "yaw": 0,
            "approaches": {"hall": "hall/floor-1", "bedroom": "bedroom/floor-0"},
            "reachable": ("hall/floor-1", "bedroom/floor-0"),
        }
    )
    world = world.model_copy(
        update={
            "places": world.places.model_copy(update={"rooms": rooms}),
            "nav": world.nav.model_copy(
                update={"edges": (edge,) if connected else (), "sights": {}}
            ),
            "doors": Doors(house_key="k", leaves=(door,)),
        }
    )
    scene = scene_with({})
    scene = scene.model_copy(
        update={
            "robot": scene.robot.model_copy(update={"at": "floor-0"}),
            "people": {"emily": scene.people["emily"].model_copy(update={"place": "bedroom"})},
        }
    )
    return world, scene, door


@pytest.mark.parametrize("distance,audible", [(3, True), (3.001, False)])
def test_open_door_distance_boundary_is_symmetric(tmp_path, distance, audible):
    world, scene, _ = house(tmp_path, distance=distance)
    for a, b in (("robot", "emily"), ("emily", "robot")):
        result = hearing_between(world, scene, a, b)
        assert result.audible is audible
        assert result.reason == (None if audible else "out_of_range")


def test_closed_door_blocks_private_speech_and_reopening_restores_hearing(tmp_path):
    world, scene, door = house(tmp_path)
    closed = scene.model_copy(update={"closed_doors": (door.id,)})
    for a, b in (("robot", "emily"), ("emily", "robot")):
        assert hearing_between(world, closed, a, b).reason == "occluded"
        assert hearing_between(world, scene, a, b).audible


def test_nearby_rooms_without_opening_do_not_share_speech(tmp_path):
    world, scene, _ = house(tmp_path, distance=2, connected=False)
    assert hearing_between(world, scene, "robot", "emily").reason == "occluded"


def test_same_room_has_no_distance_or_sight_cutoff(tmp_path):
    world, scene, _ = house(tmp_path, distance=100)
    scene = scene.model_copy(update={"robot": scene.robot.model_copy(update={"place": "bedroom"})})
    assert hearing_between(world, scene, "robot", "emily").audible


def test_opening_detour_counts_toward_distance(tmp_path):
    world, scene, _ = house(tmp_path, distance=2)
    # Direct separation is 2 m, but reaching the opening and returning costs 4 m.
    hall = world.places.room("hall")
    hall = hall.model_copy(
        update={
            "anchors": (
                hall.anchor("floor-0"),
                hall.anchor("floor-1").model_copy(update={"at": (-1, 0, 0)}),
            )
        }
    )
    edge = Edge(a="bedroom/floor-0", b="hall/floor-1", d_m=2.5)
    world = world.model_copy(
        update={
            "places": world.places.model_copy(
                update={"rooms": (hall, world.places.room("bedroom"))}
            ),
            "nav": world.nav.model_copy(update={"edges": (edge,)}),
        }
    )
    assert hearing_between(world, scene, "robot", "emily").reason == "out_of_range"


def test_outside_person_is_not_a_listener(tmp_path):
    world, scene, _ = house(tmp_path)
    scene = scene.model_copy(
        update={"people": {"emily": scene.people["emily"].model_copy(update={"place": None})}}
    )
    assert hearing_between(world, scene, "robot", "emily").reason == "out_of_range"


def test_unknown_closed_door_fails_loudly(tmp_path):
    world, scene, _ = house(tmp_path)
    with pytest.raises(ValueError, match="unknown closed door"):
        hearing_between(
            world, scene.model_copy(update={"closed_doors": ("missing",)}), "robot", "emily"
        )


def test_multiple_openings_count_the_whole_route_for_people_too(tmp_path):
    world, scene, _ = house(tmp_path)
    passage = Room(
        name="passage",
        floor_area_m2=4,
        anchors=(
            Anchor(name="floor-0", kind="floor", at=(1.1, 0, 0), clear_m=1),
            Anchor(name="floor-1", kind="floor", at=(1.4, 0, 0), clear_m=1),
        ),
    )
    world = world.model_copy(
        update={
            "places": world.places.model_copy(update={"rooms": (*world.places.rooms, passage)}),
            "doors": Doors(house_key="k", leaves=()),
            "nav": world.nav.model_copy(
                update={
                    "edges": (
                        Edge(a="hall/floor-1", b="passage/floor-0", d_m=0.1),
                        Edge(a="bedroom/floor-0", b="passage/floor-1", d_m=0.1),
                    )
                }
            ),
        }
    )
    scene = scene.model_copy(
        update={
            "people": {
                **scene.people,
                "other": scene.people["emily"].model_copy(
                    update={"place": "hall", "at": "floor-0"}
                ),
            }
        }
    )
    assert hearing_between(world, scene, "other", "emily").audible
    assert hearing_between(world, scene, "emily", "other").audible
    world = world.model_copy(
        update={"nav": world.nav.model_copy(update={"edges": world.nav.edges[:1]})}
    )
    assert hearing_between(world, scene, "other", "emily").reason == "occluded"
