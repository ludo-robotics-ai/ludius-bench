"""Doorway blockade uses measured geometry, independently of sight and occupancy."""

import math

import pytest
from reaction_fixtures import errand_world, scene_with
from test_doors import leaf

from ludius.house.doors import Doors
from ludius.house.nav import Edge
from ludius.house.places import Anchor, Places, Room


@pytest.mark.parametrize("yaw", [0.0, math.pi / 2, 0.7])
def test_region_is_inclusive_oriented_xy_surface_distance(yaw):
    door = leaf().model_copy(update={"yaw": yaw})

    def point(x, y):
        return (math.cos(yaw) * x - math.sin(yaw) * y, math.sin(yaw) * x + math.cos(yaw) * y, 4.0)

    assert door.person_blocks("hallway", point(0.8, 0))
    assert not door.person_blocks("hallway", point(0.80001, 0))
    assert door.person_blocks("bedroom", point(0, 1.25))
    assert not door.person_blocks("bedroom", point(0.8, 1.25))
    assert not door.person_blocks("other", point(0, 0))
    assert not door.person_blocks(None, point(0, 0))


def fixture(tmp_path):
    anchors = {
        "hallway": [(-1, 0, 0), (-1, 0.5, 0), (-1, 3, 0), (0, 0, 0), (-2, 0, 0)],
        "bedroom": [(1, 0, 0), (1, 0.5, 0), (1, 3, 0)],
    }
    places = Places(
        house_key="k",
        rooms=tuple(
            Room(
                name=r,
                floor_area_m2=10,
                anchors=tuple(
                    Anchor(name=f"floor-{i}", kind="floor", at=at, clear_m=1)
                    for i, at in enumerate(points)
                ),
            )
            for r, points in anchors.items()
        ),
    )
    pairs = [
        ("hallway/floor-0", "bedroom/floor-0"),
        ("hallway/floor-1", "bedroom/floor-1"),
        ("hallway/floor-0", "bedroom/floor-1"),
        ("hallway/floor-2", "bedroom/floor-2"),
        ("hallway/floor-4", "hallway/floor-0"),
    ]
    world = errand_world(tmp_path)
    nav = world.nav.model_copy(
        update={
            "edges": tuple(Edge(a=min(a, b), b=max(a, b), d_m=2) for a, b in pairs),
            "sight_targets": ("bedroom/floor-0",),
            "sights": {s: "1" for s in [a for a, b in pairs]},
            "card_sight_targets": (),
            "card_sight_samples": {},
        }
    )
    doors = Doors(
        house_key="k",
        leaves=(leaf(), leaf().model_copy(update={"id": "alternate", "center": (0, 3, 1)})),
    )
    world = world.model_copy(update={"places": places, "nav": nav, "doors": doors})
    scene = scene_with({})
    person = scene.people["emily"].model_copy(update={"place": "hallway", "at": "floor-3"})
    scene = scene.model_copy(update={"people": {"emily": person}})
    return world, scene


def test_all_crossing_edges_removed_alternate_and_sight_retained(tmp_path):
    world, scene = fixture(tmp_path)
    projected = world.navigation(scene)
    assert projected.edges == world.nav.edges[3:]
    assert projected.sights == world.nav.sights
    assert len(world.nav.edges) == 5


def test_cache_tracks_movement_presence_and_door_opening(tmp_path):
    world, scene = fixture(tmp_path)
    blocked = world.navigation(scene)
    person = scene.people["emily"]
    for changes in [{"at": "floor-4"}, {"place": None, "at": None}]:
        clear = scene.model_copy(update={"people": {"emily": person.model_copy(update=changes)}})
        assert world.navigation(clear) is world.nav
    assert world.navigation(scene) is blocked
    closed = scene.model_copy(update={"closed_doors": ("alternate",)})
    assert world.navigation(closed).edges == world.nav.edges[4:]
    assert world.navigation(scene).edges == world.nav.edges[3:]
    assert world.navigation(scene.model_copy(update={"people": {}})) is world.nav


def test_seated_anchor_uses_actual_position_and_exterior_door_is_local(tmp_path):
    world, scene = fixture(tmp_path)
    room = world.places.room("hallway")
    seat = Anchor(
        name="seat-0", kind="seat", at=(0, 0, 0.45), clear_m=1, facing=(1, 0), source="sofa"
    )
    room = room.model_copy(update={"anchors": (*room.anchors, seat)})
    world = world.model_copy(
        update={
            "places": world.places.model_copy(
                update={"rooms": (room, world.places.room("bedroom"))}
            )
        }
    )
    person = scene.people["emily"].model_copy(update={"at": "seat-0", "posture": "sitting"})
    seated = scene.model_copy(update={"people": {"emily": person}})
    assert world.navigation(seated).edges == world.nav.edges[3:]
    exterior = leaf().model_copy(
        update={
            "id": "outside",
            "rooms": ("hallway", None),
            "approaches": {"hallway": "hallway/floor-0"},
            "reachable": ("hallway/floor-0",),
            "center": (-10, 0, 1),
        }
    )
    world = world.model_copy(update={"doors": Doors(house_key="k", leaves=(exterior,))})
    assert world.navigation(seated) is world.nav


def test_fallen_body_uses_measured_volume_not_the_previous_standing_anchor(tmp_path):
    from floor_fixtures import placements

    world, scene = fixture(tmp_path)
    catalog = placements()
    pose = catalog.placements[0].model_copy(
        update={
            "key": "hallway/fall-0",
            "room": "hallway",
            "start_anchor": "floor-3",
            "bounds_min": (4, 0, 0),
            "bounds_max": (6, 0.5, 0.4),
            "head": (5.8, 0.25, 0.3),
        }
    )
    catalog = catalog.model_copy(
        update={
            "placements": (pose,),
            "points": {pose.key: pose.head},
            "body_samples": {source + "|" + pose.key: 0 for source in world.nav.sights},
        }
    )
    person = scene.people["emily"].model_copy(
        update={"posture": "lying_on_floor", "floor_placement": pose.key}
    )
    scene = scene.model_copy(update={"people": {"emily": person}})
    world = world.model_copy(update={"floor_placements": catalog})
    assert world.navigation(scene).edges == world.nav.edges

    pose = pose.model_copy(update={"bounds_min": (-0.5, -0.2, 0), "bounds_max": (0.5, 0.2, 0.4)})
    world = world.model_copy(
        update={"floor_placements": catalog.model_copy(update={"placements": (pose,)})}
    )
    assert world.nav.edges[0] not in world.navigation(scene).edges
