import importlib.util
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "bake_floor_placements",
    Path(__file__).resolve().parents[1] / "tools" / "bake_floor_placements.py",
)
floor_bake = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(floor_bake)
footprint_supported, triangle_hits_box = (
    floor_bake.footprint_supported,
    floor_bake.triangle_hits_box,
)


def test_floor_support_rejects_notch_and_margin():
    square = [((0, 0), (3, 0), (3, 3)), ((0, 0), (3, 3), (0, 3))]
    assert footprint_supported(square, (0.1, 0.1), (2.9, 2.9))
    assert not footprint_supported(square, (0, 0), (3, 3))
    assert not footprint_supported(square[:1], (0.1, 0.1), (2.9, 2.9))


@pytest.mark.parametrize(
    "triangle",
    [
        ((-2, 0, 0.1), (2, 0, 0.1), (0, 2, 0.1)),
        ((0, 0, 0.1), (0.1, 0, 0.1), (0, 0.1, 0.1)),
        ((0.99, -2, 0), (0.99, 2, 0), (0.99, 0, 2)),
    ],
)
def test_open_surfaces_and_contained_triangle_are_collisions(triangle):
    assert triangle_hits_box(triangle, (-1, -1, 0), (1, 1, 0.5))


def test_low_table_above_body_is_clear():
    assert not triangle_hits_box(
        ((-2, -2, 0.6), (2, -2, 0.6), (0, 2, 0.6)), (-1, -1, 0), (1, 1, 0.5)
    )


def test_actual_bvh_rejects_open_wall_and_enclosed_body():
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree

    collision = floor_bake.collision

    vertices = [
        Vector(p)
        for p in (
            (-1, -0.2, 0),
            (1, -0.2, 0),
            (1, 0.2, 0),
            (-1, 0.2, 0),
            (-1, -0.2, 0.3),
            (1, -0.2, 0.3),
            (1, 0.2, 0.3),
            (-1, 0.2, 0.3),
        )
    ]
    triangles = (
        (0, 1, 2),
        (0, 2, 3),
        (4, 6, 5),
        (4, 7, 6),
        (0, 4, 5),
        (0, 5, 1),
        (1, 5, 6),
        (1, 6, 2),
        (2, 6, 7),
        (2, 7, 3),
        (3, 7, 4),
        (3, 4, 0),
    )
    wall = [Vector(p) for p in ((0.99, -2, -1), (0.99, 2, -1), (0.99, 0, 2))]
    obstacle = (
        "wall",
        wall,
        ((0, 1, 2),),
        BVHTree.FromPolygons(wall, ((0, 1, 2),)),
        ((0.99, -2, -1), (0.99, 2, 2)),
    )
    assert collision(vertices, triangles, [obstacle]) == "wall"
    outer = [p * 10 + Vector((0, 0, -1)) for p in vertices]
    obstacle = (
        "enclosure",
        outer,
        triangles,
        BVHTree.FromPolygons(outer, triangles),
        ((-10, -2, -1), (10, 2, 2)),
    )
    assert collision(vertices, triangles, [obstacle]) == "enclosure"
    inner = [p * 0.1 + Vector((0, 0, 0.1)) for p in vertices]
    inside = (
        "embedded",
        inner,
        triangles,
        BVHTree.FromPolygons(inner, triangles),
        ((-0.1, -0.02, 0.1), (0.1, 0.02, 0.13)),
    )
    assert not BVHTree.FromPolygons(vertices, triangles).overlap(inside[3])
    assert collision(vertices, triangles, [inside]) == "embedded"


def test_duplicate_floor_triangles_cannot_fill_an_uncovered_half():
    half_square = ((0, 0), (3, 0), (3, 3))
    assert not footprint_supported([half_square, half_square], (0.01, 0.01), (2.99, 2.99))


def test_partially_overlapping_floor_triangles_leave_a_hole():
    triangles = [((0, 0), (2, 0), (0, 1)), ((0, 0), (2, 0), (2, 1))]
    assert not footprint_supported(triangles, (0.01, 0.01), (1.99, 0.99))


def test_overlapping_complete_floor_union_and_reversed_winding_are_supported():
    a = ((0, 0), (3, 0), (3, 3))
    b = ((0, 0), (0, 3), (3, 3))
    assert footprint_supported([a, a, b, b], (0.01, 0.01), (2.99, 2.99))


def test_person_head_endpoints_have_human_heights_separate_from_robot():
    anchor_head_points = floor_bake.anchor_head_points
    from ludius.house.body import ROBOT_EYE_M, SIGHT_AIM_RISE
    from ludius.house.floor_placements import person_head_endpoint
    from ludius.house.places import Anchor, Places, Room

    places = Places(
        house_key="h",
        rooms=(
            Room(
                name="room",
                floor_area_m2=4,
                anchors=(
                    Anchor(name="floor-0", kind="floor", at=(1, 2, 0.14), clear_m=1),
                    Anchor(
                        name="seat-0",
                        kind="seat",
                        at=(2, 2, 0.6),
                        clear_m=0,
                        facing=(1, 0),
                        source="chair",
                    ),
                ),
            ),
        ),
    )
    points = anchor_head_points(places)
    assert person_head_endpoint("room/floor-0") == "person:room/floor-0"
    assert points["room/floor-0"][2] == pytest.approx(0.14 + ROBOT_EYE_M)
    assert points[person_head_endpoint("room/floor-0")][2] == pytest.approx(
        0.14 + SIGHT_AIM_RISE["floor"]
    )
    assert points[person_head_endpoint("room/seat-0")][2] == pytest.approx(
        0.6 + SIGHT_AIM_RISE["seat"]
    )
    assert points[person_head_endpoint("room/floor-0")] != points["room/floor-0"]
    assert points["room/seat-0"] == points[person_head_endpoint("room/seat-0")]


@pytest.mark.parametrize(
    "arguments",
    [
        {},
        {"anchor": (0, 0, 0)},
        {"heading": (1, 0)},
        {"rig_matrix": (), "anchor": (0, 0, 0)},
        {"rig_matrix": (), "heading": (1, 0)},
        {"rig_matrix": (), "anchor": (0, 0, 0), "heading": (1, 0)},
    ],
)
def test_floor_pose_rejects_ambiguous_input_before_touching_rig(arguments):
    from ludius.simulator.render.floor_pose import apply_floor_pose

    with pytest.raises(ValueError, match="supply either"):
        apply_floor_pose(None, None, **arguments)
