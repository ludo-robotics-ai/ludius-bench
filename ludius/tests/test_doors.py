"""Physical door identity, reach, and obstruction independent of Blender."""

import pytest

from ludius.house import doors
from ludius.house.store import load_versioned


def leaf(**changes):
    return doors.Door.model_validate(
        dict(
            id="PanelDoorFactory.leaf",
            rooms=("hallway", "bedroom"),
            approaches={"hallway": "hallway/floor-0", "bedroom": "bedroom/floor-0"},
            reachable=("hallway/floor-0", "bedroom/floor-0"),
            center=(0.0, 0.0, 1.0),
            half=(0.05, 0.5, 1.0),
            yaw=0.0,
            open_z=0.0,
            closed_z=1.57079632679,
            **changes,
        )
    )


def test_closed_leaf_blocks_crossing_even_when_endpoints_are_clear():
    d = leaf()
    assert d.blocks((-1.0, 0.0, 1.0), (1.0, 0.0, 1.0))
    assert not d.blocks((-1.0, 0.8, 1.0), (1.0, 0.8, 1.0))
    assert d.blocks((-1.0, 0.6, 1.0), (1.0, 0.6, 1.0), margin=0.2)


def test_lookup_uses_surface_range_and_either_bordering_side():
    ds = doors.Doors(house_key="test", leaves=(leaf(),))
    for spot, at in [("hallway/floor-0", (-1.05, 0.0, 0.0)), ("bedroom/floor-0", (1.05, 0.0, 0.0))]:
        assert ds.resolve("bedroom", spot, at).id == leaf().id
    with pytest.raises(KeyError, match="reach"):
        ds.resolve("bedroom", "hallway/floor-0", (-1.051, 0.0, 0.0))
    with pytest.raises(KeyError):
        ds.resolve("unknown", "hallway/floor-0", (0.0, 0.0, 0.0))
    with pytest.raises(KeyError):
        ds.resolve("bedroom", "hallway/floor-9", (0.0, 0.0, 0.0))


def test_ambiguity_is_nearby_not_global():
    other = leaf().model_copy(update={"id": "second", "center": (10.0, 0.0, 1.0)})
    ds = doors.Doors(house_key="test", leaves=(leaf(), other))
    assert ds.resolve("bedroom", "hallway/floor-0", (-0.5, 0.0, 0.0)).id == leaf().id
    ds = ds.model_copy(
        update={"leaves": (leaf(), other.model_copy(update={"center": (0.0, 0.0, 1.0)}))}
    )
    with pytest.raises(KeyError, match="ambiguous"):
        ds.resolve("bedroom", "hallway/floor-0", (-0.5, 0.0, 0.0))


def test_open_swing_is_a_quarter_turn_from_closed():
    assert doors.door_open_swing(-1.477) == 0.0
    assert doors.door_open_swing(1.2) == 0.0


def test_missing_and_stale_metadata_require_an_explicit_bake(tmp_path):
    from ludius.house.spec import HouseSpec

    spec = HouseSpec(seed=0, variant="fullhouse", version="1.19.0")
    path = tmp_path / "doors.json"
    with pytest.raises(ValueError, match="Bake it again") as error:
        load_versioned(path, doors.DOORS_SCHEMA, doors.Doors, spec)
    assert spec.cli_flags in str(error.value)
    path.write_text('{"schema_version": 0}')
    with pytest.raises(ValueError, match="schema 0"):
        load_versioned(path, doors.DOORS_SCHEMA, doors.Doors, spec)


def test_exterior_leaf_has_only_an_interior_approach():
    data = leaf().model_dump()
    data.update(
        rooms=("hallway", None),
        approaches={"hallway": "hallway/floor-0"},
        reachable=("hallway/floor-0",),
    )
    outside = doors.Door.model_validate(data)
    assert outside.rooms == ("hallway", None)


def test_unknown_closure_and_duplicate_identity_fail():
    ds = doors.Doors(house_key="test", leaves=(leaf(),))
    with pytest.raises(ValueError, match="unknown closed door"):
        ds.closed(("bedroom",))
    with pytest.raises(ValueError, match="duplicate"):
        doors.Doors(house_key="test", leaves=(leaf(), leaf()))


def test_bake_ignores_unused_vertices_in_leaf_geometry():
    import bpy

    from ludius.house.bake.doors import closed_box

    mesh = bpy.data.meshes.new("door-test")
    mesh.from_pydata(
        [(0.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.1, 1.0, 2.0), (0.1, 0.0, 2.0), (99.0, 99.0, 99.0)],
        [],
        [(0, 1, 2, 3)],
    )
    obj = bpy.data.objects.new("door-test", mesh)
    bpy.context.collection.objects.link(obj)
    try:
        center, half, _yaw = closed_box(obj, 0.0)
        assert center == pytest.approx((0.05, 0.5, 1.0))
        assert half == pytest.approx((0.05, 0.5, 1.0))
    finally:
        bpy.data.objects.remove(obj, do_unlink=True)
        bpy.data.meshes.remove(mesh)


def test_knock_selects_only_front_door_within_reach():
    front = leaf().model_copy(update={"id": "front", "center": (0.8, 0.0, 1.0)})
    behind = leaf().model_copy(update={"id": "behind", "center": (-0.2, 0.0, 1.0)})
    ds = doors.Doors(house_key="test", leaves=(behind, front))
    at, toward = (0.0, 0.0, 0.0), (1.0, 0.0, 0.0)
    assert ds.resolve_knock("hallway/floor-0", at, toward).id == "front"
    assert ds.resolve_knock("hallway/floor-0", at, (0.0, 1.0, 0.0)) is None
    assert ds.resolve_knock("bedroom/floor-0", at, toward).id == "front"
    assert ds.resolve_knock("hallway/floor-0", (10.0, 0.0, 0.0), toward) is None
    assert ds.resolve_knock("hallway/floor-9", at, toward) is None


def test_knock_front_cone_boundary_and_deterministic_distance_tie():
    diagonal = leaf().model_copy(update={"id": "diagonal", "center": (0.8, 0.8, 1.0)})
    behind = leaf().model_copy(update={"id": "behind", "center": (-0.2, 0.0, 1.0)})
    ds = doors.Doors(house_key="test", leaves=(behind, diagonal))
    at = (0.0, 0.0, 0.0)
    assert ds.resolve_knock("hallway/floor-0", at, (1.0, 0.0, 0.0)).id == "diagonal"
    assert ds.resolve_knock("hallway/floor-0", at, (1.0, -0.001, 0.0)) is None
    duplicate = behind.model_copy(update={"id": "another"})
    for leaves in [(behind, duplicate), (duplicate, behind)]:
        ds = ds.model_copy(update={"leaves": leaves})
        assert ds.resolve_knock("hallway/floor-0", at, (-1.0, 0.0, 0.0)).id == "another"
    assert ds.resolve_knock("hallway/floor-0", at, at) is None


def test_knock_reach_includes_surface_boundary():
    ds = doors.Doors(house_key="test", leaves=(leaf(),))
    assert ds.resolve_knock("hallway/floor-0", (-1.05, 0.0, 0.0), (0.0, 0.0, 0.0)).id == leaf().id
    assert ds.resolve_knock("hallway/floor-0", (-1.051, 0.0, 0.0), (0.0, 0.0, 0.0)) is None


def test_bake_measures_obstacles_in_the_rendered_open_pose(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import bpy

    from ludius.house.bake import house as bake
    from ludius.house.spec import HouseSpec

    mesh = bpy.data.meshes.new("canonical-door-test")
    mesh.from_pydata(
        [(0.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.1, 1.0, 2.0), (0.1, 0.0, 2.0)],
        [],
        [(0, 1, 2, 3)],
    )
    obj = bpy.data.objects.new("PanelDoorFactory(0).spawn_asset(0)", mesh)
    bpy.context.collection.objects.link(obj)
    obj.rotation_euler.z = -1.2
    bpy.context.view_layer.update()
    original_obstacles = bake.obstacles

    class Measured(Exception):
        pass

    def inspect_first_geometry():
        item = next(row for row in original_obstacles() if row[0] == obj)
        assert tuple(item[2][0]) == pytest.approx((0.0, 0.0, 0.0))
        assert tuple(item[2][1]) == pytest.approx((0.1, 1.0, 2.0))
        raise Measured

    monkeypatch.setattr(bake, "obstacles", inspect_first_geometry)
    monkeypatch.setattr(
        bake,
        "bpy",
        SimpleNamespace(
            ops=SimpleNamespace(wm=SimpleNamespace(open_mainfile=lambda **_: None)),
            data=bpy.data,
            context=bpy.context,
        ),
    )
    try:
        with pytest.raises(Measured):
            bake.read_places(HouseSpec(seed=0, variant="singleroom", version="1.19.0"), tmp_path)
    finally:
        bpy.data.objects.remove(obj, do_unlink=True)
        bpy.data.meshes.remove(mesh)


@pytest.mark.parametrize("angle", [-1.2, 1.2])
def test_preparing_open_pose_preserves_original_closed_side(angle):
    import bpy

    from ludius.house.bake.doors import prepare_doors

    mesh = bpy.data.meshes.new("door-angle-test")
    obj = bpy.data.objects.new("PanelDoorFactory(9).spawn_asset(9)", mesh)
    bpy.context.collection.objects.link(obj)
    obj.rotation_euler.z = angle
    try:
        closed_angles = prepare_doors(authored_angles=False)
        assert obj.rotation_euler.z == pytest.approx(0.0)
        assert closed_angles[obj.name] == pytest.approx(doors.door_shut_swing(angle))
    finally:
        bpy.data.objects.remove(obj, do_unlink=True)
        bpy.data.meshes.remove(mesh)


def test_door_bindings_follow_entrance_spot_partition():
    original = doors.Doors(house_key="test", leaves=(leaf(),))
    renamed = original.rename_spots({"hallway/floor-0": "entrance/floor-2"})
    door = renamed.leaves[0]
    assert door.rooms == ("entrance", "bedroom")
    assert door.approaches == {"entrance": "entrance/floor-2", "bedroom": "bedroom/floor-0"}
    assert door.reachable == ("entrance/floor-2", "bedroom/floor-0")
    assert door.id == original.leaves[0].id


def test_prepared_house_requires_and_preserves_authored_closed_angle():
    import math

    import bpy

    from ludius.house.bake.doors import prepare_doors

    mesh = bpy.data.meshes.new("authored-door-test")
    obj = bpy.data.objects.new("PanelDoorFactory(8).spawn_asset(8)", mesh)
    bpy.context.collection.objects.link(obj)
    obj.rotation_euler.z = 0.0
    try:
        with pytest.raises(KeyError):
            prepare_doors(authored_angles=True)
        obj["lutopia_closed_angle"] = -math.pi / 2
        assert prepare_doors(authored_angles=True)[obj.name] == pytest.approx(-math.pi / 2)
        assert obj.rotation_euler.z == pytest.approx(0.0)
    finally:
        bpy.data.objects.remove(obj, do_unlink=True)
        bpy.data.meshes.remove(mesh)


def test_adjacent_room_does_not_turn_an_ambiguous_side_into_exterior():
    from ludius.house.bake import doors as bake_doors

    floors = {"one": "one", "two": "two"}

    def on_floor(room, x, _y):
        return x < 1.0 and room in floors

    with pytest.raises(ValueError, match="ambiguous"):
        bake_doors.adjacent_room("door", (0.0, 0.0, 1.0), (1.0, 0.0), 1, floors, on_floor)


def test_closed_door_target_tracks_leaf_instead_of_baked_open_card(tmp_path):
    from test_walk import sim, world

    from ludius.house.objects import FurnitureCard, Objects

    w = world(tmp_path, [])
    d = leaf()
    card = FurnitureCard(
        id=d.id,
        kind="door",
        room="hall",
        box_lo=(0, 1, 0),
        box_hi=(1, 1.1, 2),
        against_wall=True,
        looks="A wooden door.",
    )
    w = w.model_copy(
        update={
            "doors": doors.Doors(house_key="k", leaves=(d,)),
            "objects": Objects(house_key="k", cards=(card,), looks_model="test", looks_prompt=1),
        }
    )
    s = sim(tmp_path, w).scene
    assert w.whereabouts(d.id, s).at == card.at
    closed = s.model_copy(update={"closed_doors": (d.id,)})
    assert w.whereabouts(d.id, closed).at == d.center


def test_unknown_closed_door_names_the_missing_leaf(tmp_path):
    from test_walk import sim, world

    w = world(tmp_path, [])
    scene = sim(tmp_path, w).scene.model_copy(update={"closed_doors": ("stale-door",)})
    with pytest.raises(KeyError, match="stale-door: closed door has no matching leaf"):
        w.whereabouts("stale-door", scene)
