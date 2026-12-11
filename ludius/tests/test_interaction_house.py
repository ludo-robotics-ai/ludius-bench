"""House preparation must use real boundaries and shared door bindings."""

from types import SimpleNamespace

import pytest
from test_doors import leaf

from ludius.house.bake.fixtures import _exterior_edges
from ludius.house.doors import Doors
from ludius.simulator.render.equirect import Renderer


def rectangle(x0, y0, x1, y1):
    from mathutils import Vector

    a, b, c, d = (Vector(p) for p in ((x0, y0), (x1, y0), (x1, y1), (x0, y1)))
    return [(a, b, c), (a, c, d)]


def test_subdivided_exterior_wall_can_still_fit_a_window():
    # Every raw boundary segment is shorter than the required window width.
    tris = []
    for x in range(4):
        for y in range(4):
            tris.extend(rectangle(x * 0.5, y * 0.5, (x + 1) * 0.5, (y + 1) * 0.5))
    edges = _exterior_edges({"room": tris}, "room")
    assert len(edges) == 4
    assert all(e["length_m"] == 2 for e in edges)


def test_an_internal_room_has_no_exterior_window_segment():
    floors = {
        "room": rectangle(0, 0, 2, 2),
        "left": rectangle(-2, 0, 0, 2),
        "right": rectangle(2, 0, 4, 2),
        "above": rectangle(0, 2, 2, 4),
        "below": rectangle(0, -2, 2, 0),
    }
    assert _exterior_edges(floors, "room") == []


def test_shared_door_closes_from_either_room_and_reopens(monkeypatch):
    baked = leaf()
    renderer = object.__new__(Renderer)
    renderer._doors = Doors(house_key="test", leaves=(baked,))
    door = SimpleNamespace(rotation_euler=SimpleNamespace(z=0))
    import ludius.simulator.render.equirect as rendering

    monkeypatch.setattr(
        rendering, "bpy", SimpleNamespace(data=SimpleNamespace(objects={baked.id: door}))
    )
    for room, spot in baked.approaches.items():
        target = renderer._doors.resolve(room, spot, baked.center)
        renderer._set_doors(frozenset({target.id}))
        assert door.rotation_euler.z == baked.closed_z
        renderer._set_doors(frozenset())
        assert door.rotation_euler.z == baked.open_z


def test_bake_and_fixture_audit_share_stable_floor_names():
    from ludius.house.bake.mesh import named_floor_objects

    meshes = [
        SimpleNamespace(type="MESH", name=n)
        for n in ("bedroom_2/0.floor", "kitchen_0/0.floor", "bedroom_1/0.floor")
    ]
    assert [name for name, _ in named_floor_objects(meshes)] == [
        "bedroom-1",
        "bedroom-2",
        "kitchen",
    ]
    with pytest.raises(SystemExit, match="cannot be named"):
        named_floor_objects([SimpleNamespace(type="MESH", name="unexpected.floor")])
