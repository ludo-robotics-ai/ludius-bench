"""A draft room finds its floor by geometry, so a renamed room still measures."""

import bpy
import pytest

from ludius.house.bake.editor import floors

# Far from anything another test leaves in the shared scene.
X = 500.0


@pytest.fixture
def made():
    objects = []
    yield objects
    for obj in objects:
        mesh = obj.data
        bpy.data.objects.remove(obj, do_unlink=True)
        bpy.data.meshes.remove(mesh)


def _floor(made, name, x0, x1):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(
        [(X + x0, 0, 0), (X + x1, 0, 0), (X + x1, 4, 0), (X + x0, 4, 0)], [], [(0, 1, 2, 3)]
    )
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    made.append(obj)
    return obj


def _draft(*rooms):
    return {
        "floor_plan": {
            "rooms": [
                {"name": name, "bounds": [[X + x0, 0, 0], [X + x1, 4, 0]]} for name, x0, x1 in rooms
            ]
        }
    }


def test_a_renamed_room_finds_the_floor_its_bounds_span(made):
    kitchen, bedroom = _floor(made, "kitchen", 0, 4), _floor(made, "bedroom-1", 8, 12)
    found = floors(_draft(("kitchen", 0, 4), ("theo-room", 8, 12)))
    assert found == [("kitchen", kitchen), ("theo-room", bedroom)]


def test_a_room_with_no_floor_or_two_is_refused(made):
    _floor(made, "kitchen", 0, 4)
    with pytest.raises(ValueError, match="0 scene meshes"):
        floors(_draft(("theo-room", 8, 12)))
    _floor(made, "kitchen:floorboards", 0, 4)
    with pytest.raises(ValueError, match="2 scene meshes"):
        floors(_draft(("kitchen", 0, 4)))
