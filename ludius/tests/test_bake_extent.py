"""A piece's measured box is its faces' extent, not its loose vertices'."""

import bpy
import pytest

from ludius.house.bake.mesh import _tree_and_box


def test_loose_vertices_do_not_stretch_the_box():
    # A 6 cm square plate plus the stray points Infinigen's spawned assets
    # carry a unit out along their axes, joined to no face.
    mesh = bpy.data.meshes.new("grinder")
    mesh.from_pydata(
        [(0, 0, 0), (0.06, 0, 0), (0.06, 0.06, 0), (0, 0.06, 0), (1, 0, 0.2), (0, 0, 1.2)],
        [],
        [(0, 1, 2, 3)],
    )
    obj = bpy.data.objects.new("PepperGrinderFactory(1).spawn_asset(0)", mesh)
    bpy.context.collection.objects.link(obj)
    try:
        bpy.context.view_layer.update()
        _tree, (lo, hi) = _tree_and_box(obj)
        assert tuple(lo) == pytest.approx((0, 0, 0))
        assert tuple(hi) == pytest.approx((0.06, 0.06, 0))
    finally:
        bpy.data.objects.remove(obj, do_unlink=True)
        bpy.data.meshes.remove(mesh)
