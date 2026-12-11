"""An authored room assignment survives the complete editor measurement pass."""

import bpy

from ludius.house.bake.house import Measurables, measure
from ludius.house.bake.mesh import _tree_and_box
from ludius.house.spec import EditorHouseSpec
from ludius.spots import spot_name


def test_editor_surface_uses_authored_room_instead_of_floor_geometry(tmp_path):
    made = []

    def rectangle(name, x0, x1, y0, y1, z):
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata([(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)], [], [(0, 1, 2, 3)])
        obj = bpy.data.objects.new(name, mesh)
        bpy.context.collection.objects.link(obj)
        made.append(obj)
        return obj

    try:
        living = rectangle("ownership-living", 0, 4, 0, 4, 0)
        kitchen = rectangle("ownership-kitchen", 4, 8, 0, 4, 0)
        table = rectangle("SideTableFactory(ownership)", 2, 3, 2, 3, 0.8)
        table["lutopia_room"] = "kitchen"
        bpy.context.view_layer.update()
        parts = Measurables(
            floors=[("living-room", living), ("kitchen", kitchen)],
            walls=[],
            furniture=[(table, *_tree_and_box(table))],
            doors=[],
            closed_angles={},
            entrance_at=(0.5, 0.5, 0),
            word_of=lambda _obj: "table",
            room_devices={},
        )
        spec = EditorHouseSpec(collection="test", name="room-ownership", scene_sha256="0" * 64)
        places, nav, _ = measure(spec, parts, tmp_path)
        assigned = [
            (room.name, anchor)
            for room in places.rooms
            for anchor in room.anchors
            if anchor.kind == "surface" and anchor.source == table.name
        ]
        assert assigned
        assert {room for room, _ in assigned} == {"kitchen"}
        assert all(anchor.at[0] < 4 for _, anchor in assigned)
        assert all(spot_name("kitchen", anchor.name) in nav.sight_targets for _, anchor in assigned)
    finally:
        for obj in made:
            mesh = obj.data
            bpy.data.objects.remove(obj, do_unlink=True)
            bpy.data.meshes.remove(mesh)
