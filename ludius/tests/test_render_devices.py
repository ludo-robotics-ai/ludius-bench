"""Drawing a room's state: variants held to the catalogue, spills and the vacuum.

Every blend here is authored in the test, the way `test_render_things` authors
its own — the test owns both ends of the seam.
"""

from __future__ import annotations

from pathlib import Path

import bpy
import pytest
from mathutils import Vector
from PIL import Image

from ludius.house.devices import Devices, RoomDevices
from ludius.house.places import Anchor, Places, Room
from ludius.simulator.render import RenderError
from ludius.simulator.render.devices import (
    SPILL_LIFT_M,
    RoomAssets,
    bind_variants,
    frame_for,
    select_variants,
    tune_in,
)


def _fresh() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def _tagged(name: str, binding: str, kind: str, state: str):
    obj = bpy.data.objects.new(name, bpy.data.meshes.new(name))
    obj["lutopia_visual_id"] = binding
    obj["lutopia_visual_kind"] = kind
    obj["lutopia_visual_state"] = state
    bpy.context.scene.collection.objects.link(obj)
    return obj


def _house():
    _fresh()
    variants = {
        ("hall-window", "curtain", "open"): _tagged("hw-open", "hall-window", "curtain", "open"),
        ("hall-window", "curtain", "closed"): _tagged(
            "hw-closed", "hall-window", "curtain", "closed"
        ),
        ("hall-tv", "television", "off"): _tagged("tv-off", "hall-tv", "television", "off"),
        ("hall-tv", "television", "on"): _tagged("tv-on", "hall-tv", "television", "on"),
    }
    devices = Devices(
        house_key="k",
        rooms={
            "hall": RoomDevices(curtains=("hall-window",), television=("hall-tv",)),
            "den": RoomDevices(),
        },
    )
    return variants, devices


def test_the_variant_the_room_state_names_is_the_one_drawn() -> None:
    variants, devices = _house()
    bound = bind_variants(devices)
    assert set(bound) == {"hall-window", "hall-tv"}
    select_variants(bound, {"hall": ("closed", "on")})
    assert variants[("hall-window", "curtain", "closed")].hide_render is False
    assert variants[("hall-window", "curtain", "open")].hide_render is True
    assert variants[("hall-tv", "television", "on")].hide_render is False
    assert variants[("hall-tv", "television", "off")].hide_render is True
    # A room the view carries no state for is drawn as a house is baked.
    select_variants(bound, {})
    assert variants[("hall-window", "curtain", "open")].hide_render is False
    assert variants[("hall-tv", "television", "off")].hide_render is False


def test_a_binding_the_catalogue_names_must_be_complete_in_the_blend() -> None:
    variants, devices = _house()
    bpy.data.objects.remove(variants[("hall-window", "curtain", "closed")])
    with pytest.raises(RenderError, match=r"hall-window.*closed"):
        bind_variants(devices)


def test_a_binding_the_catalogue_lacks_is_a_crash_both_ways() -> None:
    _variants, devices = _house()
    _tagged("stray", "den-window", "curtain", "open")
    with pytest.raises(RenderError, match="den-window"):
        bind_variants(devices)
    _house()
    with pytest.raises(RenderError, match="hall-tv"):
        bind_variants(
            Devices(house_key="k", rooms={"hall": RoomDevices(curtains=("hall-window",))})
        )


def test_a_view_that_denies_a_device_the_catalogue_binds_is_a_crash() -> None:
    _variants, devices = _house()
    bound = bind_variants(devices)
    with pytest.raises(RenderError, match="hall has no curtains"):
        select_variants(bound, {"hall": (None, "off")})


def _room_assets(tmp_path):
    """The two published meshes, authored small: a `spill` with two liquid
    materials and a `vacuum`, and one television still."""
    (tmp_path / "room" / "tv").mkdir(parents=True)
    Image.new("RGB", (16, 9), (0, 0, 0)).save(tmp_path / "room" / "tv" / "frame-0.png")
    _fresh()
    spill = bpy.data.objects.new("spill", bpy.data.meshes.new("spill"))
    for liquid in ("coffee", "milk"):
        spill.data.materials.append(bpy.data.materials.new(f"spill-{liquid}"))
    bpy.context.scene.collection.objects.link(spill)
    bpy.ops.wm.save_as_mainfile(filepath=str(tmp_path / "room" / "spill.blend"))
    _fresh()
    vacuum = bpy.data.objects.new("vacuum", bpy.data.meshes.new("vacuum"))
    bpy.context.scene.collection.objects.link(vacuum)
    bpy.ops.wm.save_as_mainfile(filepath=str(tmp_path / "room" / "vacuum.blend"))
    _fresh()
    return tmp_path


PLACES = Places(
    house_key="k",
    rooms=(
        Room(
            name="hall",
            floor_area_m2=9.0,
            anchors=(
                Anchor(name="floor-0", kind="floor", at=(0.0, 0.0, 0.1), clear_m=0.9),
                Anchor(name="floor-1", kind="floor", at=(1.0, 0.0, 0.1), clear_m=0.8),
                Anchor(
                    name="surface-0", kind="surface", at=(2.0, 0.0, 0.8), clear_m=0.2, source="desk"
                ),
            ),
        ),
    ),
)


def test_spills_and_the_vacuum_stand_where_the_view_puts_them(tmp_path) -> None:
    assets = RoomAssets(_room_assets(tmp_path))
    drawn = assets.stage(
        PLACES, {"hall": (("coffee", "floor-0"), ("milk", "floor-1"))}, ("hall", "floor-1")
    )
    assert drawn == 2
    coffee, milk = bpy.data.objects["spill-hall/floor-0"], bpy.data.objects["spill-hall/floor-1"]
    assert coffee.data.materials[0].name == "spill-coffee"
    assert milk.data.materials[0].name == "spill-milk"
    assert coffee.matrix_world.translation == Vector((0.0, 0.0, 0.1 + SPILL_LIFT_M))
    assert not coffee.hide_render and not milk.hide_render
    vacuum = bpy.data.objects["vacuum"]
    assert vacuum.matrix_world.translation == Vector((1.0, 0.0, 0.1))
    assert not vacuum.hide_render
    # The next view: one spill gone, the machine docked. Nothing is deleted,
    # the mesh is hidden — and the same spot keeps the same object.
    assert assets.stage(PLACES, {"hall": (("coffee", "floor-0"),)}, None) == 1
    assert milk.hide_render and not coffee.hide_render and vacuum.hide_render
    assert bpy.data.objects["spill-hall/floor-0"] is coffee


def test_a_spill_off_the_floor_and_an_unknown_liquid_are_crashes(tmp_path) -> None:
    assets = RoomAssets(_room_assets(tmp_path))
    with pytest.raises(RenderError, match="surface"):
        assets.stage(PLACES, {"hall": (("coffee", "surface-0"),)}, None)
    with pytest.raises(RenderError, match="cola"):
        assets.stage(PLACES, {"hall": (("cola", "floor-0"),)}, None)


def _screen_house(tmp_path):
    """A television whose `on` variant is one quad facing +x, painted with the
    editor's bare screen material, and two stills to choose from."""
    _fresh()
    mesh = bpy.data.meshes.new("tv-on")
    mesh.from_pydata(
        [(0.0, -0.5, 0.5), (0.0, 0.5, 0.5), (0.0, 0.5, 1.0), (0.0, -0.5, 1.0)], [], [(0, 1, 2, 3)]
    )
    screen = bpy.data.materials.new("hall-tv:screen:on")
    screen.use_nodes = True
    mesh.materials.append(screen)
    on = bpy.data.objects.new("tv-on", mesh)
    on["lutopia_visual_id"], on["lutopia_visual_kind"], on["lutopia_visual_state"] = (
        "hall-tv",
        "television",
        "on",
    )
    bpy.context.scene.collection.objects.link(on)
    _tagged("tv-off", "hall-tv", "television", "off")
    (tmp_path / "tv").mkdir()
    for i in range(2):
        Image.new("RGB", (16, 9), (10 * i, 0, 0)).save(tmp_path / "tv" / f"frame-{i}.png")
    frames = sorted((tmp_path / "tv").glob("frame-*.png"))
    bound = bind_variants(
        Devices(house_key="k", rooms={"hall": RoomDevices(television=("hall-tv",))})
    )
    return bound, frames, on, screen


def test_a_switched_on_television_shows_a_still_over_its_whole_screen(tmp_path) -> None:
    bound, frames, on, screen = _screen_house(tmp_path)
    tune_in(bound, frames)
    texture = [n for n in screen.node_tree.nodes if n.type == "TEX_IMAGE"]
    assert len(texture) == 1
    assert Path(texture[0].image.filepath).name == frame_for("hall-tv", frames).name
    principled = next(n for n in screen.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    assert principled.inputs["Base Color"].is_linked
    assert principled.inputs["Emission Color"].is_linked
    # Facing +x, a viewer in front looks along -x and their right is +y:
    # the corner at y=-0.5 is u=0, the bottom is v=0.
    uv = on.data.uv_layers.active.data
    assert [tuple(round(c, 3) for c in uv[i].uv) for i in range(4)] == [
        (0.0, 0.0),
        (1.0, 0.0),
        (1.0, 1.0),
        (0.0, 1.0),
    ]
    # The same set keeps its channel: the choice is the binding's, not the run's.
    assert frame_for("hall-tv", frames) == frame_for("hall-tv", frames)


def test_a_scaled_television_still_faces_the_viewer(tmp_path) -> None:
    bound, frames, on, _screen = _screen_house(tmp_path)
    on.scale = (1.0, 3.0, 0.5)
    bpy.context.view_layer.update()
    tune_in(bound, frames)
    uv = on.data.uv_layers.active.data
    assert [tuple(round(c, 3) for c in uv[i].uv) for i in range(4)] == [
        (0.0, 0.0),
        (1.0, 0.0),
        (1.0, 1.0),
        (0.0, 1.0),
    ]


def test_a_television_without_a_screen_material_is_named(tmp_path) -> None:
    bound, frames, _on, screen = _screen_house(tmp_path)
    bpy.data.materials.remove(screen)
    with pytest.raises(RenderError, match=r"hall-tv.*wears no ':screen:on' material"):
        tune_in(bound, frames)


def test_a_television_with_two_screen_materials_is_named(tmp_path) -> None:
    bound, frames, on, _screen = _screen_house(tmp_path)
    on.data.materials.append(bpy.data.materials.new("second:screen:on"))
    with pytest.raises(
        RenderError, match=r"hall-tv.*wears \['hall-tv:screen:on', 'second:screen:on'\]"
    ):
        tune_in(bound, frames)


def test_missing_room_assets_name_the_fetch(tmp_path) -> None:
    with pytest.raises(RenderError, match=r"fetch\.py week"):
        RoomAssets(tmp_path)
