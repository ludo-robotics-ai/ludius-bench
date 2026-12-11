"""Relighting twice must leave the sun where relighting once did.

This exists because it did not. `relight` took its base from the live sun
rotation, so every call added the hour's azimuth offset again and the sun walked
round the sky one render at a time. Nothing looked broken — each frame on its
own was a plausible room — and it surfaced only as an impossible noise floor in
a measurement. A drift that reads as noise is the kind a test has to catch.

The rest is the arc: the sun crosses the sky once a day, in the one direction,
and the lamps come on for the hours nobody is asleep for.
"""

from __future__ import annotations

import math

import bpy
import pytest

from ludius.simulator.render import RenderError
from ludius.simulator.render.lighting import (
    LIGHTS_OFF_DIM,
    base_sun_rotation,
    relight,
    sun_for_hour,
)


def lit(scene, hour, base, lights=None, lamps=None):
    return relight(scene, hour, base, lights or {}, lamps or {})


@pytest.fixture
def world():
    """A bare world with the one Sky Texture and Background relight needs."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.world = bpy.data.worlds.new("w")
    scene.world.use_nodes = True
    tree = scene.world.node_tree
    tree.nodes.clear()
    sky = tree.nodes.new("ShaderNodeTexSky")
    sky.sun_rotation = math.radians(33.0)
    background = tree.nodes.new("ShaderNodeBackground")
    output = tree.nodes.new("ShaderNodeOutputWorld")
    tree.links.new(sky.outputs[0], background.inputs["Color"])
    tree.links.new(background.outputs[0], output.inputs["Surface"])
    return scene, sky


def test_relighting_is_idempotent(world) -> None:
    scene, sky = world
    base = base_sun_rotation(scene)
    lit(scene, 8, base)
    once = (sky.sun_elevation, sky.sun_rotation)
    for _ in range(5):
        lit(scene, 8, base)
    assert (sky.sun_elevation, sky.sun_rotation) == once


def test_the_base_is_the_house_and_not_the_last_frame(world) -> None:
    scene, sky = world
    base = base_sun_rotation(scene)
    lit(scene, 20, base)
    lit(scene, 8, base)
    assert sky.sun_rotation == pytest.approx(base + math.radians(sun_for_hour(8)[1]))


def test_a_number_that_is_not_a_clock_hour_crashes() -> None:
    with pytest.raises(RenderError):
        sun_for_hour(24)
    with pytest.raises(RenderError):
        lit(bpy.context.scene, -1, 0.0)


def test_the_sun_is_up_by_day_and_down_by_night() -> None:
    for hour in range(7, 18):
        assert sun_for_hour(hour)[0] > 0, hour
    for hour in [*range(0, 6), *range(19, 24)]:
        assert sun_for_hour(hour)[0] < 0, hour


def test_the_equinox_puts_sunrise_and_sunset_on_the_hour() -> None:
    assert sun_for_hour(6)[0] == pytest.approx(0.0, abs=1e-9)
    assert sun_for_hour(18)[0] == pytest.approx(0.0, abs=1e-9)


def test_noon_is_the_highest_the_sun_gets_and_faces_the_house_south() -> None:
    elevations = [sun_for_hour(h)[0] for h in range(24)]
    assert max(elevations) == elevations[12]
    assert sun_for_hour(12)[1] == pytest.approx(0.0)


def test_the_sun_crosses_the_sky_once_and_in_one_direction() -> None:
    """East before noon, west after, and never back the way it came.

    The bug this shape rules out is a table that read plausibly per hour and
    doubled back somewhere in the middle of the day.
    """
    daylight = [sun_for_hour(h)[1] for h in range(6, 19)]
    assert daylight == sorted(daylight)
    assert sun_for_hour(8)[1] < 0
    assert sun_for_hour(16)[1] > 0


def _lamp(scene, name: str, at=(0.0, 0.0, 2.0), energy: float = 100.0):
    light = bpy.data.lights.new(name, type="POINT")
    light.energy = energy
    obj = bpy.data.objects.new(name, light)
    obj.location = at
    scene.collection.objects.link(obj)
    return obj


def test_a_rooms_switch_hides_its_lamps_and_nobody_elses(world) -> None:
    scene, _ = world
    hall, den = _lamp(scene, "hall-lamp"), _lamp(scene, "den-lamp", at=(10.0, 0.0, 2.0))
    lamps = {"hall": ["hall-lamp"], "den": ["den-lamp"]}
    base = base_sun_rotation(scene)
    applied = lit(scene, 22, base, {"hall": "off", "den": "on"}, lamps)
    # Off is dim, not dark, and nothing is hidden.
    assert hall.data.energy == pytest.approx(100.0 * LIGHTS_OFF_DIM)
    assert den.data.energy == pytest.approx(100.0)
    assert not hall.hide_render and not den.hide_render
    assert applied["lights_off"] == ["hall"]
    # The hour has no say any more: three in the morning burns like ten at
    # night — and switching back on restores the house's number, not the
    # dimmed one scaled again.
    lit(scene, 3, base, {"hall": "on"}, lamps)
    assert hall.data.energy == pytest.approx(100.0)
    lit(scene, 3, base, {"hall": "off"}, lamps)
    lit(scene, 3, base, {"hall": "off"}, lamps)
    assert hall.data.energy == pytest.approx(100.0 * LIGHTS_OFF_DIM)
    # A room the view carries no state for burns, the way a house is baked.
    lit(scene, 3, base, {}, lamps)
    assert hall.data.energy == pytest.approx(100.0)


def test_a_switch_in_a_room_with_no_lamps_is_a_named_crash(world) -> None:
    scene, _ = world
    with pytest.raises(RenderError, match="attic"):
        lit(scene, 12, base_sun_rotation(scene), {"attic": "off"}, {"hall": []})


def test_relight_reports_what_it_applied(world) -> None:
    scene, sky = world
    applied = lit(scene, 3, base_sun_rotation(scene))
    assert applied["hour"] == 3
    assert applied["lights_off"] == []
    assert applied["sun_elevation_deg"] == pytest.approx(math.degrees(sky.sun_elevation))


def test_the_sun_is_dimmed_and_the_report_says_so(world) -> None:
    from ludius.simulator.render.lighting import SUN_INTENSITY

    scene, sky = world
    applied = lit(scene, 12, base_sun_rotation(scene))
    assert sky.sun_intensity == pytest.approx(SUN_INTENSITY)
    assert applied["sun_intensity"] == pytest.approx(SUN_INTENSITY)
    assert SUN_INTENSITY < 1.0


# -- every room has a lamp ----------------------------------------------------------


def test_a_room_the_bake_left_dark_gets_a_fill_position() -> None:
    from ludius.simulator.render.lighting import FILL_ABOVE_FLOOR_M, room_fills

    rooms = {
        "lit": (4.0, ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0))),
        "dark": (4.0, ((10.0, 0.0, 0.2), (11.0, 0.0, 0.2))),
    }
    # A lamp bright enough to cover the lit room's floor; the dark room has none.
    fills = room_fills(rooms, lamps=[(0.4, 0.1, 100.0)])
    assert list(fills) == ["dark"]
    x, y, z, energy = fills["dark"]
    assert (x, y) == (10.5, 0.0)
    assert z == pytest.approx(0.2 + FILL_ABOVE_FLOOR_M)
    # Sized to the room's whole shortfall: 9 W/m² over 4 m², none of it met.
    assert energy == pytest.approx(9.0 * 4.0)


def test_a_room_with_no_floor_anchor_is_a_named_crash() -> None:
    from ludius.simulator.render.lighting import room_fills

    with pytest.raises(ValueError, match="attic"):
        room_fills({"attic": (5.0, ()), "hall": (5.0, ((0.0, 0.0, 0.0),))}, lamps=[])


def test_a_lamp_counts_for_the_room_whose_anchors_it_stands_among() -> None:
    from ludius.simulator.render.lighting import room_fills

    rooms = {
        "east": (1.0, ((10.0, 0.0, 0.0),)),
        "west": (1.0, ((0.0, 0.0, 0.0),)),
    }
    # One bright lamp, clearly in the east room: it covers east's 9 W floor, so
    # only the west room needs a fill.
    assert list(room_fills(rooms, lamps=[(9.6, 0.3, 100.0)])) == ["west"]
    # No lamps anywhere: both fall short.
    assert list(room_fills(rooms, lamps=[])) == ["east", "west"]


def test_ensure_room_lamps_lights_the_dark_rooms_like_the_baked_ones(world) -> None:
    from ludius.house.places import Anchor, Places, Room
    from ludius.simulator.render.lighting import ensure_room_lamps, interior_lamps

    scene, _ = world
    baked = bpy.data.lights.new("baked-lamp", type="POINT")
    baked.energy = 100.0
    obj = bpy.data.objects.new("baked-lamp", baked)
    obj.location = (0.4, 0.1, 2.0)
    scene.collection.objects.link(obj)

    places = Places(
        house_key="k",
        rooms=(
            Room(
                name="lit",
                floor_area_m2=9.0,
                anchors=(Anchor(name="floor-0", kind="floor", at=(0.0, 0.0, 0.0), clear_m=0.9),),
            ),
            Room(
                name="dark",
                floor_area_m2=9.0,
                anchors=(Anchor(name="floor-0", kind="floor", at=(10.0, 0.0, 0.0), clear_m=0.9),),
            ),
        ),
    )
    by_room = ensure_room_lamps(scene, places)
    # The baked lamp is the lit room's; the dark room got a fill of its own.
    assert by_room == {"lit": ["baked-lamp"], "dark": ["room-light-dark"]}
    fills = [o for o in interior_lamps() if o.name.startswith("room-light-")]
    assert [o.name for o in fills] == ["room-light-dark"]
    # The fill makes up the dark room's whole shortfall to the floor (9 W/m² over
    # 9 m², none of it met), and the room's switch reaches it and nothing else.
    assert fills[0].data.energy == pytest.approx(9.0 * 9.0)
    base = base_sun_rotation(scene)
    relight(scene, 22, base, {"dark": "off"}, by_room)
    assert fills[0].data.energy == pytest.approx(81.0 * LIGHTS_OFF_DIM)
    assert obj.data.energy == pytest.approx(100.0)
    relight(scene, 22, base, {"dark": "on", "lit": "off"}, by_room)
    assert fills[0].data.energy == pytest.approx(81.0)
    assert obj.data.energy == pytest.approx(100.0 * LIGHTS_OFF_DIM)
    # Idempotent: a second renderer session adds nothing on top.
    assert ensure_room_lamps(scene, places) == by_room


def test_a_floorless_room_is_named_before_any_lamp_is_booked(world) -> None:
    from ludius.house.places import Anchor, Places, Room
    from ludius.simulator.render.lighting import ensure_room_lamps, room_of

    scene, _ = world
    _lamp(scene, "a-lamp")
    places = Places(
        house_key="k",
        rooms=(
            Room(
                name="hall",
                floor_area_m2=1.0,
                anchors=(Anchor(name="floor-0", kind="floor", at=(0.0, 0.0, 0.0), clear_m=0.9),),
            ),
            Room(name="attic", floor_area_m2=1.0, anchors=()),
        ),
    )
    with pytest.raises(ValueError, match="attic"):
        ensure_room_lamps(scene, places)
    with pytest.raises(ValueError, match="attic"):
        room_of({"hall": (1.0, ((0.0, 0.0, 0.0),)), "attic": (1.0, ())}, (0.0, 0.0))


def test_a_parented_lamp_is_booked_by_where_it_stands_not_its_offset(world) -> None:
    """An editor house parents its lamps; `location` is then relative to the
    parent and reads as the origin for every one of them."""
    from ludius.house.places import Anchor, Places, Room
    from ludius.simulator.render.lighting import ensure_room_lamps

    scene, _ = world
    parent = bpy.data.objects.new("fixture", None)
    parent.location = (10.0, 0.0, 0.0)
    scene.collection.objects.link(parent)
    lamp = _lamp(scene, "child-lamp", at=(0.0, 0.0, 2.0), energy=1000.0)
    lamp.parent = parent
    bpy.context.view_layer.update()
    places = Places(
        house_key="k",
        rooms=(
            Room(
                name="west",
                floor_area_m2=1.0,
                anchors=(Anchor(name="floor-0", kind="floor", at=(0.0, 0.0, 0.0), clear_m=0.9),),
            ),
            Room(
                name="east",
                floor_area_m2=1.0,
                anchors=(Anchor(name="floor-0", kind="floor", at=(10.0, 0.0, 0.0), clear_m=0.9),),
            ),
        ),
    )
    by_room = ensure_room_lamps(scene, places)
    assert by_room["east"] == ["child-lamp"]
    assert by_room["west"] == ["room-light-west"]
