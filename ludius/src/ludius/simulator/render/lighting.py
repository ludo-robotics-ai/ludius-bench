"""Turning the clock into light.

Infinigen has no time-of-day knob — sun elevation is fixed once, at generation.
A generated house can be relit afterwards, though: the sky node, the background
strength and the interior lamps all survive into the `.blend`, so opening it and
changing them is enough. That is why a house is baked once and never
regenerated per hour.
"""

from __future__ import annotations

import math

import bpy

from ludius.simulator.render import RenderError

# Where the sun is, is a place and a date. A house carries neither — Infinigen
# generates geometry, and a house spec has no location on it — so the light
# picks one and says so here.
#
# The date is an equinox: declination zero, sunrise at 06:00, sunset at 18:00,
# the same arc on all seven days of the week. That last part is the reason. A
# `RenderView` carries the hour and not the day, so a season would have to
# become a field before it could vary, and every render in the cache would split
# seven ways to buy an arc nobody looks at.
SITE_LATITUDE_DEG = 37.57
SOLAR_DECLINATION_DEG = 0.0

# How hard the sun hits, as a factor on the sky texture's default. The
# generated houses read overexposed — hard white patches on the floor at
# midday — and the owner picked 0.2 off a 0.6/0.45/0.3/0.2 line-up of the
# introduction panorama, judged by eye like the mood weights were judged on
# faces.
SUN_INTENSITY = 0.2


# What a room's lamps burn at when its lights are off, as a fraction of their
# energy. Not zero: a lamp-lit room at night with the sun down went pure black,
# which is neither what a house looks like — standby glow, the hall through the
# doorway, the street through the window — nor a picture anything can be read
# from. The owner asked for a little light and picked 2 % off a 2/3/5/8/15 %
# line-up of the Emily living room at 22:00: the room reads, and reads as off.
LIGHTS_OFF_DIM = 0.02

# Where a lamp's own energy is kept once relighting has scaled it, so the
# second frame scales the house's number and not the first frame's.
BASE_ENERGY = "lutopia_base_energy"


def _check_hour(hour: int) -> None:
    if not 0 <= hour <= 23:
        raise RenderError(f"hour {hour} is not a clock hour")


def sun_for_hour(hour: int) -> tuple[float, float]:
    """Elevation above the horizon, and azimuth measured from solar noon.

    Both in degrees. Azimuth runs positive towards the afternoon, so the sun
    walks from negative at dawn, through zero at noon, to positive at dusk, and
    the caller adds it to whichever way the house calls south.

    Clock time is read as solar time: no longitude, no equation of time. The
    site was chosen rather than surveyed, so correcting it would be arithmetic
    on a number that was already arbitrary.
    """
    _check_hour(hour)
    lat = math.radians(SITE_LATITUDE_DEG)
    dec = math.radians(SOLAR_DECLINATION_DEG)
    # Hour angle: 15 degrees an hour, zero at noon, negative before it.
    ha = math.radians(15.0 * (hour - 12))
    sin_elevation = math.sin(lat) * math.sin(dec) + math.cos(lat) * math.cos(dec) * math.cos(ha)
    # atan2 rather than the acos form, which divides by cos(elevation) and so
    # has the sun overhead as a hole in it.
    azimuth = math.atan2(math.sin(ha), math.cos(ha) * math.sin(lat) - math.tan(dec) * math.cos(lat))
    return math.degrees(math.asin(sin_elevation)), math.degrees(azimuth)


def _sky_and_background(scene):
    """Infinigen leaves Blender's orphan Background node in the tree beside its
    own, so take the one actually wired into World Output."""
    sky = [n for n in scene.world.node_tree.nodes if n.type == "TEX_SKY"]
    if len(sky) != 1:
        raise RenderError(f"expected exactly 1 Sky Texture in the world, found {len(sky)}")
    out = [n for n in scene.world.node_tree.nodes if n.type == "OUTPUT_WORLD"]
    if len(out) != 1:
        raise RenderError(f"expected exactly 1 World Output, found {len(out)}")
    links = [
        ln
        for ln in scene.world.node_tree.links
        if ln.to_node == out[0] and ln.to_socket.name == "Surface"
    ]
    if len(links) != 1 or links[0].from_node.type != "BACKGROUND":
        raise RenderError("World Output Surface is not fed by exactly one Background node")
    return sky[0], links[0].from_node


def interior_lamps() -> list:
    return [o for o in bpy.data.objects if o.type == "LIGHT" and not o.data.cycles.is_portal]


def _every_room_has_a_floor(
    rooms: dict[str, tuple[float, tuple[tuple[float, float, float], ...]]],
) -> None:
    floorless = sorted(name for name, (_area, anchors) in rooms.items() if not anchors)
    if floorless:
        # Without this the crash is min() on an empty sequence, three frames
        # from the room whose bake is what actually broke.
        raise ValueError(f"rooms with no floor anchor cannot hang a lamp: {floorless}")


def room_of(
    rooms: dict[str, tuple[float, tuple[tuple[float, float, float], ...]]], xy: tuple[float, float]
) -> str:
    """The room a lamp counts for: the one whose nearest floor anchor is
    nearest it. Rooms carry no polygon, and walls make nearest-anchor a
    faithful stand-in. Ties on the name, so the answer is one answer.
    Every room needs a floor anchor to be measured against, and a caller
    that has not checked gets the named error here, not min()'s."""
    _every_room_has_a_floor(rooms)
    return min(
        rooms,
        key=lambda r: (min(math.hypot(a[0] - xy[0], a[1] - xy[1]) for a in rooms[r][1]), r),
    )


# Where a fill lamp hangs: this far above the room's highest floor anchor.
# Chosen, not measured — below any ceiling Infinigen builds (2.6 m and up),
# high enough to read as a ceiling fixture rather than a floor one.
FILL_ABOVE_FLOOR_M = 2.3

# The floor of interior light a room gets, per square metre of its floor. Each
# lamp counts for the room whose floor anchor is nearest it; a room whose total
# falls short of `this * area` gets a fill sized to make up exactly the
# difference, so a body in it is lit from its own room and not left a silhouette
# against a brighter one through a doorway. A room that clears the floor from its
# own lamps gets nothing.
#
# In practice the big living rooms get a fill even though the bake lit them:
# their ceiling lamps sit just over the line into the next room, so nearest-
# anchor books them to the bathroom or the balcony and the living room reads as
# short. The fill puts that light back where the body stands. This replaces the
# old flat one-lamp-at-median fill, which was too weak for a 74 m² room — the
# reason the two-bedroom living room rendered dark. Chosen by render, like the
# sun and the mood weights: 9 lit the two-bedroom living room and the shipped
# fullhouse alike without blowing out the small rooms it also fills.
LAMP_FLOOR_W_PER_M2 = 9.0


def room_fills(
    rooms: dict[str, tuple[float, tuple[tuple[float, float, float], ...]]],
    lamps: list[tuple[float, float, float]],
) -> dict[str, tuple[float, float, float, float]]:
    """Which rooms fall short of the lamp floor, and the fill that makes each up.

    `rooms` is {name: (area_m2, floor_anchors)}; `lamps` is (x, y, energy). A
    lamp counts for the room `room_of` books it to. Returns
    {name: (x, y, z, energy)}: where the fill hangs — over the mean of the
    room's floor anchors — and how bright, sized to bring the room's total up to
    `LAMP_FLOOR_W_PER_M2 * area`. Pure, so the sizing is testable without a
    Blender session.
    """

    _every_room_has_a_floor(rooms)
    assigned: dict[str, float] = {name: 0.0 for name in rooms}
    for x, y, energy in lamps:
        assigned[room_of(rooms, (x, y))] += energy

    fills: dict[str, tuple[float, float, float, float]] = {}
    for name, (area, anchors) in sorted(rooms.items()):
        short = LAMP_FLOOR_W_PER_M2 * area - assigned[name]
        if short <= 0.0:
            continue
        x = sum(a[0] for a in anchors) / len(anchors)
        y = sum(a[1] for a in anchors) / len(anchors)
        z = max(a[2] for a in anchors) + FILL_ABOVE_FLOOR_M
        fills[name] = (x, y, z, short)
    return fills


def ensure_room_lamps(scene, places) -> dict[str, list[str]]:
    """Every room ends up lit to the floor, and every lamp belongs to one room.

    Infinigen places interior lamps where its generator felt like it — the
    shipped singleroom piles them in the living room, the two-bedroom variant
    spreads them thin across many rooms — so a room can be dark at night, or
    merely too dim to light a body against a brighter room next door. The
    benchmark's nights have to be seeable everywhere, so the renderer
    guarantees what the bake does not: a point light per SHORT room, sized to
    bring it up to `LAMP_FLOOR_W_PER_M2 * area`. A room already above the
    floor gets none.

    Returns {room: lamp object names} — the room's own lamps by `room_of` plus
    its fill — which is what `relight` switches when the scene says a room's
    lights are off. Lamp positions are world positions: an editor house parents
    its lamps, so `location` alone would book them all to the origin.
    """
    existing = interior_lamps()
    if not existing:
        raise RenderError("the house has no interior lamps at all — nothing says how bright one is")
    rooms = {
        r.name: (r.floor_area_m2, tuple(a.at for a in r.of_kind("floor"))) for r in places.rooms
    }
    # World matrices are computed by the depsgraph, not on assignment: a lamp
    # linked a moment ago still reads as standing at the origin until this.
    bpy.context.view_layer.update()
    # A lamp's energy is the house's number, not the last frame's dimmed one.
    placed = [
        (
            o.name,
            o.matrix_world.translation.x,
            o.matrix_world.translation.y,
            o.data.get(BASE_ENERGY, o.data.energy),
        )
        for o in existing
    ]
    lamps = [(x, y, energy) for _name, x, y, energy in placed]
    by_room: dict[str, list[str]] = {name: [] for name in rooms}
    for name, x, y, _energy in placed:
        by_room[room_of(rooms, (x, y))].append(name)
    for name, (x, y, z, energy) in room_fills(rooms, lamps).items():
        if f"room-light-{name}" not in bpy.data.objects:
            light = bpy.data.lights.new(f"room-light-{name}", type="POINT")
            light.energy = energy
            fill = bpy.data.objects.new(f"room-light-{name}", light)
            fill.location = (x, y, z)
            scene.collection.objects.link(fill)
        by_room[name].append(f"room-light-{name}")
    return by_room


def base_sun_rotation(scene) -> float:
    """The sun rotation the house was generated with. Read once, before relighting.

    This is what the house calls south — arbitrary, because Infinigen picked it,
    but fixed, and every azimuth is an offset from it. Taking the base from the
    live value instead would add the offset again on every call, and the sun
    would walk further round the sky with each render — which reads as noise,
    not as a bug, because each frame on its own looks plausible.
    """
    return _sky_and_background(scene)[0].sun_rotation


def relight(
    scene,
    hour: int,
    base_rotation: float,
    lights: dict[str, str],
    lamps_by_room: dict[str, list[str]],
) -> dict:
    """Set the sun for this hour and each room's lamps to what the scene says.

    `lights` is room to `"on"`/`"off"` — `RenderView.rooms`' lighting column;
    a room the view carries no state for burns, the way a house is baked. Off
    is dim, not dark: the room's lamps drop to `LIGHTS_OFF_DIM` of themselves.
    The sun is untouched by any of it: what a switch changes is the room's own
    light, and at noon the difference is smaller than at night, which is the
    same truth a camera sees. Returns what it applied.
    """
    sky, background = _sky_and_background(scene)
    elevation, azimuth = sun_for_hour(hour)
    sky.sun_elevation = math.radians(elevation)
    sky.sun_rotation = base_rotation + math.radians(azimuth)
    sky.sun_intensity = SUN_INTENSITY
    unknown = sorted(set(lights) - set(lamps_by_room))
    if unknown:
        raise RenderError(
            f"the scene switches lights in {unknown}, rooms this house has no lamps for"
        )
    off = sorted(room for room, power in lights.items() if power == "off")
    for room, names in lamps_by_room.items():
        for name in names:
            lamp = bpy.data.objects[name].data
            if BASE_ENERGY not in lamp:
                lamp[BASE_ENERGY] = lamp.energy
            lamp.energy = lamp[BASE_ENERGY] * (LIGHTS_OFF_DIM if room in off else 1.0)
    return {
        "hour": hour,
        "sun_elevation_deg": elevation,
        "sun_azimuth_offset_deg": azimuth,
        "sun_intensity": SUN_INTENSITY,
        "lights_off": off,
        "background_strength": background.inputs["Strength"].default_value,
    }
