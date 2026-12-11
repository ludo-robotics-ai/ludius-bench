"""Stage two of the bake: open the blend and measure the house.

`read_places` hands `measure` the meshes of the source the house came from
(Infinigen's names or the editor's draft); `measure` reads the places, walk
graph, furniture cards, doors and devices off the open scene."""

from __future__ import annotations

import json
import math
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import bpy

from ludius.house.bake import editor
from ludius.house.bake.anchors import SEAT_FACTORIES, floor_anchors, rasterise, seat_anchors
from ludius.house.bake.cards import FACTORY_NAME, KIND_WORDS, furniture_cards, infinigen_word
from ludius.house.bake.doors import door_leaves, measure_doors, prepare_doors
from ludius.house.bake.entrance import partition_entrance
from ludius.house.bake.interaction import assign_added_surfaces
from ludius.house.bake.mesh import (
    FURNITURE_MARK,
    OBSTACLE_SUFFIXES,
    _tree_and_box,
    floor_of,
    named_floor_objects,
    obstacles,
    on_floor,
)
from ludius.house.bake.nav import assemble
from ludius.house.bake.sight import Rays, sightlines
from ludius.house.bake.surfaces import (
    SURFACE_FACTORIES,
    clear_of_pieces,
    surface_spots,
    top_samples,
)
from ludius.house.body import BODY_R_M, ROBOT_EYE_M, SEARCH_SIGHT_M, SIGHT_AIM_RISE
from ludius.house.devices import DEVICES_SCHEMA, Devices, RoomDevices
from ludius.house.doors import DOORS_SCHEMA
from ludius.house.nav import NAV_SCHEMA, Nav, walk_components, walk_edges
from ludius.house.objects import OBJECTS_SCHEMA, Objects
from ludius.house.places import PLACES_SCHEMA, Anchor, Places, Room
from ludius.house.spec import INTERACTION_VARIANTS, EditorHouseSpec, HouseSpec
from ludius.house.store import read_versioned
from ludius.spots import ENTRANCE, split_spot, spot_name


@dataclass(frozen=True)
class Measurables:
    """What a house's source hands the measure: which meshes are which.

    Every list of obstacles is `(object, tree, box)` rows as `_tree_and_box`
    makes them. `furniture` is what a body keeps clear of besides the walls;
    `doors` are the hinged leaves, visible to rays and not solid, empty for a
    house whose doorways are all measured open. Ordering inside each list does
    not matter — the measure sorts what it needs sorted by object name.
    """

    floors: list[tuple[str, object]]
    walls: list
    furniture: list
    doors: list
    closed_angles: dict[str, float]
    entrance_at: tuple[float, float, float]
    # The matcher's word for one piece — Infinigen's factory table, or the
    # editor's chain of names (`editor.word_of`).
    word_of: Callable[[object], str]
    # Which switchable devices each room carries, by the source's room names.
    # Empty for a room that carries none and for a generator whose scenes
    # carry no tagged variants (Infinigen).
    room_devices: dict[str, RoomDevices]


def _infinigen_source(spec: HouseSpec, blend: Path) -> Measurables:
    bpy.ops.wm.open_mainfile(filepath=str(blend))
    closed_angles = prepare_doors(authored_angles=spec.variant in INTERACTION_VARIANTS)
    every = obstacles()
    entry = bpy.data.objects.get("entrance")
    if entry is None:
        raise ValueError("baked house has no entrance mesh; an entry is required")
    # Leaves are found the way the door bake always found them — every mesh
    # named for a door factory — not through `obstacles()`, whose furniture
    # mark a leaf happens to carry today and need not tomorrow.
    doors = [(o, *_tree_and_box(o)) for o in door_leaves()]
    leaf_names = {o.name for o, _tree, _box in doors}
    return Measurables(
        floors=named_floor_objects(bpy.data.objects),
        walls=[o for o in every if any(o[0].name.endswith(x) for x in OBSTACLE_SUFFIXES)],
        furniture=[o for o in every if FURNITURE_MARK in o[0].name and o[0].name not in leaf_names],
        doors=doors,
        closed_angles=closed_angles,
        entrance_at=tuple(entry.matrix_world.translation),
        word_of=infinigen_word,
        room_devices={},
    )


def _editor_source(out_dir: Path) -> Measurables:
    draft = editor.load_draft(out_dir)
    editor.open_prepared(out_dir / "scene.blend", draft)
    # The prepare step hung each leaf and authored its closed angle, so the
    # door measure runs as it does on an Infinigen house.
    closed_angles = prepare_doors(authored_angles=True)
    return Measurables(
        floors=editor.floors(draft),
        walls=[(o, *_tree_and_box(o)) for o in editor.walls()],
        furniture=[(o, *_tree_and_box(o)) for o in editor.furniture()],
        doors=[(o, *_tree_and_box(o)) for o in door_leaves()],
        closed_angles=closed_angles,
        entrance_at=editor.entrance_point(draft),
        word_of=editor.word_of(draft, KIND_WORDS, FACTORY_NAME),
        room_devices=editor.room_devices(draft),
    )


def _interaction_house(spec: HouseSpec | EditorHouseSpec) -> bool:
    return isinstance(spec, EditorHouseSpec) or (
        isinstance(spec, HouseSpec) and spec.variant in INTERACTION_VARIANTS
    )


def read_places(spec: HouseSpec | EditorHouseSpec, out_dir: Path) -> tuple[Places, Nav, Objects]:
    """Stage two: open the .blend, measure the places, rasterise the nav."""
    if isinstance(spec, EditorHouseSpec):
        # The editor source refuses a draft or a scene it cannot read by
        # raising; the bake says it the way it says every other refusal. The
        # draft-reading step is wrapped alone, so a KeyError out of it names
        # the draft and a KeyError out of the shared measure never does.
        try:
            parts = _editor_source(out_dir)
        except (ValueError, FileNotFoundError, RuntimeError) as refused:
            sys.exit(f"ERROR: {refused}")
        except KeyError as missing:
            # A draft that carries the right schema tag but not a key the
            # source reads — a partial write, an exporter that moved on.
            sys.exit(
                f"ERROR: {out_dir / 'draft.json'} has no {missing.args[0]!r} where one is read"
            )
        try:
            return measure(spec, parts, out_dir)
        except ValueError as refused:
            # The editor's word lookup runs inside the measure and refuses by
            # raising, like the source does.
            sys.exit(f"ERROR: {refused}")
    return measure(spec, _infinigen_source(spec, out_dir / "scene.blend"), out_dir)


def measure(
    spec: HouseSpec | EditorHouseSpec, parts: Measurables, out_dir: Path
) -> tuple[Places, Nav, Objects]:
    """Everything a house's places are, measured off the open scene. Writes
    `doors.json` into `out_dir` on the way; the caller writes the rest."""
    by_name = lambda row: row[0].name  # noqa: E731
    # Solid is what a body keeps clear of; a door is visible and not solid.
    solid = sorted(parts.walls + parts.furniture, key=by_name)
    every = sorted(solid + parts.doors, key=by_name)
    seats = [o for o in parts.furniture if any(f in o[0].name for f in SEAT_FACTORIES)]
    surfaces = [o for o in parts.furniture if any(f in o[0].name for f in SURFACE_FACTORIES)]
    samples = top_samples(surfaces)
    print(
        f"{len(every)} obstacles, {len(parts.doors)} of them doors, "
        f"{len(seats)} seats, {len(surfaces)} surface pieces",
        flush=True,
    )

    # First pass: every floor mesh with its kind and its own room index. The
    # index is only needed to break a tie, so it is carried, not used, until the
    # kinds are counted. `living-room_0/0.floor` -> kind `living-room`, idx 0.
    # Only the trailing `_<n>/<m>` is stripped: splitting on the first
    # underscore would silently shorten a kind that has one to something that is
    # not its name.
    measured: list[tuple[str, float, list[Anchor], list]] = []
    floors: list[tuple[list, float]] = []
    named_floors: dict[str, list] = {}
    for name, obj in parts.floors:
        tris, floor_z, area = floor_of(obj)
        floors.append((tris, floor_z))
        named_floors[name] = tris
        anchors = floor_anchors(tris, floor_z, solid)
        if not anchors:
            sys.exit(
                f"ERROR: nowhere to stand in {name} — every point on its floor is within "
                f"{BODY_R_M} m of a wall or a piece of furniture. A room a body cannot enter "
                "is a house this benchmark cannot use."
            )
        anchors += seat_anchors(tris, floor_z, seats)
        measured.append((name, area, anchors, surface_spots(tris, surfaces, samples)))

    print("rasterising the walk grid", flush=True)
    proven = [a.at[:2] for _n, _a, anchors, _s in measured for a in anchors if a.kind == "floor"]
    grid = rasterise(floors, solid, proven)
    walkable = sum(row.count("1") for row in grid.walk)
    print(f"  {grid.nx} x {grid.ny} cells, {walkable} walkable", flush=True)

    # A resting spot no stand spot can see is not a resting spot. A thing put
    # there could never be found — a cabinet top above the eye, a shelf spot
    # walled in by the books beside it — so it is dropped, out loud, before the
    # survivors are numbered. `assemble`'s own cover check stays as the
    # backstop this filter has to satisfy.
    stand = {
        spot_name(name, a.name): a.at
        for name, _a, anchors, _s in measured
        for a in anchors
        if a.kind == "floor"
    }

    # A furnished house pens floor off — the strip a sofa traps against a
    # wall. A floor spot in such a pocket can never be walked to, so it is
    # dropped, out loud, before the survivors are renumbered — the same move
    # the unseeable resting spots get below. A whole room with no reachable
    # spot is different: that is a doorway furnished shut, and it crashes.
    # Pruned before the resting-spot pass, so a surface seen only from a
    # pocket is dropped too. `assemble`'s connectivity check stays as the
    # backstop this filter has to satisfy.
    pieces = walk_components(stand, walk_edges(grid, stand))
    penned = {s for piece in pieces[1:] for s in piece}
    for spot in sorted(penned):
        room_name, anchor_name = split_spot(spot)
        print(
            f"  {room_name}: dropped floor spot {anchor_name} — furniture pens it off "
            "from the rest of the house",
            flush=True,
        )
    if penned:
        pruned = []
        for name, area, anchors, candidates in measured:
            floors = [
                a for a in anchors if a.kind == "floor" and spot_name(name, a.name) not in penned
            ]
            if not floors:
                sys.exit(f"ERROR: {name} has no reachable floor spot — a doorway is furnished shut")
            floors = [a.model_copy(update={"name": f"floor-{i}"}) for i, a in enumerate(floors)]
            others = [a for a in anchors if a.kind != "floor"]
            pruned.append((name, area, floors + others, candidates))
        measured = pruned
        stand = {
            spot_name(name, a.name): a.at
            for name, _a, anchors, _s in measured
            for a in anchors
            if a.kind == "floor"
        }

    rays = Rays(every)

    def seen_from_somewhere(at, source) -> bool:
        """The resting-spot filter: some stand spot within the priced radius
        has a real clear ray to a cup's height above it — the furniture it
        sits on never counting as the thing in the way."""
        aim = (at[0], at[1], at[2] + SIGHT_AIM_RISE["surface"])
        return any(
            math.hypot(at[0] - x, at[1] - y) <= SEARCH_SIGHT_M
            and rays.clear((x, y, z + ROBOT_EYE_M), aim, frozenset({source}))
            for x, y, z in stand.values()
        )

    boxes = [(obj.name, tuple(lo), tuple(hi)) for obj, _t, (lo, hi) in parts.furniture]
    rooms: list[Room] = []
    for name, area, anchors, candidates in measured:
        kept: list[Anchor] = []
        for open_m, at, source in candidates:
            if seen_from_somewhere(at, source):
                kept.append(
                    Anchor(
                        name=f"surface-{len(kept)}",
                        kind="surface",
                        at=at,
                        clear_m=open_m,
                        source=source,
                    )
                )
            else:
                print(
                    f"  {name}: dropped a resting spot at z={at[2]:.2f} on {source} — "
                    "no stand spot sees it",
                    flush=True,
                )
        anchors = anchors + clear_of_pieces(name, kept, samples, boxes, seen_from_somewhere)
        rooms.append(Room(name=name, floor_area_m2=round(area, 3), anchors=tuple(anchors)))
        print(
            f"  {name:12} {area:7.2f} m2, "
            f"{sum(a.kind == 'floor' for a in anchors):3} floor, "
            f"{sum(a.kind == 'seat' for a in anchors):2} seat, "
            f"{sum(a.kind == 'surface' for a in anchors):3} surface",
            flush=True,
        )
    rooms.sort(key=lambda r: r.name)
    places = Places(house_key=spec.key, rooms=tuple(rooms))

    doors = measure_doors(
        places,
        named_floors,
        on_floor,
        Rays(solid),
        parts.closed_angles,
        [row[0] for row in parts.doors],
    )

    places, renames = partition_entrance(places, parts.entrance_at)
    doors = doors.rename_spots(renames)
    if _interaction_house(spec):
        places = assign_added_surfaces(places)

    # A leaf is a piece of furniture too — the matcher answers "the door" —
    # so the cards cover both lists.
    furniture = sorted(parts.furniture + parts.doors, key=by_name)
    objects = furniture_cards(named_floors, furniture, parts.walls, spec, parts.word_of)
    against = sum(c.against_wall for c in objects.cards)
    print(f"  {len(objects.cards)} furniture cards, {against} against a wall", flush=True)

    (out_dir / "doors.json").write_text(doors.model_dump_json(indent=2) + "\n")
    # Every measured room, including the entrance zone, with what its source
    # says it carries — nothing, for a zone or an Infinigen room.
    unplaced = sorted(set(parts.room_devices) - set(places.names()))
    if unplaced:
        raise ValueError(f"devices are placed in rooms the measure did not find: {unplaced}")
    devices = Devices(
        house_key=spec.key,
        rooms={name: parts.room_devices.get(name, RoomDevices()) for name in places.names()},
    )
    (out_dir / "devices.json").write_text(devices.model_dump_json(indent=2) + "\n")
    print("measuring the sight table with mesh rays", flush=True)
    sees, card_samples = sightlines(places, objects.cards, rays)
    pairs = sum(len(seen) for seen in sees.values())
    print(
        f"  {len(sees)} stand spots x {len(objects.cards)} cards + anchors: {pairs} clear lines",
        flush=True,
    )

    # `assemble` runs the connectivity and cover checks; a ValueError out of it
    # is this bake failing, in its own voice.
    try:
        nav = assemble(
            spec.key, grid, places, tuple(c.id for c in objects.cards), sees, card_samples
        )
    except ValueError as broken:
        sys.exit(f"ERROR: {broken}")
    print(f"  {len(nav.edges)} edges, {len(nav.cover)} patrol spots", flush=True)
    return places, nav, objects


def remeasure_because(
    places_path: Path, nav_path: Path, objects_path: Path, *, remeasure: bool
) -> str | None:
    """Why stage two has to run again, or `None` if it does not.

    One answer per run, so the caller prints one line and it is true. The three
    files are written together, so any one being stale re-measures them all.
    """
    for path, schema in (
        (places_path, PLACES_SCHEMA),
        (nav_path, NAV_SCHEMA),
        (objects_path, OBJECTS_SCHEMA),
        (places_path.parent / "doors.json", DOORS_SCHEMA),
        (places_path.parent / "devices.json", DEVICES_SCHEMA),
    ):
        # The loaders' own check, caught: a stale file is this question's answer.
        try:
            read_versioned(path, schema)
        except ValueError as stale:
            return str(stale)
    places_data = json.loads(places_path.read_text())
    if not any(r["name"] == ENTRANCE for r in places_data["rooms"]):
        return "the measured house has no entrance zone"
    if remeasure:
        return "--remeasure was asked for"
    return None
