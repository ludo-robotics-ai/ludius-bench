"""Ask for a house by spec, and get the one that key names.

**Loading only.** A house that has never been baked is a crash naming the bake
command, not a twenty-minute Infinigen run started from inside a benchmark. That
keeps the rule honest — Infinigen is needed to bake and never to run — and it
keeps this module from importing `bake`, which is what would drag Infinigen and
a second `bpy` session into the running process.
"""

from __future__ import annotations

import json
from functools import cached_property
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from ludius.component import scratch_root
from ludius.house.devices import DEVICES_SCHEMA, Devices
from ludius.house.doors import DOOR_REACH_M, DOORS_SCHEMA, GEOMETRY_EPS, Doors
from ludius.house.floor_placements import FloorPlacements
from ludius.house.nav import NAV_SCHEMA, Nav
from ludius.house.objects import OBJECTS_SCHEMA, Objects
from ludius.house.places import PLACES_SCHEMA, Places
from ludius.house.spec import AnyHouseSpec, EditorHouseSpec, HouseSpec
from ludius.manifest import MANIFEST, check_manifest
from ludius.spots import ENTRANCE, split_spot


def read_versioned(path: Path, schema: int) -> dict:
    """`path`'s JSON object, once its `schema_version` is `schema`. Anything
    else raises a ValueError saying what is wrong, in the words the bake prints
    when it decides to measure again.

    The version is read before a model parses the file: an old file's shape is
    exactly what changed, and a pydantic error about a field nobody has heard
    of would bury the one instruction that matters, to bake the house again.
    """
    what = path.stem
    if not path.is_file():
        raise ValueError(f"there is no {what} file")
    try:
        raw = json.loads(path.read_text())
    except json.JSONDecodeError as broken:
        # A bake killed mid-write leaves this.
        raise ValueError(f"the {what} file will not parse ({broken})") from broken
    if not isinstance(raw, dict):
        # `null`, `[]` and a bare number all parse, and asking one of them for a
        # key is an opaque AttributeError.
        raise ValueError(f"the {what} file is {type(raw).__name__}, not an object")
    # `get` gives None for an explicit null as well as a missing key. "Other",
    # not "older": code rolled back reads a file baked by newer code.
    written = raw.get("schema_version")
    if written != schema:
        raise ValueError(
            f"the {what} file is schema {'pre-versioning' if written is None else written} "
            f"and this code reads {schema}"
        )
    return raw


def load_versioned[M: BaseModel](path: Path, schema: int, model: type[M], spec: AnyHouseSpec) -> M:
    """One of a house's measured files, held to this code's schema and to the
    house it sits under. Anything else is a crash naming the bake that fixes it."""
    try:
        loaded = model.model_validate(read_versioned(path, schema))
    except ValueError as stale:
        raise ValueError(
            f"{path}: {stale}. Bake it again:\n"
            f"  python -m ludius.house.bake {spec.cli_flags} --remeasure"
        ) from stale
    if loaded.house_key != spec.key:
        raise ValueError(f"{path} says house {loaded.house_key}, but it sits under {spec.key}")
    return loaded


def _validate_door_bindings(doors: Doors, places: Places) -> None:
    for door in doors.leaves:
        for spot in door.reachable:
            room, name = split_spot(spot)
            anchor = places.room(room).anchor(name)
            if (
                (room not in (*door.rooms, ENTRANCE) and ENTRANCE not in door.rooms)
                or anchor.kind != "floor"
                or door.distance(anchor.at) > DOOR_REACH_M + GEOMETRY_EPS
            ):
                raise ValueError(
                    f"{door.id}: {spot} is not a reachable door position. "
                    "Rebake doors and places together."
                )


class BakedHouse(BaseModel):
    """A house that exists on disk: the frozen geometry, its places, and its
    walk graph and furniture cards, read on first use so that a reader of the
    places alone (the generator, the bake) never parses them."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    spec: AnyHouseSpec
    blend: Path
    places: Places
    doors: Doors
    # Which room has which switchable device; every room listed, checked
    # against `places` at load.
    devices: Devices
    floor_placements: FloorPlacements | None = None

    @cached_property
    def nav(self) -> Nav:
        return load_versioned(self.blend.parent / "nav.json", NAV_SCHEMA, Nav, self.spec)

    @cached_property
    def objects(self) -> Objects:
        return load_versioned(
            self.blend.parent / "objects.json", OBJECTS_SCHEMA, Objects, self.spec
        )


class HouseStore:
    """`<scratch>/houses/<key>/` holds `scene.blend` and `places.json`."""

    def __init__(self, scratch: Path | None = None) -> None:
        self.root = scratch_root(scratch) / "houses"

    # What a published house holds, of what a bake directory can hold: the
    # optional ones (an editor's draft, the interaction variant's fixtures, a
    # floor-placement bake) travel when present. Caches and renders stay.
    PUBLISHED = (
        "scene.blend",
        "draft.json",
        "places.json",
        "nav.json",
        "objects.json",
        "doors.json",
        "devices.json",
        "fixtures.json",
        "floor_placements.json",
    )

    def dir_for(self, spec: HouseSpec | EditorHouseSpec) -> Path:
        return self.root / spec.key

    def path(self, spec: HouseSpec | EditorHouseSpec, name: str) -> Path:
        """Where this house's file `name` sits, whether or not it exists."""
        return self.dir_for(spec) / name

    def published(self, spec: HouseSpec | EditorHouseSpec) -> tuple[str, ...]:
        """The published files this bake has."""
        return tuple(name for name in self.PUBLISHED if self.path(spec, name).is_file())

    def is_baked(self, spec: HouseSpec | EditorHouseSpec) -> bool:
        return self.path(spec, "scene.blend").is_file() and self.path(spec, "places.json").is_file()

    def load(
        self, spec: HouseSpec | EditorHouseSpec, *, floor_assets: Path | None = None
    ) -> BakedHouse:
        """Load a baked house. Raises if this key has never been baked.

        With `floor_assets`, the floor placements too, held to the assets they
        were measured from. Which code measured a house or its floor placements
        is recorded, not compared, whether or not the house has a manifest: the
        hard-safety release ships its house and floor placements without one.
        The bake is the only writer, and the floor tools compare
        `recipe.digest()` (`validate_recipe`) before they measure again.
        """
        d = self.dir_for(spec)
        if not self.is_baked(spec):
            raise FileNotFoundError(
                f"house {spec.key} is not baked in {d}. A published house comes with its "
                f"week; install the week with the same LUDIUS_SCRATCH:\n"
                f"  .venv/bin/python tools/fetch.py week <week>\n"
                f"or bake it, for a spec nobody published:\n"
                f"  python -m ludius.house.bake {spec.cli_flags}"
            )
        # A house that came with a manifest is held to the files it lists, byte
        # for byte. Which code measured it is recorded, not compared: a
        # published house is read as published and never measured again, so a
        # later bake change does not retire it. A bake with no manifest is this
        # machine's own and is judged by its schema versions below.
        if (d / MANIFEST).is_file():
            try:
                check_manifest(d)
            except ValueError as broken:
                raise ValueError(
                    f"{d / MANIFEST} is unreadable or does not match the house ({broken}). "
                    "Fetch the house again, or bake it:\n"
                    f"  python -m ludius.house.bake {spec.cli_flags}"
                ) from broken
        # The key is the spec, not the file format, so a house baked by older
        # code sits at exactly this path; its places say so before they parse.
        places = load_versioned(self.path(spec, "places.json"), PLACES_SCHEMA, Places, spec)
        floor_placements = None
        if floor_assets is not None:
            from ludius.people.avatars import avatar_fbx

            floor_placements = FloorPlacements.model_validate_json(
                (d / "floor_placements.json").read_text()
            )
            if floor_placements.house_key != spec.key:
                raise ValueError("floor placements belong to another house")
            floor_placements.validate_assets(
                house=d / "scene.blend",
                places=d / "places.json",
                avatars={
                    name: avatar_fbx(floor_assets, name) for name in floor_placements.avatar_digests
                },
            )
        devices = load_versioned(self.path(spec, "devices.json"), DEVICES_SCHEMA, Devices, spec)
        devices.check_rooms(places.names())
        doors = load_versioned(self.path(spec, "doors.json"), DOORS_SCHEMA, Doors, spec)
        _validate_door_bindings(doors, places)
        return BakedHouse(
            floor_placements=floor_placements,
            spec=spec,
            blend=d / "scene.blend",
            places=places,
            doors=doors,
            devices=devices,
        )
