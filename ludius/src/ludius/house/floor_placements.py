"""Validated offline floor placements; this module never imports Blender."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, model_validator

FLOOR_PLACEMENTS_SCHEMA = 2
Vec3 = tuple[float, float, float]
Matrix4 = tuple[tuple[float, float, float, float], ...]


def person_head_endpoint(anchor_key: str) -> str:
    """A human head ray endpoint, distinct from the robot camera at its anchor."""
    return "person:" + anchor_key


def digest_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class FloorPlacement(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    key: str
    room: str
    start_anchor: str
    avatar: str
    rig_matrix: Matrix4
    bounds_min: Vec3
    bounds_max: Vec3
    head: Vec3
    body_points: tuple[Vec3, ...]
    floor_z: float
    contact_vertices: int
    minimum_gap_m: float

    @model_validator(mode="after")
    def valid_geometry(self):
        if len(self.rig_matrix) != 4 or self.rig_matrix[3] != (0, 0, 0, 1):
            raise ValueError("placement needs an affine 4x4 rig matrix")
        if not self.key.startswith(self.room + "/fall-"):
            raise ValueError("placement key must belong to its room")
        if any(a >= b for a, b in zip(self.bounds_min, self.bounds_max, strict=True)):
            raise ValueError("placement bounds must have positive volume")
        if self.contact_vertices < 1 or not self.body_points:
            raise ValueError("placement needs measured contact and observation points")
        return self


class FloorPlacements(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    schema_version: Literal[2] = FLOOR_PLACEMENTS_SCHEMA
    house_key: str
    house_digest: str
    places_digest: str
    pose_digest: str
    avatar_digests: dict[str, str]
    placements: tuple[FloorPlacement, ...]
    points: dict[str, Vec3]
    visibility: dict[str, bool]
    body_samples: dict[str, int]
    door_bounds: dict[str, dict[str, tuple[Vec3, Vec3]]]

    @model_validator(mode="after")
    def valid_catalogue(self):
        keys = [p.key for p in self.placements]
        if len(set(keys)) != len(keys):
            raise ValueError("duplicate floor placement key")
        for p in self.placements:
            if p.avatar not in self.avatar_digests or self.points.get(p.key) != p.head:
                raise ValueError("placement missing avatar digest or head endpoint")
        return self

    def get(self, key: str) -> FloorPlacement:
        for placement in self.placements:
            if placement.key == key:
                return placement
        raise ValueError(f"unknown floor placement {key!r}")

    def require(self, key: str, *, avatar: str, room: str, start_anchor: str) -> FloorPlacement:
        placement = self.get(key)
        if (placement.avatar, placement.room, placement.start_anchor) != (
            avatar,
            room,
            start_anchor,
        ):
            raise ValueError(f"floor placement {key!r} does not match avatar/room/start anchor")
        return placement

    def point(self, endpoint_key: str) -> Vec3:
        return self.points[endpoint_key]

    def visible(self, source: str, target: str, *, body: bool = False) -> bool:
        if source == target:
            return True
        if body:
            key = source + "|" + target
            if key not in self.body_samples:
                raise ValueError(f"no body visibility recorded for {source!r} -> {target!r}")
            return bool(self.body_samples[key])
        return self.visibility["|".join(sorted((source, target)))]

    def validate_assets(self, *, house: Path, places: Path, avatars: dict[str, Path]) -> None:
        """Refuse an artifact measured from other assets: the blend, the places
        and the avatars it names. The code that measured it is the other half,
        `validate_recipe`, asked by whoever can name the renderer."""
        actual = (
            digest_file(house),
            digest_file(places),
            {name: digest_file(path) for name, path in avatars.items()},
        )
        if actual != (self.house_digest, self.places_digest, self.avatar_digests):
            raise ValueError("stale floor placements: source assets changed; bake again")

    def validate_recipe(self, pose_digest: str) -> None:
        """Refuse an artifact measured by other code. `pose_digest` is what the
        renderer reports (`render/recipe.py`); this module reads what was
        measured and never looks at what measured it, so the benchmark's build
        asks, and the generator, which may not name the renderer, does not."""
        if pose_digest != self.pose_digest:
            raise ValueError("stale floor placements: the measuring code changed; bake again")
