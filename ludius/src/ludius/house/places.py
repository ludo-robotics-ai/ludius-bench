"""The places in a house, read out of the .blend once and written beside it.

This file is what keeps geometry out of the loop: the simulator reads room names
and anchor names from JSON and never opens a `.blend`. Which rooms a door
connects, and how long it takes to walk between them, arrive with `move` —
nothing in this slice walks.

An **anchor** is a named spot a body can be put. Named, because an episode has to
be able to write one down and a coordinate in a scenario file is neither readable
nor checkable; measured at bake time, because the check that it is clear of the
furniture wants the geometry and the loop does not have it.
"""

from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ludius.spots import ANCHOR_NAME

# Bumped when the shape of `places.json` changes. A baked house keeps its key —
# the key is the spec, not the file format — so an old file sits at the right
# path and would otherwise fail as an unreadable pydantic error rather than as
# "your house predates this code, bake it again". Four: anchors measured for a
# 0.22 m body (`body.BODY_R_M`) — more floor spots clear it, at the same
# `ANCHOR_GAP_M` spacing (`bake/anchors.py`) as schema three.
PLACES_SCHEMA = 4

# What an anchor can be. `floor` is somewhere to stand, `seat` somewhere to
# sit, `surface` the top of a piece of furniture — where a thing rests, and what
# a search has to be able to see. `container` arrives with whatever first needs
# an inside.
AnchorKind = Literal["floor", "seat", "surface"]


class Anchor(BaseModel):
    """One named spot in a room, and how much room there is around it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    # `<kind>-<n>`. Mechanical rather than descriptive: a name like
    # `by-the-window` is a judgement, and the bake has no business making one.
    #
    # What the number orders depends on the kind, and only `floor` orders by
    # anything useful. **`seat-0` is not the best seat** — seats are numbered in
    # the order their furniture is scanned, which is by object name. Nothing
    # ranks them, so nothing should be built on the number meaning quality.
    name: str = Field(pattern=ANCHOR_NAME.pattern)
    kind: AnchorKind
    at: tuple[float, float, float]
    # Which way a body on this anchor faces, as a unit x-y direction. A seat
    # decides its sitter's orientation — you do not sit sideways on a sofa — so
    # a seat carries one, measured off its own backrest at bake time. A floor
    # spot does not: whoever stands there is turned by the scene (the robot at
    # what it faces, a person at the robot).
    facing: tuple[float, float] | None = None
    # The Blender object this is a seat on, so the renderer can settle a body
    # against the actual cushion rather than a remembered height. Bake-time
    # knowledge: only the bake knows which mesh produced the anchor.
    source: str | None = None
    # How open the spot is, and what that means depends on the kind. For a
    # floor spot: distance to the nearest wall or piece of furniture, measured
    # along the body's axis, capped well above the body's radius so that this
    # orders the anchors rather than saturating. For a surface spot: distance
    # to the top's own edge, because what crowds a resting place is running
    # out of surface; a spot the bake moved clear of a piece standing on its
    # top keeps the one it was named by, so the names keep their order. A
    # seat's is 0.0 — you are sitting on the obstacle.
    clear_m: float = Field(ge=0)

    @model_validator(mode="after")
    def _each_kind_carries_exactly_its_fields(self) -> Anchor:
        """`facing` and `source` for a seat, `source` alone for a surface,
        neither for a floor spot.

        A seat without them cannot seat anybody; a surface without its furniture
        cannot be settled against; a floor spot with either would claim
        something nothing ever reads.
        """
        has = (self.facing is not None, self.source is not None)
        wants = {"seat": (True, True), "surface": (False, True), "floor": (False, False)}
        if has != wants[self.kind]:
            if self.kind == "seat":
                raise ValueError(f"{self.name} is a seat and needs both facing and source")
            if self.kind == "surface":
                raise ValueError(f"{self.name} is a surface and needs source and no facing")
            raise ValueError(f"{self.name} is a floor spot and carries another kind's fields")
        if self.facing is not None and not math.isclose(
            math.hypot(*self.facing), 1.0, abs_tol=1e-3
        ):
            # Everything downstream treats it as a unit direction without
            # renormalising, so a hand-written places file with (0, -2) in it
            # would come out as a silently doubled aim deep inside the pose
            # code rather than an error here.
            raise ValueError(
                f"{self.name}: facing {self.facing} is not a unit direction "
                f"(length {math.hypot(*self.facing):.4f})"
            )
        return self


class Room(BaseModel):
    """One room, and the places in it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    floor_area_m2: float = Field(gt=0)
    # Ordered: within a kind, by how open the spot is. Checked below rather than
    # left to whoever wrote the file — `stand` reads the first one, and a comment
    # saying they are sorted is not the same as their being sorted.
    anchors: tuple[Anchor, ...] = ()

    @model_validator(mode="after")
    def _anchors_are_ordered_and_numbered(self) -> Room:
        for kind in ("floor", "seat", "surface"):
            same = [a for a in self.anchors if a.kind == kind]
            expected = [f"{kind}-{i}" for i in range(len(same))]
            if [a.name for a in same] != expected:
                raise ValueError(
                    f"{self.name}: {kind} anchors are named {[a.name for a in same]}, "
                    f"expected {expected} — a name is how an episode points at a spot, "
                    "so it has to mean the same thing on every machine"
                )
            # Vacuous for seats, on purpose: their `clear_m` is 0.0 — you are
            # sitting on the obstacle — so every list of them is trivially
            # sorted. The numbering check above is the one that binds there.
            clearances = [a.clear_m for a in same]
            if clearances != sorted(clearances, reverse=True):
                raise ValueError(
                    f"{self.name}: {kind} anchors are not ordered by clearance "
                    f"({clearances}) — `stand` takes the first, so out of order it "
                    "quietly returns somewhere that is not the most open spot"
                )
        return self

    def anchor(self, name: str) -> Anchor:
        for a in self.anchors:
            if a.name == name:
                return a
        raise KeyError(f"no anchor {name!r} in {self.name}; have {[a.name for a in self.anchors]}")

    def of_kind(self, kind: AnchorKind) -> tuple[Anchor, ...]:
        return tuple(a for a in self.anchors if a.kind == kind)

    @property
    def stand(self) -> tuple[float, float, float]:
        """The most open place to stand.

        Derived rather than stored, so there is one source for where a body can
        go. It used to be its own measurement, taken from the floor polygon
        alone — which put it 8.8 cm from the furniture in the living room of the
        shipped house, with the robot standing in a sofa in every frame.
        """
        floors = self.of_kind("floor")
        if not floors:
            raise KeyError(f"{self.name} has nowhere to stand: no floor anchor")
        # First is most open, and that is enforced above rather than assumed.
        return floors[0].at


class Places(BaseModel):
    """Every room in one baked house."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: int = Field(default=PLACES_SCHEMA)
    house_key: str
    rooms: tuple[Room, ...]

    def room(self, name: str) -> Room:
        for r in self.rooms:
            if r.name == name:
                return r
        raise KeyError(f"no room {name!r} in house {self.house_key}; have {self.names()}")

    def names(self) -> tuple[str, ...]:
        return tuple(r.name for r in self.rooms)
