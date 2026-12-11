"""The pickable kinds: reading what the object bake published.

The nineteen things a robot can pick up are baked offline — the pickable-objects
and holding-things notes record how — and published under
`<scratch>/grasp/objects/`, one `.blend` per kind plus one index per baker. This
module reads the indexes back: which kinds exist and how big each one is, which
is what the sight test needs and what a scene's things are validated against.
Nothing here opens a `.blend`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ludius.component import scratch_root

PersonHold = (
    tuple[Literal["fist"], float, float | None]
    | tuple[Literal["rim", "handle", "flat"]]
    | tuple[Literal["pinch"], float, float]
)


# One index per baker, because the bakers run in different environments and
# none can be asked to read-modify-write another's file.
INDEXES = ("authored.json", "infinigen.json", "downloaded.json", "hazards.json")


class ContainerInterior(BaseModel):
    """Measured open cavity, in the normalized asset's local coordinates."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    lower: tuple[float, float, float]
    upper: tuple[float, float, float]

    @model_validator(mode="after")
    def _positive_volume(self):
        if any(lo >= hi for lo, hi in zip(self.lower, self.upper, strict=True)):
            raise ValueError("container interior must have positive extent on every axis")
        return self

    @property
    def base(self) -> tuple[float, float, float]:
        return (
            (self.lower[0] + self.upper[0]) / 2,
            (self.lower[1] + self.upper[1]) / 2,
            self.lower[2],
        )

    def fits(self, thing) -> bool:
        size = tuple(hi - lo for lo, hi in zip(self.lower, self.upper, strict=True))
        return thing.width_m <= min(size[:2]) and thing.height_m <= size[2]


class ThingKind(BaseModel):
    """One pickable kind, as the sight test sees it: its extents."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    # The mesh's own x and y extents, before a spot turns it.
    footprint_m: tuple[float, float]
    height_m: float = Field(gt=0)
    person_hold: PersonHold | None = None
    container: ContainerInterior | None = None

    @model_validator(mode="after")
    def _positive_footprint(self):
        if min(self.footprint_m) <= 0:
            raise ValueError("a footprint must have positive extent on both axes")
        return self

    @property
    def width_m(self) -> float:
        """Widest horizontal extent — what the sight test needs."""
        return max(self.footprint_m)


def objects_dir(scratch: Path | None = None) -> Path:
    """Where the bake published: the indexes read here, and the `.blend` files
    the renderer appends. One resolution, so the two reads cannot disagree."""
    return scratch_root(scratch) / "grasp" / "objects"


def load_thing_kinds(scratch: Path | None = None) -> dict[str, ThingKind]:
    """Every published kind and its measured size, off the bake's own indexes.

    The dims in the index are measured off the mesh that shipped, not the
    spec the seed was searched for — the sight test has to match the picture.
    """
    published_dir = objects_dir(scratch)
    kinds: dict[str, ThingKind] = {}
    origin: dict[str, str] = {}
    found_any = False
    for index in INDEXES:
        path = published_dir / index
        if not path.is_file():
            continue
        found_any = True
        published = json.loads(path.read_text())
        if not isinstance(published, list) or not all(isinstance(e, dict) for e in published):
            raise ValueError(f"{index} is not a list of entries — a bad publish, not a bake")
        for entry in published:
            name = entry.get("name")
            dims = entry.get("dims")
            if (
                not name
                or not isinstance(dims, list)
                or len(dims) != 3
                or not all(
                    isinstance(d, int | float) and not isinstance(d, bool) and d > 0 for d in dims
                )
            ):
                raise ValueError(
                    f"{index} holds a malformed entry ({(name or '<unnamed>')!r}): "
                    "every one needs a name and three positive dims"
                )
            if name in kinds:
                # The bakers run blind to each other, and a re-run bake can
                # corrupt its own file: either way one kind with two entries
                # would silently take whichever reads last. The message says
                # which of the two shapes this is.
                first = origin[name]
                cause = (
                    f"twice in {index}"
                    if first == index
                    else f"by more than one baker ({first} and {index})"
                )
                raise ValueError(
                    f"{name!r} is published {cause} — a kind's dims cannot come from two entries"
                )
            origin[name] = index
            kinds[name] = ThingKind(
                footprint_m=(round(dims[0], 4), round(dims[1], 4)),
                height_m=round(dims[2], 4),
                person_hold=entry.get("person_hold"),
                container=entry.get("container"),
            )
    if not found_any:
        raise FileNotFoundError(
            f"no object indexes under {published_dir} — run the grasp bake and publish "
            "its output there first"
        )
    return kinds
