"""The house as something to walk and to see across, baked into `nav.json`.

Four artifacts, one file: the **walk grid** (which 25 cm cells a body fits
in), the **edges** (which pairs of floor anchors can be walked between in a
straight line), the **sight table** (from every floor anchor, which anchors
and furniture cards a real mesh ray reaches — measured once in `bake/sight.py`
against the renderer's own geometry, looked up here), and the **patrol
cover** (the floor anchors a search visits, chosen so every place a thing
can be is seen from at least one of them).

Everything in this module is pure: the bake rasterises and ray-casts the
`.blend` once, in `bake/`, and from then on walking and seeing are
questions about this file. Sight used to be a height-field march and is a
baked table now: straight-down height sampling is blind to vertical faces,
so a wall the render plainly drew read as thin air — NAV_SCHEMA's own note
carries the numbers.
"""

from __future__ import annotations

import math
from functools import lru_cache

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ludius.house.objects import CARD_SIGHT_SAMPLE_COUNT
from ludius.spots import SPOT_NAME

# Bumped when the shape of `nav.json` changes; same contract as PLACES_SCHEMA.
# Three: sight stopped being a height-field guess and became a baked table of
# real mesh rays. The heights grid measured cells with straight-down rays,
# which are parallel to a wall's faces and so never hit one — 1541 of the
# fullhouse's 2460 unwalkable cells carried height 0.0, and a search declared
# a person identifiable through a floor-to-ceiling wall. `remeasure_because`
# only reads schema versions, so the version is what makes every machine
# re-measure.
# Four measures sight with every leaf at the canonical fully-open rotation
# recorded in doors.json, rather than the generated partially-open pose. Five
# retains the clear furniture-card samples so closing a door can update the
# same six-ray visibility criterion without guessing from a box centroid. Six
# is the body at 0.22 m (`BODY_R_M`): the walk grid clears a narrower cylinder,
# so cells and edges a 0.25 m body could not use are in the graph.
# Seven: a walk edge is the segment's, whichever end is named first. Six
# walked the grid from the alphabetically first spot, and a segment through a
# cell corner visits different cells in the two directions — so renaming a
# spot (the entrance partition, the pen prune) could take an edge away.
NAV_SCHEMA = 7


# How far apart two floor anchors can be and still get a straight-line edge.
# Anchors inside a room are at most a metre apart in practice (the bake spaces
# them at half a metre and rooms are convex enough); across a doorway the
# nearest pair also has a wall's thickness between them. Chosen, not derived —
# the connectivity check (`bake/nav.py`) is what catches a house where it is
# too short.
EDGE_WITHIN_M = 1.5


class NavGrid(BaseModel):
    """The house rasterised: where a body fits.

    `walk` is one string of '0'/'1' per row (y index), one character per column
    (x index). Cell (ix, iy) spans x0 + ix*step .. x0 + (ix+1)*step, and a
    point is in the cell that floors to its indices. Sight is not in here: it
    is a baked table on `Nav`, measured with real mesh rays.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    x0: float
    y0: float
    step: float = Field(gt=0)
    nx: int = Field(gt=0)
    ny: int = Field(gt=0)
    walk: tuple[str, ...]

    @model_validator(mode="after")
    def _rows_match_the_declared_shape(self) -> NavGrid:
        if len(self.walk) != self.ny or any(len(row) != self.nx for row in self.walk):
            raise ValueError(
                f"walk is {len(self.walk)} row(s) of {[len(r) for r in self.walk]}, "
                f"declared {self.ny} x {self.nx}"
            )
        bad = set("".join(self.walk)) - {"0", "1"}
        if bad:
            raise ValueError(f"walk rows may only hold 0 and 1, found {sorted(bad)}")
        return self

    def cell(self, x: float, y: float) -> tuple[int, int] | None:
        ix = math.floor((x - self.x0) / self.step)
        iy = math.floor((y - self.y0) / self.step)
        if 0 <= ix < self.nx and 0 <= iy < self.ny:
            return ix, iy
        return None

    def walkable(self, x: float, y: float) -> bool:
        at = self.cell(x, y)
        return at is not None and self.walk[at[1]][at[0]] == "1"


def _crossings(grid: NavGrid, a: tuple[float, float], b: tuple[float, float]):
    """Every cell the segment a->b passes through, with the parameter span
    [t_in, t_out] it spends there. Amanatides-Woo, so a cell clipped only at
    its corner is still visited — sampling would hop it.
    """
    ax, ay = a
    bx, by = b
    start = grid.cell(ax, ay)
    if start is None:
        raise ValueError(f"({ax}, {ay}) is off the grid")
    ix, iy = start
    dx, dy = bx - ax, by - ay
    length = math.hypot(dx, dy)
    if length == 0.0:
        yield ix, iy, 0.0, 1.0
        return
    step_x = 1 if dx > 0 else -1
    step_y = 1 if dy > 0 else -1
    # Parameter t at which the ray crosses the next cell border on each axis.
    if dx != 0.0:
        next_x = grid.x0 + (ix + (1 if dx > 0 else 0)) * grid.step
        t_max_x = (next_x - ax) / dx
        t_dx = grid.step / abs(dx)
    else:
        t_max_x, t_dx = math.inf, math.inf
    if dy != 0.0:
        next_y = grid.y0 + (iy + (1 if dy > 0 else 0)) * grid.step
        t_max_y = (next_y - ay) / dy
        t_dy = grid.step / abs(dy)
    else:
        t_max_y, t_dy = math.inf, math.inf

    t = 0.0
    while t < 1.0:
        t_next = min(t_max_x, t_max_y, 1.0)
        yield ix, iy, t, t_next
        if t_next >= 1.0:
            return
        if t_max_x <= t_max_y:
            ix += step_x
            t_max_x += t_dx
        else:
            iy += step_y
            t_max_y += t_dy
        if not (0 <= ix < grid.nx and 0 <= iy < grid.ny):
            return
        t = t_next


class Edge(BaseModel):
    """Two spots a straight walk joins, and how far apart they are."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    a: str = Field(pattern=SPOT_NAME.pattern)
    b: str = Field(pattern=SPOT_NAME.pattern)
    d_m: float = Field(gt=0)

    @model_validator(mode="after")
    def _one_writing_per_pair(self) -> Edge:
        if not self.a < self.b:
            raise ValueError(f"({self.a}, {self.b}) is not in order — an edge is written once")
        return self


def walk_edges(
    grid: NavGrid,
    spots: dict[str, tuple[float, float, float]],
    within_m: float = EDGE_WITHIN_M,
) -> tuple[Edge, ...]:
    """Every pair of spots close enough whose straight line stays walkable."""
    edges: list[Edge] = []
    names = sorted(spots)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            ax, ay, _ = spots[a]
            bx, by, _ = spots[b]
            d = math.hypot(bx - ax, by - ay)
            if d == 0.0 or d > within_m:
                continue
            # Walked from the lower point whichever spot is named first: the
            # traversal breaks a corner tie one way, so the cells a segment
            # visits depend on its direction, and an edge is a fact about the
            # segment and not about the names.
            start, end = sorted(((ax, ay), (bx, by)))
            if all(grid.walk[iy][ix] == "1" for ix, iy, _t0, _t1 in _crossings(grid, start, end)):
                edges.append(Edge(a=a, b=b, d_m=round(d, 4)))
    return tuple(edges)


def walk_components(
    spots: dict[str, tuple[float, float, float]], edges: tuple[Edge, ...]
) -> list[set[str]]:
    """The walk graph's connected pieces, largest first, ties by sorted names.

    A furnished house has pockets — the strip of floor a sofa pens against a
    wall — and the bake drops their anchors rather than failing on them. The
    caller decides what a piece means; this only says where the pieces are.
    """
    parent = {name: name for name in spots}

    def find(n: str) -> str:
        while parent[n] != n:
            parent[n] = parent[parent[n]]
            n = parent[n]
        return n

    for e in edges:
        parent[find(e.a)] = find(e.b)
    grouped: dict[str, set[str]] = {}
    for name in spots:
        grouped.setdefault(find(name), set()).add(name)
    return sorted(grouped.values(), key=lambda c: (-len(c), sorted(c)))


def patrol_cover(
    stand: dict[str, tuple[float, float, float]],
    targets: dict[str, tuple[float, float, float]],
    sees: dict[str, frozenset[str] | set[str]],
    sight_m: float,
) -> tuple[str, ...]:
    """The floor spots a search patrols: every target seen from at least one.

    `sees` is the baked sight table — which targets each stand spot has a real
    clear line to; the radius is applied here on top, because the cover's
    guarantee is priced at a cup and a clear line to the far wall is not a
    promise to identify anything there. Greedy — whichever spot sees the most
    still-unseen targets, repeatedly — so a small cover, not a provably
    smallest one. Ties break on the spot's name, which is what makes the
    answer the same on every machine. A target no spot can see raises: a
    corner where nothing can ever be found has to fail the bake, not the
    search that was sent there.
    """
    reach: dict[str, set[str]] = {}
    for name, (x, y, _z) in stand.items():
        reach[name] = {
            t
            for t in sees[name]
            if t in targets and math.hypot(targets[t][0] - x, targets[t][1] - y) <= sight_m
        }

    unseen = set(targets)
    seeable = set().union(*reach.values()) if reach else set()
    if unseen - seeable:
        raise ValueError(
            f"no patrol spot can see {sorted(unseen - seeable)} — within {sight_m} m and a "
            "clear line. A thing there could never be found, so the bake fails instead."
        )

    cover: list[str] = []
    while unseen:
        best = max(sorted(reach), key=lambda n: len(reach[n] & unseen))
        cover.append(best)
        unseen -= reach[best]
        del reach[best]
    return tuple(cover)


def pack_sights(sees: dict[str, set[str]], targets: tuple[str, ...]) -> dict[str, str]:
    """One hex mask per stand spot, bit i for `targets[i]` — what `nav.json` stores.

    A name a mask claims to see but the column order does not know is a bake
    bug, and it dies here rather than as a lookup that quietly answers False.
    """
    column = {name: i for i, name in enumerate(targets)}
    packed: dict[str, str] = {}
    for spot, seen in sees.items():
        row = 0
        for name in seen:
            row |= 1 << column[name]
        packed[spot] = format(row, "x")
    return packed


class Nav(BaseModel):
    """Everything `nav.json` holds. Spot positions live in `places.json` —
    writing them twice is how the two files drift apart."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: int = Field(default=NAV_SCHEMA)
    house_key: str
    sight_m: float = Field(gt=0)
    eye_m: float = Field(gt=0)
    grid: NavGrid
    edges: tuple[Edge, ...]
    cover: tuple[str, ...]
    # The sight table: for each floor spot, a hex mask over `sight_targets` —
    # bit i set when an eye standing there has a real, mesh-measured clear
    # line to target i. The columns are every anchor (room-qualified) and
    # every furniture card id, which is every place anything the world tracks
    # can be: things rest on surface spots, people stand and sit on floor and
    # seat spots, furniture is its card. Rays at bake, lookups at run.
    sight_targets: tuple[str, ...]
    sights: dict[str, str]
    card_sight_targets: tuple[str, ...]
    card_sight_samples: dict[str, str]

    @model_validator(mode="after")
    def _the_table_reads_back(self) -> Nav:
        """A corrupted table fails here, not at the first question mid-run —
        `NavGrid` checks its row shapes for the same reason."""
        width = len(self.sight_targets)
        if len(set(self.sight_targets)) != width:
            doubled = sorted(
                {name for name in self.sight_targets if self.sight_targets.count(name) > 1}
            )
            raise ValueError(
                f"sight targets name {doubled[:4]} twice — two columns with one name "
                "collapse onto one bit and answer plausibly for the wrong reason"
            )
        for spot, packed in self.sights.items():
            try:
                row = int(packed, 16)
            except ValueError:
                raise ValueError(f"{spot}'s sight row is not hex: {packed[:16]!r}") from None
            if row >> width:
                raise ValueError(f"{spot}'s sight row has bits beyond the {width} targets")
        rowless = [spot for spot in self.cover if spot not in self.sights]
        if rowless:
            raise ValueError(f"cover spots with no sight row: {rowless[:4]}")
        if len(set(self.card_sight_targets)) != len(self.card_sight_targets):
            raise ValueError("card sight targets must be unique")
        unknown_cards = set(self.card_sight_targets) - set(self.sight_targets)
        if unknown_cards:
            raise ValueError(
                f"card sight targets are absent from the sight table: {sorted(unknown_cards)[:4]}"
            )
        if not self.card_sight_targets:
            if self.card_sight_samples:
                raise ValueError("card sight samples need card sight targets")
            return self
        if set(self.card_sight_samples) != set(self.sights):
            raise ValueError("card sight sample rows must match sight rows")
        columns = _columns_of(self.sight_targets)
        sample_width = CARD_SIGHT_SAMPLE_COUNT * len(self.card_sight_targets)
        for spot, packed in self.card_sight_samples.items():
            try:
                samples = int(packed, 16)
            except ValueError:
                raise ValueError(
                    f"{spot}'s card sight samples are not hex: {packed[:16]!r}"
                ) from None
            if samples >> sample_width:
                raise ValueError("card sight sample row has bits beyond its targets")
            visible = int(self.sights[spot], 16)
            for i, target in enumerate(self.card_sight_targets):
                mask = (1 << CARD_SIGHT_SAMPLE_COUNT) - 1
                if bool(samples >> (CARD_SIGHT_SAMPLE_COUNT * i) & mask) != bool(
                    visible >> columns[target] & 1
                ):
                    raise ValueError("card sight samples disagree with the sight table")
        return self

    def sees(self, spot: str, target: str) -> bool:
        """Whether an eye on `spot` sees `target`. A baked fact, not a guess.

        Unknown names crash: a spot with no row or a target with no column is
        a scene naming something the bake never measured, and answering False
        would read as "hidden" when the truth is "asked about nothing". The
        decode caches live outside the model, keyed on the field values —
        Nav is frozen and compares by value, and a private cache would make
        two identical navs unequal once one had answered a question.
        """
        column = _columns_of(self.sight_targets).get(target)
        if column is None:
            raise KeyError(
                f"{target!r} is not a sight target; the bake measured "
                f"{len(self.sight_targets)} of them"
            )
        packed = self.sights.get(spot)
        if packed is None:
            raise KeyError(f"{spot!r} has no sight row; the bake stood on {len(self.sights)} spots")
        return bool(_row_bits(packed) >> column & 1)

    def card_samples(self, spot: str, target: str) -> int:
        try:
            column = _columns_of(self.card_sight_targets)[target]
            packed = self.card_sight_samples[spot]
        except KeyError:
            raise KeyError(f"no baked card sight samples for {spot!r} to {target!r}") from None
        mask = (1 << CARD_SIGHT_SAMPLE_COUNT) - 1
        return _row_bits(packed) >> (CARD_SIGHT_SAMPLE_COUNT * column) & mask


@lru_cache(maxsize=8)
def _columns_of(targets: tuple[str, ...]) -> dict[str, int]:
    """Target name -> bit index, once per distinct column order (a process
    holds one or two houses; strings cache their own hashes, so hashing the
    tuple again per call is cheap)."""
    return {name: i for i, name in enumerate(targets)}


@lru_cache(maxsize=4096)
def _row_bits(packed: str) -> int:
    return int(packed, 16)


def pack_card_sight_samples(
    rows: dict[str, dict[str, int]], targets: tuple[str, ...]
) -> dict[str, str]:
    packed = {}
    target_set = set(targets)
    for spot, samples in rows.items():
        unknown = set(samples) - target_set
        if unknown:
            raise ValueError(f"unknown card sight sample targets: {sorted(unknown)[:4]}")
        bits = 0
        for i, target in enumerate(targets):
            mask = samples.get(target, 0)
            if type(mask) is not int or not 0 <= mask < 1 << CARD_SIGHT_SAMPLE_COUNT:
                raise ValueError("each card sight sample mask must be a six-bit integer")
            bits |= mask << (CARD_SIGHT_SAMPLE_COUNT * i)
        packed[spot] = format(bits, "x")
    return packed
