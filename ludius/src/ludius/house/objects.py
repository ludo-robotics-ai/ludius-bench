"""The furniture cards: every fixed piece, as something a sentence can name.

Baked out of the `.blend` — the house is ground truth, and a list invented
beside the picture disagrees with the picture — and read by the matcher and
the commands, which never open one. `looks` arrives with the published house:
the geometry bake writes the card without it, and a card without its sentence
already answers where a piece is, how big it is, and what stands near it.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, model_validator

# Bumped when the shape of `objects.json` changes; same contract as
# PLACES_SCHEMA and NAV_SCHEMA.
OBJECTS_SCHEMA = 2
CARD_SIGHT_SAMPLE_COUNT = 6


class FurnitureCard(BaseModel):
    """One fixed piece: its box, its human word, its room, and its relations."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    # The object's name in the `.blend`, e.g. `SofaFactory(63…).spawn_asset(93…)`
    # — ugly and stable, and already what anchors carry in `source`.
    id: str
    # A human word from the bake's closed factory table. Never the factory name:
    # the matcher compares words, and `TVStandFactory` is not a word anybody says.
    kind: str = Field(min_length=1)
    room: str
    box_lo: tuple[float, float, float]
    box_hi: tuple[float, float, float]
    against_wall: bool
    # Ids of pieces within `BESIDE_M` (`bake/cards.py`) in the same room,
    # sorted. Stored rather than recomputed because the reader has no geometry
    # and should not grow any.
    besides: tuple[str, ...] = ()
    # One sentence of appearance, from a model shown a bake-time thumbnail.
    # None on a card the geometry bake wrote, which has no key and needs none.
    # Never empty: the pipeline crashes on an empty sentence, so a file cannot
    # hold one either.
    looks: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def _the_box_holds_together(self) -> FurnitureCard:
        if any(lo > hi for lo, hi in zip(self.box_lo, self.box_hi, strict=True)):
            raise ValueError(f"{self.id}: box {self.box_lo}..{self.box_hi} is inside out")
        return self

    @property
    def size_m(self) -> tuple[float, float]:
        """Widest horizontal extent, and height — what the sight test needs."""
        dx = self.box_hi[0] - self.box_lo[0]
        dy = self.box_hi[1] - self.box_lo[1]
        return round(max(dx, dy), 4), round(self.box_hi[2] - self.box_lo[2], 4)

    @property
    def at(self) -> tuple[float, float, float]:
        return tuple(
            round((lo + hi) / 2, 4) for lo, hi in zip(self.box_lo, self.box_hi, strict=True)
        )


def card_sight_samples(card: FurnitureCard) -> tuple[tuple[float, float, float], ...]:
    """The fixed rays whose clear subset is persisted in the navigation bake."""
    (x0, y0, z0), (x1, y1, z1) = card.box_lo, card.box_hi
    cx, cy, cz = (x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2
    zt = z0 + 0.9 * (z1 - z0)
    inx, iny = 0.2 * (x1 - x0), 0.2 * (y1 - y0)
    return (
        (cx, cy, cz),
        (cx, cy, zt),
        (x0 + inx, y0 + iny, zt),
        (x1 - inx, y0 + iny, zt),
        (x0 + inx, y1 - iny, zt),
        (x1 - inx, y1 - iny, zt),
    )


class Objects(BaseModel):
    """Everything `objects.json` holds: the cards of one baked house."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: int = Field(default=OBJECTS_SCHEMA)
    house_key: str
    # Which model worded the cards' looks, and with which prompt version; None
    # when no card carries a sentence. Provenance, for the reason the render
    # settings are in the run identity: two catalogues worded differently are
    # not the same catalogue.
    looks_model: str | None = None
    looks_prompt: int | None = None
    cards: tuple[FurnitureCard, ...]

    @model_validator(mode="after")
    def _looks_travel_with_their_provenance(self) -> Objects:
        """A sentence with no model behind it, or a model with no sentences,
        is a provenance hole: nobody can say what worded the catalogue, which
        is the thing the two fields exist to say."""
        worded = any(c.looks is not None for c in self.cards)
        if (self.looks_model is None) != (self.looks_prompt is None):
            raise ValueError("looks_model and looks_prompt must be both set or both unset")
        stamped = self.looks_model is not None
        if worded != stamped:
            raise ValueError(
                "looks provenance is torn: "
                + (
                    "cards carry sentences but looks_model/looks_prompt are unset"
                    if worded
                    else "looks_model/looks_prompt are set and no card carries a sentence"
                )
            )
        return self

    @model_validator(mode="after")
    def _one_card_per_id(self) -> Objects:
        """A duplicate id would silently corrupt `beside`'s per-id dict and let
        `card()` answer with whichever came first — the same failure a duplicate
        room name is a bake-breaking error for."""
        ids = [c.id for c in self.cards]
        if len(set(ids)) != len(ids):
            twice = sorted({i for i in ids if ids.count(i) > 1})
            raise ValueError(f"duplicate card id(s): {twice}")
        return self

    @model_validator(mode="after")
    def _besides_never_dangles_and_cuts_both_ways(self) -> Objects:
        """A hand-edited or half-written file could name a card that is not
        there, or a nearness only one side knows about; both read as a matcher
        that sometimes finds a relation and sometimes does not, so both are
        refused at load."""
        ids = {c.id for c in self.cards}
        by_id = {c.id: c for c in self.cards}
        for c in self.cards:
            for other in c.besides:
                if other == c.id:
                    raise ValueError(f"{c.id} names itself beside it")
                if other not in ids:
                    raise ValueError(f"{c.id} names {other!r} beside it and no card has it")
                if c.id not in by_id[other].besides:
                    raise ValueError(f"{c.id} is beside {other}, but {other} is not beside it")
        return self

    def card(self, id_: str) -> FurnitureCard:
        for c in self.cards:
            if c.id == id_:
                return c
        raise KeyError(f"no card {id_!r} in house {self.house_key}")
