"""The one-sentence appearance of things, as the published files hold it."""

from __future__ import annotations

import json

import pytest

from ludius.house.objects import FurnitureCard, Objects
from ludius.things.looks import (
    LOOKS_MODEL,
    LOOKS_PROMPT_V,
    KindLook,
    KindLooks,
    load_kind_looks,
)

# -- where the sentences live ----------------------------------------------------


def test_a_card_carries_its_sentence_and_the_file_its_provenance() -> None:
    objects = Objects(
        house_key="k",
        looks_model=LOOKS_MODEL,
        looks_prompt=LOOKS_PROMPT_V,
        cards=(
            FurnitureCard(
                id="SofaFactory(1).spawn_asset(1)",
                kind="sofa",
                room="living-room",
                box_lo=(0, 0, 0),
                box_hi=(1, 1, 1),
                against_wall=False,
                looks="A low grey fabric sofa.",
            ),
        ),
    )
    back = Objects.model_validate_json(objects.model_dump_json())
    assert back.cards[0].looks == "A low grey fabric sofa."
    assert back.looks_model == LOOKS_MODEL and back.looks_prompt == LOOKS_PROMPT_V


def test_an_empty_sentence_cannot_be_persisted_either() -> None:
    # The models refuse one at rest, so a hand-edited file cannot hold one.
    with pytest.raises(ValueError):
        KindLook(label="cup", looks="")
    with pytest.raises(ValueError):
        FurnitureCard(
            id="SofaFactory(1).spawn_asset(1)",
            kind="sofa",
            room="living-room",
            box_lo=(0, 0, 0),
            box_hi=(1, 1, 1),
            against_wall=False,
            looks="",
        )


def test_kind_looks_round_trips_and_a_stale_file_says_how_to_replace_it(tmp_path) -> None:
    looks = KindLooks(
        looks_model=LOOKS_MODEL,
        looks_prompt=LOOKS_PROMPT_V,
        kinds={
            "cup": KindLook(label="cup", looks="A plain white ceramic cup."),
            "pan": KindLook(label="frying pan", looks="A black frying pan."),
        },
    )
    p = tmp_path / "thing_looks.json"
    p.write_text(looks.model_dump_json())
    assert load_kind_looks(p) == looks

    raw = looks.model_dump(mode="json")
    # A schema-one file: sentences, no names. It fails as stale, with the
    # fetch in the message, not as a pile of field errors.
    raw["schema_version"] = 1
    raw["kinds"] = {kind: look["looks"] for kind, look in raw["kinds"].items()}
    p.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match=r"tools/fetch\.py week"):
        load_kind_looks(p)


@pytest.mark.parametrize("label", ["catalogue_fpkecbmhmmhjfmaf", "coke_can", "Towel", "cup 2", ""])
def test_a_label_is_words_a_resident_says_never_an_id(label) -> None:
    # The matcher lists a thing under this label beside decor cards named
    # `towel` and `bottle`; an id there is the bug that sent every white towel
    # to the decor.
    with pytest.raises(ValueError):
        KindLook(label=label, looks="A folded white towel.")
    assert KindLook(label="wine bottle", looks="x").label == "wine bottle"
    assert KindLook(label="t-shirt", looks="x").label == "t-shirt"
