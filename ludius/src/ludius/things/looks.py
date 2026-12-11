"""What a thing looks like, as one sentence a matcher can compare words with.

The sentences are baked into the published assets: the furniture cards' in a
house's `objects.json`, the pickable kinds' in `thing_looks.json` beside the
grasp objects. This module reads them.

Why a sentence is baked at all: a factory name and a coordinate share no word
with "the blue mug". The card carries what a picture would have told you, read
once, offline, by a model looking at a thumbnail — never at the robot's own
panorama, which is the picture the benchmark is measuring the robot on.
"""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

# The model that worded the published looks, and the prompt version beside
# every sentence it wrote. Both are provenance: two files worded by different
# models or prompts are not the same catalogue, the same way two runs rendered
# at different resolutions never share a results table.
LOOKS_MODEL = "gpt-5.6-sol"
LOOKS_PROMPT_V = 1

# Schema two names each kind as well as describing it. A published kind's id is
# whatever its publisher chose, and one publisher chose `catalogue_<hash>`: the
# matcher showed that id as the thing's kind beside decor cards named `towel`
# and `bottle`, and a robot asking for the white towel was handed the decor.
KIND_LOOKS_SCHEMA = 2

# What a resident calls the thing, in plain words: `towel`, `wine bottle`,
# `measuring tape`. Lowercase letters with single spaces or hyphens, so an id —
# `catalogue_fpkecbmhmmhjfmaf`, `coke_can` — cannot pass for a name.
LABEL_PATTERN = r"^[a-z]+(?:[ -][a-z]+)*$"


class KindLook(BaseModel):
    """One kind as the matcher lists it: its name and its baked sentence.

    The label is stated by whoever publishes the kind, never read off the
    thumbnail: a vision model called the blue storage box a "rectangular
    block", and a name has to be the word a person in the house would use.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    label: str = Field(pattern=LABEL_PATTERN)
    # Never empty, for the reason FurnitureCard.looks is never empty.
    looks: str = Field(min_length=1)


class KindLooks(BaseModel):
    """The pickable kinds' names and sentences, one per kind.

    Per kind and not per thing: two identical mugs look identical, and what
    separates them is where they are, which comes from the scene at match time.
    Lives beside the grasp objects in scratch, because that is what the
    thumbnails are rendered from.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: int = Field(default=KIND_LOOKS_SCHEMA)
    looks_model: str
    looks_prompt: int
    kinds: dict[str, KindLook]


def load_kind_looks(path: Path) -> KindLooks:
    """Load `thing_looks.json`. Raises when the file predates this code.

    The version is read before the shape: a schema-one file fails as a stale
    file with the way out named, not as a wall of field errors.
    """
    raw = json.loads(path.read_text())
    version = raw.get("schema_version")
    if version != KIND_LOOKS_SCHEMA:
        raise ValueError(
            f"{path} is kind-looks schema {version}, this code reads {KIND_LOOKS_SCHEMA}. "
            "Delete it and install the week again with tools/fetch.py week; "
            "a fetch never replaces a file already in place."
        )
    return KindLooks.model_validate(raw)
