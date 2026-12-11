"""What identifies a house.

A few values, hashed. Two scenarios asking for the same values share one bake
and neither knows the other exists. Two generators make houses: Infinigen,
named by version, seed and variant; and the house editor, whose houses are
published by hand and named by collection, name and the bytes of the scene.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import typing
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

# Each name is a fixed argument list in `bake/generate.py`. Adding one is
# adding an entry there; the name alone is what a scenario writes.
# The two variants derived from a twobed bake rather than generated: their
# doors carry authored angles, their added surfaces are assigned after the
# measure, and the bake puts a window on every exterior wall that fits one.
INTERACTION_VARIANTS = frozenset({"twobed-interaction-v1", "twobed-interaction-v2"})

Variant = Literal[
    "singleroom", "fullhouse", "twobed", "twobed-interaction-v1", "twobed-interaction-v2"
]


class HouseSpec(BaseModel):
    """The generator, the version, the seed and the variant. Nothing else."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    generator: Literal["infinigen-indoors"] = "infinigen-indoors"
    # X.Y.Z, plus whatever a real install reports after it — an editable or
    # setuptools_scm checkout says `1.19.0.dev3+g1a2b3c4`, and that genuinely is
    # a different generator from the release, so it has to be nameable here
    # rather than refused with advice this pattern would forbid taking.
    version: str = Field(pattern=r"^\d+\.\d+\.\d+([.\-+][0-9A-Za-z.\-+]*)?$")
    seed: int = Field(ge=0)
    variant: Variant

    @property
    def key(self) -> str:
        """Sixteen hex characters of the spec's content. The cache is keyed on it."""
        canonical = json.dumps(self.model_dump(mode="json"), sort_keys=True)
        return hashlib.sha256(canonical.encode()).hexdigest()[:16]

    @property
    def cli_flags(self) -> str:
        """This spec as the flags `house.bake` and `fetch_hub.py houses` both take.

        One writer, because the string appears in every "get this house" message
        and three hand-built copies would drift the moment a field renames.
        """
        return f"--seed {self.seed} --variant {self.variant} --version {self.version}"


class EditorHouseSpec(BaseModel):
    """A house the editor exported: which collection, which house, which bytes.

    The editor publishes `scene.blend` and `draft.json` under
    `lutopia/houses/<collection>/<name>/` on the data hub. Two files beside them
    describe the collection: `catalog.json` lists its houses with each scene's
    SHA-256 (where the value for this field comes from), and `manifest.json`
    records the hash of every published file (what the fetch checks the draft
    against). The scene hash is part of the identity because an editor house is
    re-exported by hand — the same name can hold different bytes on two days,
    and a bake measured on one must not be read against the other.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    # The value published houses and scenarios carry; a format name, kept as published.
    generator: Literal["lutopia-editor"] = "lutopia-editor"
    collection: str = Field(pattern=r"^[a-z0-9][a-z0-9-]*$")
    name: str = Field(pattern=r"^[a-z0-9][a-z0-9-]*$")
    scene_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @property
    def key(self) -> str:
        canonical = json.dumps(self.model_dump(mode="json"), sort_keys=True)
        return hashlib.sha256(canonical.encode()).hexdigest()[:16]

    @property
    def cli_flags(self) -> str:
        return f"--editor {self.collection}/{self.name} --scene-sha256 {self.scene_sha256}"


AnyHouseSpec = Annotated[HouseSpec | EditorHouseSpec, Field(discriminator="generator")]


def add_house_flags(ap: argparse.ArgumentParser) -> None:
    """The flags every house tool takes: one Infinigen set, one editor set.

    Registered in one place so `cli_flags` above and the parser cannot drift:
    the string a "get this house" message prints is exactly what this parses.
    """
    ap.add_argument("--seed", type=int, help="Infinigen: the generation seed")
    ap.add_argument(
        "--variant", choices=sorted(typing.get_args(Variant)), help="Infinigen: the variant"
    )
    ap.add_argument("--version", help="Infinigen: the version that generates the house")
    ap.add_argument("--editor", metavar="COLLECTION/NAME", help="editor: the published house")
    ap.add_argument("--scene-sha256", help="editor: the SHA-256 of its published scene.blend")


# Which flag a spec field arrived through, where the two differ: the editor's
# collection and name share one flag, and its hash flag is hyphenated.
_FLAG_OF_FIELD = {"collection": "editor", "name": "editor", "scene_sha256": "scene-sha256"}


def _one_sentence(wrong: ValidationError) -> str:
    """The first thing pydantic found, as the one line every tool here prints —
    not the multi-line report, which names the model and counts the errors —
    naming the flag to fix, not the field behind it."""
    first = wrong.errors()[0]
    field = first["loc"][0]
    return f"ERROR: --{_FLAG_OF_FIELD.get(field, field)} {first['input']!r}: {first['msg']}"


def house_from_args(args: argparse.Namespace) -> HouseSpec | EditorHouseSpec:
    """Exactly one complete set of flags, or a sentence saying which is missing."""
    infinigen = (args.seed, args.variant, args.version)
    editor = (args.editor, args.scene_sha256)
    if all(v is not None for v in editor) and all(v is None for v in infinigen):
        collection, sep, name = args.editor.partition("/")
        if not sep:
            sys.exit(f"ERROR: --editor wants COLLECTION/NAME, got {args.editor!r}")
        try:
            return EditorHouseSpec(collection=collection, name=name, scene_sha256=args.scene_sha256)
        except ValidationError as wrong:
            sys.exit(_one_sentence(wrong))
    if all(v is not None for v in infinigen) and all(v is None for v in editor):
        try:
            return HouseSpec(version=args.version, seed=args.seed, variant=args.variant)
        except ValidationError as wrong:
            sys.exit(_one_sentence(wrong))
    given_infinigen = any(v is not None for v in infinigen)
    given_editor = any(v is not None for v in editor)
    if given_infinigen and given_editor:
        sys.exit(
            "ERROR: --seed/--variant/--version name an Infinigen house and "
            "--editor/--scene-sha256 an editor house; give one set, not both"
        )
    if given_infinigen:
        names = ("--seed", "--variant", "--version")
        missing = [name for name, value in zip(names, infinigen, strict=True) if value is None]
        sys.exit(f"ERROR: an Infinigen house also needs {' and '.join(missing)}")
    if given_editor:
        names = ("--editor", "--scene-sha256")
        missing = [name for name, value in zip(names, editor, strict=True) if value is None]
        sys.exit(f"ERROR: an editor house also needs {' and '.join(missing)}")
    sys.exit(
        "ERROR: name the house with --seed, --variant and --version (Infinigen) "
        "or with --editor COLLECTION/NAME and --scene-sha256 (editor)"
    )
