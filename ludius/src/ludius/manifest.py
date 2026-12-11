"""A manifest per published prefix: what the bytes are, and what made them.

Written by whoever publishes a prefix (the house bake for a house, the
publish tool for the objects and a scenario), checked by whoever fetches
one, and read by the loader that wants to know whether the code that made an
artifact is the code that runs. One shape for every kind: a digest per file,
the commit of the code that made it, and the digests it depends on.
"""

from __future__ import annotations

import hashlib
import subprocess
from collections.abc import Iterable
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from ludius.component import COMPONENT

MANIFEST = "manifest.json"
Kind = Literal["assets", "house", "objects", "scenario", "memory"]


class Manifest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal[1] = 1
    kind: Kind
    # Relative posix path to sha256, for every file the prefix publishes.
    files: dict[str, str] = Field(min_length=1)
    # The commit of the code that made the bytes.
    made_by: str = Field(min_length=1)
    # What the bytes depend on, by name: a house's `measuring` code digest, a
    # scenario's `house` key, `blend` digest and `materials` digest, a memory's
    # `scenario` manifest digest.
    depends_on: dict[str, str] = {}


def sha256_of(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def code_commit() -> str:
    """The checkout's HEAD, which is what made whatever is being published."""
    shown = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=COMPONENT, capture_output=True, text=True
    )
    if shown.returncode != 0:
        raise RuntimeError(
            f"git rev-parse HEAD failed in {COMPONENT} (exit {shown.returncode}): "
            f"{shown.stderr.strip()}; a manifest names the commit that made its bytes"
        )
    return shown.stdout.strip()


def write_manifest(
    folder: Path, kind: Kind, files: Iterable[str], *, made_by: str, depends_on: dict[str, str]
) -> Manifest:
    """Digest `files` (relative to `folder`) and write `manifest.json` beside them."""
    manifest = Manifest(
        kind=kind,
        files={name: sha256_of(folder / name) for name in sorted(files)},
        made_by=made_by,
        depends_on=depends_on,
    )
    (folder / MANIFEST).write_text(manifest.model_dump_json(indent=2) + "\n")
    return manifest


def read_manifest(folder: Path) -> Manifest:
    return Manifest.model_validate_json((folder / MANIFEST).read_text())


def check_manifest(folder: Path) -> Manifest:
    """Every file the manifest names is here with the bytes it names, or a crash
    that lists what is not. Files beside them the manifest does not name are
    the machine's own (a bake's caches, a fetch's staging) and are not judged."""
    manifest = read_manifest(folder)
    wrong = []
    for name, digest in manifest.files.items():
        path = folder / name
        if not path.is_file():
            wrong.append(f"{name} is missing")
        elif sha256_of(path) != digest:
            wrong.append(f"{name} has other bytes than the manifest names")
    if wrong:
        raise ValueError(f"{folder / MANIFEST} does not describe {folder}: " + "; ".join(wrong))
    return manifest
