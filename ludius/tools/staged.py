"""The staged layout, for `maintainer/stage.py`, which writes it, and `fetch.py week`, which reads it.

    assets/<version>/assets.tar.gz
    assets/<version>/manifest.json         {"files": ..., "contents": ...}
    weeks/<week>/<version>/scenario/<name>/...
    weeks/<week>/<version>/house.tar.gz    houses/<key>/..., for the machine scratch
    weeks/<week>/<version>/grasp.tar.gz    grasp/..., for the machine scratch
    weeks/<week>/<version>/manifest.json   {"assets": ..., "scenario": ..., "files": ...}

`files` maps every file of the version folder but `manifest.json` to its
entry, `{"sha256", "bytes"}`, by its path inside the folder. An assets
version's `contents` maps every file inside `assets.tar.gz` the same way, so
two releases' shared assets compare without their archives' bytes.
"""

from __future__ import annotations

import sys
import tarfile
from pathlib import Path, PurePosixPath

from ludius.manifest import sha256_of

ASSETS_ARCHIVE = "assets.tar.gz"
# Each week archive, and the one top-level folder of the scratch it fills.
WEEK_ARCHIVES = {"house.tar.gz": "houses", "grasp.tar.gz": "grasp", "props.tar.gz": "props"}
# Every week has these; `props` (people's props, such as the wheelchair
# `people/wheelchair.py` reads) only a week that casts one.
REQUIRED_ARCHIVES = frozenset({"house.tar.gz", "grasp.tar.gz"})


def files(root: Path) -> list[str]:
    """Every file under `root`, as sorted posix paths relative to it."""
    found = []
    for path in root.rglob("*"):
        if path.is_symlink() or not (path.is_file() or path.is_dir()):
            sys.exit(f"ERROR: {path} is not a plain file or folder")
        if path.is_file():
            found.append(path.relative_to(root).as_posix())
    return sorted(found)


def entry(path: Path) -> dict:
    return {"sha256": sha256_of(path), "bytes": path.stat().st_size}


def entries(root: Path) -> dict[str, dict]:
    return {name: entry(root / name) for name in files(root)}


def wrong(root: Path, listed: dict[str, dict]) -> list[str]:
    """What under `root` is not the file `listed` names, one sentence each."""
    problems = []
    for name, want in listed.items():
        path = root / safe(name)
        if not path.is_file():
            problems.append(f"{name} is missing")
        elif path.stat().st_size != want["bytes"]:
            problems.append(f"{name} is {path.stat().st_size} bytes, not {want['bytes']}")
        elif sha256_of(path) != want["sha256"]:
            problems.append(f"{name} has other bytes than sha256 {want['sha256']}")
    return problems


def differences(have: dict[str, dict], want: dict[str, dict], here: str, there: str) -> list[str]:
    """Each file on which two entry maps disagree, saying how."""
    return [
        f"{name} (only in {here})"
        if name not in want
        else f"{name} (only in {there})"
        if name not in have
        else f"{name} (other bytes)"
        for name in sorted(have.keys() | want.keys())
        if have.get(name) != want.get(name)
    ]


def safe(name: str) -> str:
    """A manifest path that stays inside the folder it is joined to."""
    path = PurePosixPath(name)
    if path.is_absolute() or not path.parts or ".." in path.parts:
        sys.exit(f"ERROR: {name!r} is not a path inside a version folder")
    return name


def unpack(archive: Path, into: Path) -> set[str]:
    """Extract `archive` into `into`; the names at its top level."""
    into.mkdir(parents=True)
    with tarfile.open(archive, "r:gz") as tar:
        tar.extractall(into, filter="data")
    return {path.name for path in into.iterdir()}


def version_key(version: str) -> tuple[int, ...]:
    """A version's numeric parts, in order: v10 > v9 > v4.2."""
    parts = tuple(int(part) for part in "".join(c if c.isdigit() else " " for c in version).split())
    if not parts:
        sys.exit(f"ERROR: version {version!r} has no numeric part to order it by")
    return parts
