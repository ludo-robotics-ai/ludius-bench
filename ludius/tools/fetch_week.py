"""Install a staged week: what `fetch.py week` runs.

It reads the staged layout (`staged.py`) through a `backend.Backend`: the
newest version unless one is named, every file checked against the week's
manifest, the scenario into `scenarios/<name>`, `house.tar.gz` and
`grasp.tar.gz` (and `props.tar.gz`, for a week that casts a prop) into the
scratch, and the assets version the week names into the asset root, recorded
in its `VERSION`. It replaces nothing that differs from what it brings, and a
rerun over a complete install changes nothing.
"""

from __future__ import annotations

import filecmp
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import staged
from backend import Backend

from ludius import component
from ludius.house.store import HouseStore
from ludius.manifest import MANIFEST

# Inside the asset root: which assets version `week` installed there.
VERSION = "VERSION"


def newest(backend: Backend, week: str) -> str:
    # weeks/<week>/<version>/manifest.json, and not a deeper file of that name
    versions = {
        parts[2]
        for parts in (path.split("/") for path in backend.list(f"weeks/{week}/"))
        if len(parts) == 4 and parts[3] == MANIFEST
    }
    if not versions:
        sys.exit(f"ERROR: no version of week {week!r} is staged")
    return max(versions, key=staged.version_key)


def download(backend: Backend, folder: str, listed: dict[str, dict], into: Path) -> None:
    for name in listed:
        backend.get(f"{folder}/{staged.safe(name)}", into / name)
        problems = staged.wrong(into, {name: listed[name]})
        if problems:
            sys.exit(f"ERROR: {folder}: " + "; ".join(problems))


def installed_assets(root: Path) -> str | None:
    if (root / VERSION).is_file():
        return (root / VERSION).read_text().strip()
    if root.exists() and any(root.iterdir()):
        sys.exit(
            f"ERROR: {root} holds assets with no {VERSION}, so which version they are is "
            f"unknown. Delete what {root} holds (for a Docker volume, `docker compose down -v`) "
            "and fetch again."
        )
    return None


def scenario_differences(source: Path, dest: Path) -> list[str]:
    if not dest.exists():
        return []
    return staged.differences(staged.entries(dest), staged.entries(source), str(dest), "the week")


def install_scenario(source: Path, dest: Path) -> None:
    if dest.exists():
        print(f"scenario {dest.name} is already in place.")
        return
    landing = dest.parent / f".fetching-{dest.name}-{os.getpid()}"
    shutil.copytree(source, landing)
    landing.rename(dest)
    print(f"scenario {dest.name} is in place under {dest}.")


def unpack_for_scratch(archive: Path, top: str, work: Path) -> Path:
    unpacked = work / top
    tops = staged.unpack(archive, unpacked)
    if tops != {top}:
        sys.exit(f"ERROR: {archive.name} holds {sorted(tops)} at its top level, not [{top!r}]")
    return unpacked


def scratch_clashes(unpacked: Path, scratch: Path) -> list[str]:
    return [
        name
        for name in staged.files(unpacked)
        if (scratch / name).exists() and not filecmp.cmp(unpacked / name, scratch / name, False)
    ]


def land_in_scratch(archive: str, unpacked: Path, scratch: Path) -> None:
    names = staged.files(unpacked)
    new = [name for name in names if not (scratch / name).exists()]
    for name in new:
        (scratch / name).parent.mkdir(parents=True, exist_ok=True)
        (unpacked / name).replace(scratch / name)
    print(f"{archive}: {len(new)} new files under {scratch}, {len(names) - len(new)} in place.")


def install_assets(backend: Backend, version: str, root: Path, work: Path) -> None:
    folder = f"assets/{version}"
    backend.get(f"{folder}/{MANIFEST}", work / MANIFEST)
    listed = json.loads((work / MANIFEST).read_text())["files"]
    if set(listed) != {staged.ASSETS_ARCHIVE}:
        sys.exit(
            f"ERROR: {folder}/{MANIFEST} lists {sorted(listed)}, not [{staged.ASSETS_ARCHIVE!r}]"
        )
    download(backend, folder, listed, work)
    # installed_assets let only an empty or missing root through. Extracted
    # inside the root, since the root may be a mount point (a container's
    # volume) that cannot be renamed onto, and VERSION written last: a root
    # without it is refused, so the root is the whole version or no version.
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root, prefix=".fetching-assets-") as near:
        landing = Path(near) / "assets"
        staged.unpack(work / staged.ASSETS_ARCHIVE, landing)
        for entry in landing.iterdir():
            entry.rename(root / entry.name)
    (root / VERSION).write_text(version + "\n")
    print(f"assets {version} are in place under {root}.")


def fetch_week(backend: Backend, week: str, version: str | None, asset_root: Path) -> None:
    version = version or newest(backend, week)
    folder = f"weeks/{week}/{version}"
    scratch = HouseStore().root.parent
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch, prefix=".fetching-") as tmp:
        work = Path(tmp)
        backend.get(f"{folder}/{MANIFEST}", work / "week" / MANIFEST)
        manifest = json.loads((work / "week" / MANIFEST).read_text())
        listed, scenario, assets = manifest["files"], manifest["scenario"], manifest["assets"]
        others = {name for name in listed if not name.startswith(f"scenario/{scenario}/")}
        if not staged.REQUIRED_ARCHIVES <= others <= set(staged.WEEK_ARCHIVES):
            sys.exit(
                f"ERROR: {folder}/{MANIFEST} lists {sorted(others)} beside scenario/{scenario}/, "
                f"not {sorted(staged.REQUIRED_ARCHIVES)} and optionally the rest of "
                f"{sorted(staged.WEEK_ARCHIVES)}"
            )
        installed = installed_assets(asset_root)
        if installed not in (None, assets):
            sys.exit(
                f"ERROR: {asset_root} holds assets {installed}, and week {week} {version} runs "
                f"with assets {assets}. To switch, delete {asset_root} and fetch again."
            )
        print(f"week {week} {version}: scenario {scenario}, assets {assets}", flush=True)
        download(backend, folder, listed, work / "week")
        source, dest = work / "week" / "scenario" / scenario, component.SCENARIOS / scenario
        differ = scenario_differences(source, dest)
        if differ:
            sys.exit(
                f"ERROR: {dest} exists with other content than the week's scenario: "
                + "; ".join(differ)
            )
        unpacked = {
            archive: unpack_for_scratch(work / "week" / archive, top, work / "unpacked")
            for archive, top in staged.WEEK_ARCHIVES.items()
            if archive in others
        }
        # Every check runs before anything lands, so a refused fetch installs nothing.
        clash = [name for path in unpacked.values() for name in scratch_clashes(path, scratch)]
        if clash:
            sys.exit(
                f"ERROR: already in {scratch} with other bytes than the week's: "
                + ", ".join(clash)
                + ". Each week's grasp bake is its own, so each week runs on its own scratch: "
                "set LUDIUS_SCRATCH to a folder for this week and fetch again."
            )
        install_scenario(source, dest)
        for archive, path in unpacked.items():
            land_in_scratch(archive, path, scratch)
        if installed == assets:
            print(f"assets {assets} are already in place under {asset_root}.")
        else:
            install_assets(backend, assets, asset_root, work / "assets")
