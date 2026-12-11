"""Nothing renders until somebody looks, and looking twice costs once.

The key is the render view plus the render settings — not the simulated time,
so while nothing moves two different instants are one render, and not the
whole scene, so a command starting does not invalidate a picture it cannot
appear in. The cache lives beside the house it draws (`<house>/render_cache/`,
in the scratch, never the repo), because a picture is a fact about the house
and not about any one run — a reset or a restart starts a new run and keeps
every pixel already paid for.

The view keys what the picture is OF. What DRAWS it is fenced separately: the
generation, a hash of the render package's own source and the data it poses
with. A renderer edit that changes no view field still changes the pixels,
and the matcher already taught this component what trusting a hand-bumped
version number costs — its cache once served answers worded by a draft prompt
because the number had not moved. So the generation is hashed off the
contents, never declared, and a stale generation is a whole directory the
next start reaps.
"""

from __future__ import annotations

import hashlib
import os
from functools import lru_cache
from pathlib import Path

from ludius import component, urdf
from ludius.scene import RenderView
from ludius.simulator.render.config import RenderConfig
from ludius.things import grips, objects_dir


def renderer_generation(sources: list[Path], data: list[Path], asset_roots: list[Path]) -> str:
    """Twelve hex characters of everything that decides how a view is drawn.

    `sources` are directories of Python that pose and light (hashed by
    content); `data` are the small published tables the poses come from
    (hashed by content); `asset_roots` are the mesh trees (manifested as
    relative path and size — a same-size content swap is invisible, the
    declared boundary: assets arrive as published versions whose files realistically
    never swap at equal size, and hashing gigabytes per start is the cost this
    refuses to pay). A missing path hashes as a deterministic absence rather
    than crashing: a renderless machine still names a generation, and the
    generation moves the moment the assets arrive.
    """
    digest = hashlib.sha256()
    for source_dir in sources:
        if not source_dir.is_dir():
            digest.update(b"<absent>")
            continue
        for path in sorted(source_dir.rglob("*.py")):
            # The relative path, not the basename: the same bytes under a
            # different module path are a different renderer.
            digest.update(str(path.relative_to(source_dir)).encode())
            digest.update(path.read_bytes())
    for path in data:
        digest.update(str(path.name).encode())
        digest.update(path.read_bytes() if path.is_file() else b"<absent>")
    for root in asset_roots:
        if not root.is_dir():
            digest.update(b"<absent>")
            continue
        entries = []
        for dirpath, _dirnames, filenames in os.walk(root):
            for name in filenames:
                full = Path(dirpath) / name
                entries.append((str(full.relative_to(root)), full.stat().st_size))
        for rel, size in sorted(entries):
            digest.update(f"{rel}:{size}".encode())
    return digest.hexdigest()[:12]


@lru_cache(maxsize=1)
def default_generation() -> str:
    """The live renderer's generation: this package, the grip loader and the
    URDF reader it draws with, the published grasp tables, and the asset trees
    the frames are built from.

    Computed once per process, and not only to spare the asset walk on every
    reset: the process draws with the code it loaded, so recomputing after a
    mid-process source edit would name a generation the running renderer is
    not. One process, one generation, by construction.
    """
    render_pkg = Path(__file__).resolve().parent
    grasp = objects_dir().parent
    return renderer_generation(
        sources=[render_pkg],
        data=[
            Path(grips.__file__),
            Path(urdf.__file__),
            grasp / "grips.json",
            *sorted((grasp / "objects").glob("*.json")),
        ],
        asset_roots=[component.ASSETS],
    )


def cache_key(view: RenderView, config: RenderConfig) -> str:
    return f"{view.digest()}-{config.key()}"


class RenderCache:
    """`<root>/<generation>/<key>.png`."""

    def __init__(self, root: Path, config: RenderConfig, generation: str) -> None:
        self.root = Path(root)
        self.dir = self.root / generation
        self.config = config

    def reap(self, keep: int = 2) -> None:
        """Drop every generation but the newest `keep`, this one counting as
        newest. Old generations are pictures nothing will ask for again by
        name, and leaving them is how a disk quietly fills with stale renders.

        The cache is shared per house, and reaping assumes the usual one
        server per house. Two processes on one house survive it anyway:
        `keep=2` spares the previous generation a relaunch race still reads,
        and `path_for`'s caller re-makes the directory before writing — a
        reaped-from-under-you entry costs a re-render, never a wrong picture.
        """
        self.dir.mkdir(parents=True, exist_ok=True)
        # Exempt, not ranked: mkdir(exist_ok=True) does not refresh an existing
        # directory's mtime, so after a detour through another branch the live
        # generation can be the oldest directory on disk — and it must survive
        # unconditionally, or "this one counting as newest" is a lie.
        generations = sorted(
            (p for p in self.root.iterdir() if p.is_dir() and p != self.dir),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for old in generations[keep - 1 :]:
            for stale in old.iterdir():
                stale.unlink()
            old.rmdir()

    def path_for(self, view: RenderView) -> Path:
        self.dir.mkdir(parents=True, exist_ok=True)
        return self.dir / f"{cache_key(view, self.config)}.png"

    def get(self, view: RenderView) -> Path | None:
        path = self.path_for(view)
        return path if path.is_file() else None
