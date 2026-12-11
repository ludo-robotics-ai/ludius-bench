"""Where the staged weeks and assets are read from: a store of files under one
dataset root, `assets/<version>/...` and `weeks/<week>/<version>/...`.

`fetch.py week` reads through `Backend` and checks every file it gets against
the manifest itself, so a backend only lists and copies. The one backend here
is `HuggingFace`, the dataset participants install from.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Protocol

from huggingface_hub import HfApi, hf_hub_download


class Backend(Protocol):
    def list(self, prefix: str) -> list[str]:
        """Every file path under `prefix`, relative to the dataset root; []
        when nothing is there."""

    def get(self, path: str, dest: Path) -> None:
        """The file at `path` (relative to the dataset root) written to `dest`."""


class HuggingFace:
    """A Hugging Face dataset at the commit `ref` names when this is made, so
    every list and get of one install reads one commit."""

    def __init__(self, repo: str = "ludo-robotics/ludius-bench", ref: str = "main") -> None:
        self.repo = repo
        self.commit = HfApi().dataset_info(repo, revision=ref).sha

    def list(self, prefix: str) -> list[str]:
        files = HfApi().list_repo_files(self.repo, repo_type="dataset", revision=self.commit)
        return [path for path in files if path.startswith(prefix)]

    def get(self, path: str, dest: Path) -> None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        # hf_hub_download keeps the repository path under local_dir; a landing
        # beside dest makes the move a rename on one filesystem.
        with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".fetching-") as landing:
            got = hf_hub_download(
                self.repo, path, repo_type="dataset", revision=self.commit, local_dir=landing
            )
            Path(got).replace(dest)
