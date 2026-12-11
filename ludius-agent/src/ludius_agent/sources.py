"""Hashes of an installed package's own source, for provenance."""

import hashlib
from importlib.resources import files
from pathlib import Path


def source_hashes(package: str) -> dict[str, str]:
    """The sha256 of every module the installed package executes, by relative path."""
    root = files(package)
    if not isinstance(root, Path):
        raise TypeError("source provenance requires unpacked filesystem packages")
    hashes = {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in root.rglob("*.py")
    }
    if not hashes:
        raise ValueError(f"{package} source provenance cannot be empty")
    return hashes
