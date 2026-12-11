"""Where a model exchange is kept: `<directory>/<request digest>.json`.

The digest is of the whole request, so a request whose record exists is
answered from it and a changed word is a new request. Each transport
serializes its own request before hashing it.
"""

from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def read_record(directory: Path, digest: str) -> dict | None:
    """The record of the request with this digest, or None when it has none."""
    path = directory / f"{digest}.json"
    return json.loads(path.read_text()) if path.is_file() else None


def write_record(directory: Path, record: dict, secret: str) -> None:
    """Keep `record` under its `request_digest`, whole or not at all, with
    `secret` (the API key) redacted."""
    directory.mkdir(parents=True, exist_ok=True)
    text = json.dumps(record, ensure_ascii=False, indent=1) + "\n"
    with tempfile.NamedTemporaryFile(mode="w", dir=directory, delete=False) as temporary:
        temporary.write(text.replace(secret, "[REDACTED]"))
    Path(temporary.name).replace(directory / f"{record['request_digest']}.json")
