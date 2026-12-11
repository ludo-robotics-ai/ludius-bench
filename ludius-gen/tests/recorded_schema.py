"""The output schema used by the recorded seed-0 model calls."""

import hashlib
import json
from pathlib import Path

FIXTURE = Path(__file__).with_name("fixtures") / "seed0" / "seed_schema"


def seed_schema():
    definitions = {}
    for path in sorted(FIXTURE.glob("definitions-*.json")):
        definitions.update(json.loads(path.read_text()))
    schema = {"$defs": definitions, **json.loads((FIXTURE / "header.json").read_text())}
    text = json.dumps(schema, ensure_ascii=False)
    expected = (FIXTURE / "digest.txt").read_text().strip()
    actual = hashlib.sha256(text.encode()).hexdigest()
    if actual != expected:
        raise ValueError(f"Recorded seed schema digest: expected {expected}, got {actual}")
    return text
