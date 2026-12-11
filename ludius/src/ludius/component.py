"""Where this component's content lives on disk, said once.

A leaf: nothing here imports anything, so the runtime, the scorer, the house
bakes and the generator can all ask the same questions of the same
module without meeting. A package that counts `parents[N]` up from its own
file instead breaks separately when a file moves.
"""

from __future__ import annotations

import os
from pathlib import Path

COMPONENT = Path(__file__).resolve().parents[2]
# One root: where the generator's emit writes, where a fetch lands and where
# the loader reads. The two shipped scenarios are tracked by a gitignore
# exception; everything else under it is untracked and never leaves the
# machine except through tools/maintainer/publish.py.
SCENARIOS = COMPONENT / "scenarios"
CATALOGUES = COMPONENT / "catalogues"
# The fetched assets: the tree a week fetch (or `tools/maintainer/fetch_hub.py assets`) fills,
# holding the G1, the avatars and the room assets. The renderer reads them here.
ASSETS = COMPONENT / "assets"
# The machine's own bakes and caches: houses, the grasp publish, props, the
# matcher's answers. `LUDIUS_SCRATCH` moves it, one folder per week.
DEFAULT_SCRATCH = Path.home() / "work" / "ludius"


def scratch_root(scratch: Path | None = None) -> Path:
    """An explicit argument wins over `LUDIUS_SCRATCH`; the other way round, a
    test that passes a temp directory silently writes to the real scratch
    whenever the variable happens to be set."""
    return Path(scratch or os.environ.get("LUDIUS_SCRATCH") or DEFAULT_SCRATCH)
