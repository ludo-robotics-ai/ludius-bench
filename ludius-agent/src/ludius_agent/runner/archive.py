"""What a finished run leaves behind: the benchmark's own record, kept unopened.

`<run>/episodes/<episode>/benchmark/` holds the log and the identity, fetched
over the wire, beside the episode's harness journals and memory. The log's bytes are archived
verbatim; scoring reads serve's own copy under `simulator/`, not this one. The
identity is the comparability key — two runs that differ in it never share a
results table.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from ludius_agent.environment import ServeClient


def archive(client: ServeClient, run_dir: Path) -> Path:
    """Keep the run's benchmark record under `run_dir`, and say where.

    Refuses a directory that already holds one — a rerun is a new run in a new
    directory, the same rule the benchmark's own log enforces on its side. The
    writes are staged under a unique name and renamed into place, so
    `benchmark/` existing always means the archive completed: a fetch that
    failed partway leaves only a staging directory.
    """
    where = run_dir / "benchmark"
    if where.exists():
        raise FileExistsError(f"{where} already holds an archived run")
    # The archive is not run completion; status.json owns that distinction.
    #
    # creating it here is safe for a caller that did not go through launch().
    run_dir.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(dir=run_dir, prefix=".benchmark-"))
    (staging / "run.jsonl").write_bytes(client.log())
    identity = json.dumps(client.identity(), indent=2, sort_keys=True)
    (staging / "identity.json").write_text(identity + "\n")
    staging.rename(where)
    return where
