"""The loop around the loop.

One run directory holds one session. `run` creates the directory, attaches the
run's one `Inbox` to the world, runs the session until it closes, and hands the
closed journal to `session_completed`.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from pathlib import Path

from .contracts import Attend, Compactor, Environment, Policy, Render
from .inbox import Inbox
from .journal import Journal
from .session import Session

#: Written once, when the run is created: which world and which model it is.
RUN_JSON = "run.json"


async def run(
    *,
    env: Environment,
    policy: Policy,
    attend: Attend,
    render: Render,
    compactor: Compactor,
    run_dir: Path,
    session_completed: Callable[[Path], Awaitable[None]],
) -> None:
    """Create `run_dir`, run its one session, then await `session_completed`.

    The async completion callback runs after journal closure. Paired idle
    notices cover its wait. Exceptions and cancellation propagate.
    """
    _create(run_dir, env, policy)
    inbox = Inbox()
    env.attach(inbox)
    journal = Journal.create(run_dir / "session-0000.jsonl")
    await Session(
        env=env,
        policy=policy,
        attend=attend,
        render=render,
        compactor=compactor,
        journal=journal,
        inbox=inbox,
    ).run()
    env.idle_began()
    try:
        await session_completed(journal.path)
    finally:
        env.idle_ended()


def _create(run_dir: Path, env: Environment, policy: Policy) -> None:
    """Claim the directory and write `run.json`, or leave nothing behind."""
    # An existing directory raises: a run is created once, and this is what claims
    # the name, so two processes cannot both. So does a missing parent: where runs
    # live is the caller's to make.
    run_dir.mkdir()
    try:
        (run_dir / RUN_JSON).write_text(
            json.dumps(
                {
                    "environment": env.name,
                    "policy": policy.name,
                    "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
                },
                indent=1,
            )
            + "\n",
            encoding="utf-8",
        )
    except BaseException:
        shutil.rmtree(run_dir)
        raise
