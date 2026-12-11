"""What the robot remembers, written and searched by this control system.

The benchmark hands over the week's earlier scenes (`GET /history`) and
remembers nothing itself. Before an episode starts, `remember` writes the
robot's memory of those scenes with mem0 in an owned worker (`write.py`);
while it runs, `Recall` answers the model's `memory_fetch` (`recall.py`).
"""

import time
from dataclasses import asdict
from datetime import date
from pathlib import Path

from ludius_agent.binding import Model, run_owned

#: The model the memories are embedded with, written and searched alike.
EMBEDDER = {"model": "BAAI/bge-small-en-v1.5", "embedding_dims": 384}


def conversation(scene: dict) -> str:
    """One served scene as text, headed by its day, time and place."""
    on = date.fromisoformat(scene["on"])
    lines = [f"Date: {on:%A %Y-%m-%d}, {scene['at']}, {scene['place']}"]
    for turn in scene["turns"]:
        if turn["kind"] == "story":
            lines.append(f"What happened: {turn['text']}")
            continue
        action = "(action) " if turn["kind"] == "action" else ""
        lines.append(f"{turn['speaker']}: {action}{turn['text']}")
    return "\n".join(lines)


async def remember(scenes: list[dict], *, model: Model, cache: Path, work: Path) -> dict:
    """The memory on entering the episode these scenes precede.

    One deadline for the whole write: at most two model calls a scene
    (extraction, then reconciliation), each within the model's own timeout.
    """
    deadline = time.monotonic() + model.operation_timeout * (2 * len(scenes) + 1)
    payload = {"model": asdict(model), "scenes": scenes, "cache": str(cache), "work": str(work)}
    return await run_owned("ludius_agent.memory.write:write", payload, deadline=deadline)
