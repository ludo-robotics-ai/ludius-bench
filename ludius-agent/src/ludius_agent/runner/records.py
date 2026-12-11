"""Runner-only provenance and atomic, secret-free completion records."""

import hashlib
import json
import os
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

from ludius_agent import binding
from ludius_agent.sources import source_hashes


def write_json(path: Path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


#: The failure names an interruption leaves, as `failures` reports them.
INTERRUPTIONS = frozenset({"KeyboardInterrupt", "CancelledError"})


def failures(error: BaseException) -> list[str]:
    if isinstance(error, BaseExceptionGroup):
        return [name for child in error.exceptions for name in failures(child)]
    return [type(error).__name__]


#: What serve runs from a ludius checkout: its package, data files included, and serve.
LUDIUS_SOURCES = ("src/ludius", "serve")


def ludius_source_sha256(root: Path) -> str:
    """One digest of every file serve runs from `root`, by relative path. A
    release archive has no git history, and a revision would not name an
    uncommitted edit."""
    hashes = {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for folder in LUDIUS_SOURCES
        for path in sorted((root / folder).rglob("*"))
        if path.is_file() and "__pycache__" not in path.parts
    }
    if not hashes:
        raise ValueError(f"{root} holds none of {LUDIUS_SOURCES}")
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()


def provenance(config, cutoff, *, render, tools):
    hashes = source_hashes("ludius_agent")
    # An attached serve runs from a checkout this process cannot see.
    ludius_sha256 = None if config.serve_url else ludius_source_sha256(config.ludius_root)
    return {
        "agent_revision": {
            "content_sha256": hashlib.sha256(
                json.dumps(hashes, sort_keys=True).encode()
            ).hexdigest(),
            "package_version": version("ludius-agent"),
        },
        "ludius_source_sha256": ludius_sha256,
        "serve_url": config.serve_url,
        "kernel_revision": {"sha256": binding.kernel_hashes()},
        "agent_local_sha256": hashes,
        "actor": config.actor.resolved_config,
        "aux": config.aux.resolved_config,
        "context": {
            "system": [asdict(m) for m in render((), tools)],
            "image_budget": config.image_budget,
            "image_format": "jpeg" if config.jpeg_views else "png",
            "compaction": not config.plain_context,
            "quiet_tools": sorted(config.toolset.quiet),
        },
        "tools": [
            {"name": t.name, "description": t.description, "schema": dict(t.schema)} for t in tools
        ],
        "scenario": config.scenario,
        "cutoff": cutoff.isoformat(),
        "same_instant_limit": config.same_instant_limit,
        "total_policy_limit": config.total_policy_limit,
        "http_timeout": config.http_timeout,
        "ready_timeout": config.ready_timeout,
        "no_renderer": config.no_renderer,
        "render_width": config.render_width,
        "human_model": config.human_model,
        "face_boxes": config.draws_face_boxes,
        "history_in_prompt": config.history_in_prompt,
        "toolset": config.toolset_provenance,
        "plain_context": config.plain_context,
        "memory": None if config.memory is None else config.memory.resolved_config,
    }
