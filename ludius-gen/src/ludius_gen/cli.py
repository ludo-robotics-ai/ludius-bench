"""Command-line entry point for the seeded scenario generator."""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from collections import Counter
from pathlib import Path

from ludius.house.spec import add_house_flags, house_from_args

from ludius_gen._pipeline import generate
from ludius_gen.knowledge.schema import catalogue
from ludius_gen.llm import DEFAULT_BACKEND, AuthoringConfig

EPISODES_PER_BLOCK_TARGET = 5


def _house(flags: str):
    """The house a `--house` value names, parsed by the house tools' own flags."""
    parser = argparse.ArgumentParser(prog="--house", add_help=False)
    add_house_flags(parser)
    return house_from_args(parser.parse_args(shlex.split(flags)))


def main() -> None:
    ap = argparse.ArgumentParser(description="LUDIUS scenario generator")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default="scope-week", help="scenario id, written under scenarios/")
    ap.add_argument(
        "--house",
        default=None,
        metavar="FLAGS",
        help="the house to write the week in, as the house tools name it (for example "
        '"--editor COLLECTION/NAME --scene-sha256 SHA"); default: the baked two-bedroom pool, by seed',
    )
    ap.add_argument(
        "--backend",
        choices=["openai", "anthropic"],
        default=DEFAULT_BACKEND,
        help="LLM backend for the week. Default: %(default)s",
    )
    ap.add_argument(
        "--per-block",
        type=int,
        default=EPISODES_PER_BLOCK_TARGET,
        help="minimum episodes generated per block",
    )
    ap.add_argument("--retries", type=int, default=2, help="repair rounds per block")
    ap.add_argument("--model", default=None, help="model; defaults to the backend's default")
    ap.add_argument(
        "--records",
        type=Path,
        default=None,
        help="keep every model call under this directory and answer repeats from it",
    )
    ap.add_argument(
        "--out-root", default=None, help="override the output root (default: scenarios/)"
    )
    ap.add_argument(
        "--author-model",
        default=AuthoringConfig.model,
        help="OpenAI model for user models and evaluation",
    )
    ap.add_argument(
        "--author-reasoning",
        default=AuthoringConfig.reasoning_effort,
        choices=["low", "medium", "high", "xhigh", "max"],
    )
    ap.add_argument(
        "--author-max-output-tokens", type=int, default=AuthoringConfig.max_output_tokens
    )
    ap.add_argument(
        "--floor-assets",
        type=Path,
        help="Enable measured floor poses; avatar asset root for digest validation",
    )
    args = ap.parse_args()
    authoring_config = AuthoringConfig(
        model=args.author_model,
        reasoning_effort=args.author_reasoning,
        max_output_tokens=args.author_max_output_tokens,
    )
    out_dir, report = generate(
        seed=args.seed,
        name=args.name,
        out_root=Path(args.out_root) if args.out_root else None,
        backend=args.backend,
        model=args.model,
        per_block=args.per_block,
        retries=args.retries,
        authoring_config=authoring_config,
        floor_assets=args.floor_assets,
        house=_house(args.house) if args.house else None,
        records=args.records,
    )

    print(report)
    if not report.ok:
        sys.exit(1)

    # Coverage against the --per-block target, read off what was written.
    # Printed, not a gate, so a thin block reads as a known gap.
    doc = json.loads((out_dir / "grading.json").read_text())
    coverage = Counter(e["block"] for e in doc["episodes"] if e.get("scored") is not False)
    thin = {
        b.code: coverage.get(b.code, 0)
        for b in catalogue().blocks
        if coverage.get(b.code, 0) < args.per_block
    }
    print(
        f"\nblocks covered: {len(coverage)}/{len(catalogue().blocks)} · episodes: {sum(coverage.values())}"
    )
    print(f"unscored context episodes: {sum(e.get('scored') is False for e in doc['episodes'])}")
    if thin:
        print(f"below the {args.per_block}/block target: {thin}")
    print(f"\nWrote to {out_dir}\nGrading sidecar: {out_dir / 'grading.json'}")
