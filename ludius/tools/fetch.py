"""Install a staged week (`fetch_week.py`) from the Hugging Face dataset
`ludo-robotics/ludius-bench`.

    .venv/bin/python tools/fetch.py week <week> [--version V] [--ref main]

The scenario lands under `scenarios/<name>`, the house and the grasp bake in
the machine scratch, and the assets the week runs with inside the component
(`assets/`). **None of it is in git.**
"""

# ruff: noqa: E402 — sys.path is set before the component's imports, as every tool here does
from __future__ import annotations

import argparse
import sys
from pathlib import Path

COMPONENT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(COMPONENT / "src"))
sys.path.insert(0, str(COMPONENT / "tools"))

from backend import HuggingFace
from fetch_week import fetch_week

from ludius import component


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    kinds = parser.add_subparsers(dest="kind", required=True)
    week = kinds.add_parser("week")
    week.add_argument("week")
    week.add_argument("--version", help="default: the newest staged version")
    week.add_argument("--ref", default="main", help="the dataset's branch, tag or commit")
    args = parser.parse_args()
    fetch_week(HuggingFace(ref=args.ref), args.week, args.version, component.ASSETS)


if __name__ == "__main__":
    main()
