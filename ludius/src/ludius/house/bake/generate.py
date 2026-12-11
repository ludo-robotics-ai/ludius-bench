"""Stage one of the bake: the blend a house is measured from.

Generated with Infinigen for an Infinigen house, derived from its source
bake for an interaction variant (`interaction.py`), and never made here for
an editor house, which is fetched."""

from __future__ import annotations

import os
import subprocess
import sys
import typing
from pathlib import Path

from ludius.house.bake.interaction import prepare_geometry
from ludius.house.spec import INTERACTION_VARIANTS, EditorHouseSpec, HouseSpec, Variant

# A variant is a name for one fixed argument list. The name is what a scenario
# writes; the arguments are here because they are how the house is made, not
# what it is.
VARIANTS: dict[str, list[str]] = {
    "twobed-interaction-v1": [],  # derived from the matching twobed bake
    "twobed-interaction-v2": [],  # adds a sofa to the matching interaction-v1 bake
    "singleroom": [
        "-g",
        "fast_solve.gin",
        "singleroom.gin",
        "-p",
        "compose_indoors.terrain_enabled=False",
        'restrict_solving.restrict_parent_rooms=["LivingRoom"]',
    ],
    # The same floor plan, solved in every room. singleroom.gin is what caps
    # furnishing at ONE room (`solve_max_rooms=1` — its whole content besides
    # closed walls), so the cap is raised past any plan this generator draws:
    # it is an upper bound, not a room count, and a plan with fewer rooms
    # simply uses fewer (seed 0 has five). The LivingRoom restriction is what
    # aimed the one room, so it goes. Not a list of room names either:
    # `restrict_parent_rooms` intersects its tags, so naming five kinds asks
    # for a room that is all five at once and solves nothing (measured). The
    # step budget is per room; this costs about one singleroom per room drawn.
    "fullhouse": [
        "-g",
        "fast_solve.gin",
        "singleroom.gin",
        "-p",
        "compose_indoors.terrain_enabled=False",
        "restrict_solving.solve_max_rooms=16",
    ],
    # Two private rooms, so two residents can each have their own. Two levers:
    #  1. `has_fewer_rooms=False` — `fast_solve.gin` sets it True, which keeps
    #     seed 0 to a minimal five (one bedroom). Off, the home grammar draws a
    #     second bedroom (its bedroom count is `in_range(1, 2)` off a hallway).
    #     This is what changes the room COUNT. Still a solve, not a guarantee — a
    #     seed that draws one bedroom is the wrong seed for this variant.
    #     read_places numbers the pair bedroom-1 / bedroom-2.
    #  2. `solve_steps_*` shallow. `solve_max_rooms` does NOT reduce the room
    #     count (lever 1 does) — it caps how many rooms the furnishing solve
    #     fills, and fullhouse raises it PAST the plan so every room is furnished.
    #     The thing that thrashed at 10 rooms was the anneal DEPTH, not the room
    #     count: the full budget (solve_steps_large=100) retried an unplaceable
    #     KitchenIsland for ~80 min. Shallow steps bound each room's anneal, so
    #     solve_max_rooms stays at fullhouse's "past the plan" value (16) and
    #     every room — living room and kitchen included — gets furnished.
    "twobed": [
        "-g",
        "fast_solve.gin",
        "singleroom.gin",
        "-p",
        "compose_indoors.terrain_enabled=False",
        "restrict_solving.solve_max_rooms=16",
        "home_room_constraints.has_fewer_rooms=False",
        "compose_indoors.solve_steps_large=12",
        "compose_indoors.solve_steps_medium=6",
        "compose_indoors.solve_steps_small=3",
    ],
}

# The spec's vocabulary is what the flags accept and this table is what runs,
# so the two are held equal here, at import, rather than meeting as a KeyError
# inside `generate` twenty minutes into a bake.
if set(VARIANTS) != set(typing.get_args(Variant)):
    raise RuntimeError(
        f"VARIANTS and spec.Variant disagree: {sorted(set(VARIANTS) ^ set(typing.get_args(Variant)))}"
    )


# What the version probe prints its answer behind, so nothing else on stdout can
# be mistaken for it.
VERSION_MARKER = "LUDIUS_INFINIGEN_VERSION="


def generate(spec: HouseSpec | EditorHouseSpec, out_dir: Path) -> None:
    """Stage one: run Infinigen into `out_dir`. Skipped if the .blend is there.

    An editor house has no stage one: it was published by hand, and the two
    files the measure reads either arrived by fetch or the bake stops here and
    says so."""
    blend = out_dir / "scene.blend"
    if isinstance(spec, EditorHouseSpec):
        missing = [name for name in ("scene.blend", "draft.json") if not (out_dir / name).is_file()]
        if missing:
            sys.exit(
                f"ERROR: {out_dir} has no {' or '.join(missing)}. An editor house comes with "
                f"its week, never generated here:\n  .venv/bin/python tools/fetch.py week <week>"
            )
        return
    if spec.variant in INTERACTION_VARIANTS:
        prepare_geometry(spec, out_dir)
        return
    if blend.is_file():
        print(f"generate: {blend} exists, skipping", flush=True)
        return

    root = os.environ.get("LUDIUS_INFINIGEN_ROOT")
    python = os.environ.get("LUDIUS_INFINIGEN_PYTHON")
    if not root or not python:
        sys.exit(
            "ERROR: baking needs LUDIUS_INFINIGEN_ROOT (the clone) and "
            "LUDIUS_INFINIGEN_PYTHON (an interpreter that can import it)"
        )
    # Set is not the same as correct. A stale or mistyped path reaches
    # `subprocess.run(cwd=root)` and comes back as a bare FileNotFoundError.
    if not Path(root).is_dir():
        sys.exit(f"ERROR: LUDIUS_INFINIGEN_ROOT={root!r} is not a directory")
    if not Path(python).is_file():
        sys.exit(f"ERROR: LUDIUS_INFINIGEN_PYTHON={python!r} is not a file")
    # The version is half the cache key, so a house baked by a different
    # checkout than the one named would be filed under a provenance it does not
    # have — and nothing downstream could ever notice.
    # Printed behind a marker and read back by it. Taking stdout whole would let
    # anything a transitive import writes there — a banner, a warning that went
    # to the wrong stream — prepend itself to the version and turn a correct
    # checkout into a false mismatch, which is the opposite of what this is for.
    probe = subprocess.run(
        [
            python,
            "-c",
            f"import infinigen, sys; sys.stdout.write('{VERSION_MARKER}' + infinigen.__version__)",
        ],
        cwd=root,
        capture_output=True,
        text=True,
    )
    if probe.returncode != 0:
        # `check=True` would have hidden this behind a CalledProcessError repr,
        # and "cannot import infinigen" is the first thing a new machine hits.
        sys.exit(f"ERROR: {python} cannot import Infinigen from {root}:\n{probe.stderr.strip()}")
    marked = [
        line.split(VERSION_MARKER, 1)[1].strip()
        for line in probe.stdout.splitlines()
        if VERSION_MARKER in line
    ]
    if len(marked) != 1:
        sys.exit(
            f"ERROR: {python} did not report one Infinigen version. It said:\n{probe.stdout.strip()}"
        )
    installed = marked[0]
    if installed != spec.version:
        sys.exit(
            f"ERROR: {root} has Infinigen {installed}, but this house is keyed to "
            f"{spec.version}. Point LUDIUS_INFINIGEN_ROOT at a checkout of {spec.version}, or ask "
            f"for a house whose spec says {installed}."
        )

    raw = out_dir / "infinigen"
    cmd = [
        python,
        "-m",
        "infinigen_examples.generate_indoors",
        "--seed",
        str(spec.seed),
        "--task",
        "coarse",
        "--output_folder",
        str(raw),
        *VARIANTS[spec.variant],
    ]
    print("generate: " + " ".join(cmd), flush=True)
    # Not `check=True`, and not capturing: this is the twenty-minute call, so its
    # progress goes to the terminal as it happens and its failure says so in the
    # same voice as every other failure here rather than as a traceback.
    generated = subprocess.run(cmd, cwd=root)
    if generated.returncode != 0:
        sys.exit(f"ERROR: Infinigen generation exited {generated.returncode}; its output is above")

    # Where the blend lands varies with the solve: the restricted singleroom
    # run leaves it under `coarse/`, the whole-house run writes it at the top.
    # Exactly one either way — zero is a failed run and two is a layout this
    # code has never seen, and both crash naming what was found.
    produced = sorted(raw.rglob("scene.blend"))
    if len(produced) != 1:
        sys.exit(
            f"ERROR: Infinigen finished but wanted exactly one scene.blend under {raw}, "
            f"found {[str(p) for p in produced]}"
        )
    produced[0].replace(blend)
