"""Bake one house: generate it with Infinigen, then read its places out.

    python -m ludius.house.bake --seed 0 --variant singleroom \
        --version 1.19.0
    python -m ludius.house.bake --editor ten-homes-editor-20260913/emily-house \
        --scene-sha256 <sha>

An editor house is never generated here: it is published by hand and fetched
(`tools/maintainer/fetch_hub.py houses`), and only the measuring runs on it. What the two
kinds of house name differently — floors, walls, furniture, doors, the front
door — is read by one source each (`editor.py` for the editor's), and
everything measured from there on is shared.

Offline: it runs a generator this project does not depend on and leaves an
artifact the benchmark loads without it. Two stages, each skipped when its output is already there,
so an interrupted bake resumes rather than starts over. Failure crashes; nothing here falls back to a different house.

Infinigen is not a dependency of this project — it is a clone in scratch with a
Python of its own, named by two environment variables:

    LUDIUS_INFINIGEN_ROOT     the clone
    LUDIUS_INFINIGEN_PYTHON   the interpreter that can import it
"""

from __future__ import annotations

import argparse
import json

from ludius.house import measuring
from ludius.house.bake.fixtures import measure_fixtures
from ludius.house.bake.generate import generate
from ludius.house.bake.house import _interaction_house, read_places, remeasure_because
from ludius.house.layout import require_ready, snapshot
from ludius.house.spec import add_house_flags, house_from_args
from ludius.house.store import HouseStore
from ludius.manifest import MANIFEST, code_commit, read_manifest, write_manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    add_house_flags(ap)
    ap.add_argument(
        "--remeasure",
        action="store_true",
        help="measure the places again even if the file is the current schema. "
        "Stage two is seconds; the geometry is not touched.",
    )
    args = ap.parse_args()

    spec = house_from_args(args)
    out_dir = HouseStore().dir_for(spec)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"house {spec.key} -> {out_dir}", flush=True)

    generate(spec, out_dir)

    places_path = out_dir / "places.json"
    nav_path = out_dir / "nav.json"
    objects_path = out_dir / "objects.json"
    # Skipping is for the twenty-minute half; measuring again is seconds. The
    # reason is worked out once and said once — deriving it twice from what was
    # read printed a corrupt file's message and then, contradicting it, an
    # old-schema one.
    #
    # Reading it at all is not a fallback: this block's whole job is deciding
    # whether to measure again, and a file that will not parse, or that parses
    # to something that is not an object, answers that question. Crashing here
    # would leave the only way out of "bake it again" saying "already baked".
    why = remeasure_because(places_path, nav_path, objects_path, remeasure=args.remeasure)
    if why is None:
        # The schemas can be current while the code that measured them is not;
        # the store refuses such a bake, and this is where it heals. A bake
        # with no manifest says nothing about which code measured it, so it
        # is measured here before it gets one.
        if not (out_dir / MANIFEST).is_file():
            why = "the bake carries no manifest, so which code measured it is unknown"
        else:
            # A manifest a killed bake left half-written says nothing either;
            # measuring again is what writes a whole one.
            try:
                same = read_manifest(out_dir).depends_on.get("measuring") == measuring.digest()
            except ValueError as broken:
                why = f"the manifest is unreadable ({broken})"
            else:
                if not same:
                    why = "the manifest names other measuring code than this checkout runs"
    if why is None:
        print(f"places: {places_path} is current, skipping", flush=True)
    else:
        print(f"measuring again — {why}", flush=True)
        places, nav, objects = read_places(spec, out_dir)
        places_path.write_text(places.model_dump_json(indent=2) + "\n")
        # No indent: the height map is thousands of numbers, and pretty-printing
        # them one per line makes a 4 MB file out of a 300 kB one.
        nav_path.write_text(nav.model_dump_json() + "\n")
        objects_path.write_text(objects.model_dump_json(indent=2) + "\n")
        # The manifest described the files just overwritten; until the new one
        # is written below, this bake is the machine's own, so the interaction
        # load a few lines down is judged by schema versions, not a stale digest.
        (out_dir / MANIFEST).unlink(missing_ok=True)
        print(json.dumps({"rooms": list(places.names())}), flush=True)
    measured = why is not None
    # A house the generator writes for gets its fixtures measured and its
    # readiness checked here: the interaction variants, and every editor house,
    # which is made for nothing else.
    if _interaction_house(spec):
        house = HouseStore().load(spec)
        if why is not None or not (out_dir / "fixtures.json").is_file():
            measure_fixtures(house)
            measured = True
        require_ready(snapshot(house))
    # The manifest is the bake's word on what it measured and with what code;
    # a fetch checks the files against it, and the loader the code. Writing it
    # hashes the blend, minutes for a big one, so a run that measured nothing
    # keeps the manifest it has, and a run that measured nothing has one.
    if measured:
        write_manifest(
            out_dir,
            "house",
            HouseStore().published(spec),
            made_by=code_commit(),
            depends_on={"measuring": measuring.digest()},
        )
    print(f"baked {spec.key}", flush=True)


if __name__ == "__main__":
    main()
