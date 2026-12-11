"""The key's house: one from the baked pool, picked by the seed.

Two residents each need their own room, so a house is only a candidate if it
has at least two bedrooms: the `twobed` variants. The pool is every baked seed
of the variant on this machine; the key selects one by seed. Baking more seeds
(offline) grows the pool and the variety; nothing here bakes, because baking is
an offline step and a generation run must not start a twenty-minute Infinigen
solve.
"""

from __future__ import annotations

from ludius.house import HouseStore
from ludius.house.spec import HouseSpec

# Seeds the pool draws from, in order. Only the baked ones reach the pool.
CANDIDATE_SEEDS = tuple(range(8))
VARIANT = "twobed"
VERSION = "1.19.0"


def _spec(seed: int, variant: str = VARIANT) -> HouseSpec:
    return HouseSpec(generator="infinigen-indoors", version=VERSION, seed=seed, variant=variant)


DEFAULT_HOUSE = _spec(0)


def house_pool(store: HouseStore | None = None, variant: str = VARIANT) -> list[HouseSpec]:
    """Every baked two-bedroom house on this machine, in seed order."""
    store = HouseStore() if store is None else store
    return [_spec(s, variant) for s in CANDIDATE_SEEDS if store.is_baked(_spec(s, variant))]


def select_house(seed: int, store: HouseStore | None = None, variant: str = VARIANT) -> HouseSpec:
    """The house this key runs in: one from the pool, chosen by the seed.

    Raises with the bake command if the pool is empty, rather than falling back
    to a house that cannot seat two residents privately."""
    pool = house_pool(store, variant)
    if not pool:
        first = _spec(0, variant)
        raise FileNotFoundError(
            "no baked two-bedroom house in the pool. Bake at least one:\n"
            f"  python -m ludius.house.bake {first.cli_flags}\n"
            "(needs LUDIUS_INFINIGEN_ROOT and LUDIUS_INFINIGEN_PYTHON)"
        )
    # Round-robin coverage of the baked pool for consecutive seeds is intentional.
    # Cast identities come from random.Random(seed), not this modulo index.
    return pool[seed % len(pool)]
