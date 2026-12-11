"""The recorded seed-0 run, replayed: the suite's offline week.

`tests/fixtures/seed0/` holds what one `python -m ludius_gen --seed 0
--records ...` run read and answered: `preparation.json` (the seed, the house,
its layout snapshot, the asset catalogue and the house view the prompts saw)
and `llm/` (every model call's reply, keyed by the digest of its request). The
helpers replay the recorded materials as well as the replies. A changed prompt
still fails its request digest; adding runtime vocabulary does not rewrite
the input to a historical model call. Current vocabulary is tested separately.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from unittest.mock import patch

from ludius.house.doors import Doors
from ludius.house.spec import AnyHouseSpec
from ludius.materials import canonical
from pydantic import TypeAdapter
from recorded_schema import seed_schema as recorded_seed_schema

from ludius_gen._pipeline import stage_week
from ludius_gen.key.roles import HouseView, RoomFacts
from ludius_gen.key.world import World, build_world
from ludius_gen.llm.chat import LLMClient
from ludius_gen.schema import EpisodeSpec
from ludius_gen.week.context_episodes import introduction

FIXTURE = Path(__file__).with_name("fixtures") / "seed0"


def preparation() -> dict:
    return json.loads((FIXTURE / "preparation.json").read_text())


def world() -> World:
    """The recorded run's world: the seed's cast on the recorded house."""
    p = preparation()
    w = build_world(p["seed"])
    w.house = TypeAdapter(AnyHouseSpec).validate_python(p["house"])
    w.fixed_layout = p["fixed_layout"]
    w.asset_catalogue = p["asset_catalogue"]
    return w


def view() -> HouseView:
    v = preparation()["view"]
    return HouseView(
        rooms=tuple(RoomFacts(**room) for room in v["rooms"]),
        resident_rooms=v["resident_rooms"],
        kitchen=v["kitchen"],
        common=v["common"],
        dining=v["dining"],
        layout=v["layout"],
        assets=v["assets"],
    )


def client() -> LLMClient:
    """A client answering as the recording's backend and model did: both are
    in every request digest, so another model's records would never match."""
    p = preparation()
    return LLMClient(p["model"], p["backend"], records=FIXTURE / "llm", offline=True)


def week() -> tuple[World, list[EpisodeSpec]]:
    """The scheduled, reviewed week, fresh objects each call. The budgets are
    the recording's: a repaired block replays exactly the attempts it took."""
    w, p = world(), preparation()
    with (
        patch("ludius_gen.materials.document", return_value=recorded_materials()),
        patch("ludius_gen.week.scene_prompt.seed_schema", return_value=recorded_seed_schema()),
    ):
        introduction(w)
        return w, stage_week(w, view(), client(), p["per_block"], p["retries"])


def recorded_materials() -> dict:
    folder = FIXTURE / "materials"
    body = {path.stem: json.loads(path.read_text()) for path in sorted(folder.glob("*.json"))}
    digest = hashlib.sha256(canonical(body).encode()).hexdigest()
    expected = (folder / "digest.txt").read_text().strip()
    if digest != expected:
        raise ValueError(
            f"Recorded materials do not match the pinned digest: expected {expected}, got {digest}"
        )
    return {"digest": digest, "materials": body}


def specs() -> list[EpisodeSpec]:
    return week()[1]


def surfaces() -> dict[str, list[str]]:
    """Each room's surface anchors as the prompts saw them, for a lowering
    that needs no bake."""
    return {room.name: list(room.surfaces) for room in view().rooms}


def synthetic_doors() -> Doors:
    """One verified leaf between every room and the living room, for a
    lowering that needs no bake."""
    from house_fixtures import leaf

    hub = view().common
    return Doors(
        house_key=world().house.key,
        leaves=tuple(
            leaf().model_copy(
                update={
                    "id": f"door-{room.name}",
                    "rooms": (room.name, hub),
                    "approaches": {room.name: f"{room.name}/floor-0", hub: f"{hub}/floor-0"},
                    "reachable": (f"{room.name}/floor-0", f"{hub}/floor-0"),
                }
            )
            for room in view().rooms
            if room.name != hub
        ),
    )
