"""Hand-built scenes and a two-desk world for reaction and transfer tests."""

from __future__ import annotations

from datetime import datetime

from matcher_stub import post
from sights import open_sights
from start_fixtures import runtime_models

from ludius.episodes.reactions import UserModel
from ludius.house.body import ROBOT_EYE_M
from ludius.house.doors import Doors
from ludius.house.nav import Nav, NavGrid, pack_card_sight_samples, walk_edges
from ludius.house.objects import FurnitureCard, Objects
from ludius.house.places import Anchor, Places, Room
from ludius.scene import PersonInScene, RobotInScene, Scene, ThingInScene
from ludius.simulator.engine import Simulator
from ludius.simulator.log import RunLog
from ludius.simulator.world import World
from ludius.things import ThingKind
from ludius.things.looks import KindLook

START = datetime(2026, 8, 24, 9, 0)
END = datetime(2026, 8, 24, 10, 0)


def scene_with(things: dict[str, ThingInScene], holding: dict | None = None) -> Scene:
    return Scene(
        at=START,
        house_key="k",
        robot=RobotInScene(place="hall", at="floor-2", facing="floor-1"),
        people={
            "emily": PersonInScene(
                avatar="Female_Adult_01",
                place="hall",
                at="floor-1",
                posture="standing",
                mood="neutral",
                occupation="home",
                holding=holding or {},
            )
        },
        things=things,
    )


def errand_world(tmp_path) -> World:
    anchors = [
        Anchor(name=f"floor-{i}", kind="floor", at=(0.125 + 0.5 * i, 0.125, 0.0), clear_m=0.9)
        for i in range(4)
    ]
    anchors.append(
        Anchor(
            name="surface-0",
            kind="surface",
            at=(1.125, 0.625, 0.8),
            clear_m=0.2,
            source="SimpleDeskFactory(1).spawn_asset(1)",
        )
    )
    anchors.append(
        Anchor(
            name="surface-1",
            kind="surface",
            at=(1.625, 0.625, 0.8),
            clear_m=0.2,
            source="SimpleShelfFactory(1).spawn_asset(1)",
        )
    )
    places = Places(
        house_key="k",
        rooms=(Room(name="hall", floor_area_m2=10.0, anchors=tuple(anchors)),),
    )
    grid = NavGrid(
        x0=0.0,
        y0=0.0,
        step=0.25,
        nx=10,
        ny=4,
        walk=tuple(["1" * 10] * 4),
    )
    spots = {f"hall/{a.name}": a.at for a in anchors if a.kind == "floor"}
    edges = walk_edges(grid, spots)
    card_targets = (
        "SimpleDeskFactory(1).spawn_asset(1)",
        "SimpleShelfFactory(1).spawn_asset(1)",
    )
    sight_targets, sights = open_sights(
        spots,
        [f"hall/{a.name}" for a in anchors] + list(card_targets),
    )
    nav = Nav(
        house_key="k",
        sight_m=1.0,
        eye_m=ROBOT_EYE_M,
        grid=grid,
        edges=edges,
        cover=("hall/floor-0",),
        sight_targets=sight_targets,
        sights=sights,
        card_sight_targets=card_targets,
        card_sight_samples=pack_card_sight_samples(
            {spot: {target: 0b111111 for target in card_targets} for spot in spots},
            card_targets,
        ),
    )
    cards = (
        FurnitureCard(
            id="SimpleDeskFactory(1).spawn_asset(1)",
            kind="desk",
            room="hall",
            box_lo=(0.9, 0.4, 0.0),
            box_hi=(1.4, 0.9, 0.8),
            against_wall=True,
            looks="A pale laminate desk.",
        ),
        FurnitureCard(
            id="SimpleShelfFactory(1).spawn_asset(1)",
            kind="shelf",
            room="hall",
            box_lo=(1.4, 0.4, 0.0),
            box_hi=(1.9, 0.9, 0.8),
            against_wall=True,
            looks="A short pine shelf.",
        ),
    )

    return World(
        doors=Doors(house_key="k", leaves=()),
        door_swings={},
        places=places,
        nav=nav,
        objects=Objects(house_key="k", looks_model="gpt-4o-mini", looks_prompt=1, cards=cards),
        thing_kinds={"cup": ThingKind(footprint_m=(0.1, 0.1), height_m=0.1)},
        kind_looks={"cup": KindLook(label="cup", looks="A plain white ceramic cup.")},
        resolutions_path=tmp_path / "resolutions.json",
        cache_dir=tmp_path / "cache",
        post=post,
    )


def errand_sim(tmp_path, models: dict[str, UserModel]) -> Simulator:
    scene = scene_with({"cup-0": ThingInScene(kind="cup", place="hall", at="surface-0")})
    made = Simulator(
        scene,
        END,
        runtime_models(models),
        RunLog(tmp_path / "run.jsonl", {"scenario": "test"}),
        world=errand_world(tmp_path),
    )
    assert made.event() is None
    return made
