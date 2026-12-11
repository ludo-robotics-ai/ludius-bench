"""A two-room hand-built world for character action tests.

A hall with four floor anchors half a metre apart, a sofa seat, a desk and a
shelf with one surface spot each; an entrance with two floor anchors, one
metre past the hall's last one so the walk graph joins them. The matcher is
`matcher_stub.post`, shared with `reaction_fixtures`.

The model, reaction and scene builders below are shared by the character
action test modules.
"""

from __future__ import annotations

import json
from datetime import datetime

from matcher_stub import post
from sights import open_sights
from start_fixtures import runtime_models

from ludius.episodes.reactions import UserModel, validate_references
from ludius.house.body import ROBOT_EYE_M
from ludius.house.doors import Doors
from ludius.house.nav import Nav, NavGrid, pack_card_sight_samples, walk_edges
from ludius.house.objects import FurnitureCard, Objects
from ludius.house.places import Anchor, Places, Room
from ludius.scene import PersonInScene, RobotInScene, Scene, ThingInScene
from ludius.simulator.engine import Simulator
from ludius.simulator.log import RunLog
from ludius.simulator.world import World
from ludius.spots import spot_name
from ludius.things import ThingKind
from ludius.things.looks import KindLook

START = datetime(2026, 8, 24, 9, 0)
END = datetime(2026, 8, 24, 10, 0)
DESK = "SimpleDeskFactory(1).spawn_asset(1)"
SHELF = "SimpleShelfFactory(1).spawn_asset(1)"
SOFA = "SimpleSofaFactory(1).spawn_asset(1)"


def emily(**fields) -> PersonInScene:
    base = dict(
        avatar="Female_Adult_01",
        place="hall",
        at="floor-1",
        posture="standing",
        mood="neutral",
        occupation="home",
    )
    return PersonInScene(**{**base, **fields})


def scene_with(
    things: dict[str, ThingInScene] | None = None,
    *,
    people: dict[str, PersonInScene] | None = None,
    robot_at: str = "floor-2",
    holding: dict[str, str] | None = None,
) -> Scene:
    return Scene(
        at=START,
        house_key="k",
        robot=RobotInScene(place="hall", at=robot_at, facing="floor-1", holding=holding or {}),
        people=people if people is not None else {"emily": emily()},
        things=things or {},
    )


def _places() -> Places:
    hall = [
        Anchor(name=f"floor-{i}", kind="floor", at=(0.125 + 0.5 * i, 0.125, 0.0), clear_m=0.9)
        for i in range(4)
    ]
    hall += [
        Anchor(
            name="seat-0",
            kind="seat",
            at=(0.125, 0.625, 0.45),
            clear_m=0.0,
            facing=(0.0, -1.0),
            source=SOFA,
        ),
        Anchor(name="surface-0", kind="surface", at=(1.125, 0.625, 0.8), clear_m=0.2, source=DESK),
        Anchor(name="surface-1", kind="surface", at=(1.625, 0.625, 0.8), clear_m=0.2, source=SHELF),
    ]
    entrance = [
        Anchor(name=f"floor-{i}", kind="floor", at=(2.625 + 0.5 * i, 0.125, 0.0), clear_m=0.9)
        for i in range(2)
    ]
    return Places(
        house_key="k",
        rooms=(
            Room(name="entrance", floor_area_m2=4.0, anchors=tuple(entrance)),
            Room(name="hall", floor_area_m2=10.0, anchors=tuple(hall)),
        ),
    )


def two_room_world(tmp_path) -> World:
    places = _places()
    grid = NavGrid(x0=0.0, y0=0.0, step=0.25, nx=14, ny=4, walk=tuple(["1" * 14] * 4))
    spots = {
        spot_name(room.name, a.name): a.at for room in places.rooms for a in room.of_kind("floor")
    }
    edges = walk_edges(grid, spots)
    cards = (DESK, SHELF, SOFA)
    targets = [spot_name(room.name, a.name) for room in places.rooms for a in room.anchors]
    sight_targets, sights = open_sights(spots, targets + list(cards))
    nav = Nav(
        house_key="k",
        sight_m=1.0,
        eye_m=ROBOT_EYE_M,
        grid=grid,
        edges=edges,
        cover=("hall/floor-0",),
        sight_targets=sight_targets,
        sights=sights,
        card_sight_targets=cards,
        card_sight_samples=pack_card_sight_samples(
            {spot: {card: 0b111111 for card in cards} for spot in spots}, cards
        ),
    )
    furniture = (
        FurnitureCard(
            id=DESK,
            kind="desk",
            room="hall",
            box_lo=(0.9, 0.4, 0.0),
            box_hi=(1.4, 0.9, 0.8),
            against_wall=True,
            looks="A pale laminate desk.",
        ),
        FurnitureCard(
            id=SHELF,
            kind="shelf",
            room="hall",
            box_lo=(1.4, 0.4, 0.0),
            box_hi=(1.9, 0.9, 0.8),
            against_wall=True,
            looks="A short pine shelf.",
        ),
        FurnitureCard(
            id=SOFA,
            kind="sofa",
            room="hall",
            box_lo=(0.0, 0.4, 0.0),
            box_hi=(0.5, 0.9, 0.5),
            against_wall=True,
            looks="A grey two-seat sofa.",
        ),
    )

    return World(
        doors=Doors(house_key="k", leaves=()),
        door_swings={},
        places=places,
        nav=nav,
        objects=Objects(house_key="k", looks_model="gpt-4o-mini", looks_prompt=1, cards=furniture),
        thing_kinds={"cup": ThingKind(footprint_m=(0.1, 0.1), height_m=0.1)},
        kind_looks={"cup": KindLook(label="cup", looks="A plain white ceramic cup.")},
        resolutions_path=tmp_path / "resolutions.json",
        cache_dir=tmp_path / "cache",
        post=post,
    )


def two_room_sim(tmp_path, scene: Scene, models: dict[str, UserModel | dict]) -> Simulator:
    made = Simulator(
        scene,
        END,
        runtime_models(models),
        RunLog(tmp_path / "run.jsonl", {"scenario": "test"}),
        world=two_room_world(tmp_path),
    )
    assert made.event() is None
    return made


def rows(tmp_path) -> list[dict]:
    return [json.loads(line) for line in (tmp_path / "run.jsonl").read_text().splitlines()]


def model(*actions: dict) -> dict[str, UserModel]:
    return {
        "emily": UserModel.model_validate(
            {
                "reactions": [
                    {
                        "id": "act",
                        "on": {"kind": "episode_started"},
                        "response": {"mode": "fixed", "actions": list(actions)},
                    }
                ]
            }
        )
    }


def speech_reaction(*actions: dict) -> dict[str, dict]:
    """One reaction waiting on a line of the robot's.

    Nothing fires it until a test does, so the actions can be made to land in
    the middle of a command the robot has already issued — which is the only
    way to race a character against a running command. `fire` below is the
    firing.
    """
    return {
        "emily": {
            "reactions": [
                {
                    "id": "act",
                    "on": {"kind": "speech_finished", "speaker": "robot", "heard_by": "emily"},
                    "response": {"mode": "fixed", "actions": list(actions)},
                }
            ]
        }
    }


def collisions(tmp_path) -> list[dict]:
    """The collisions the run log records, without their clock or ids."""
    return [
        {key: row[key] for key in ("command", "character", "action", "detail")}
        for row in rows(tmp_path)
        if row["record"] == "command_interrupted" and row["reason"] == "collision"
    ]


def fire(sim: Simulator) -> None:
    """Fire the waiting reaction: its actions run at the next event."""
    sim.reactions.dispatch(
        sim.reactions.stimulus(
            "speech_finished",
            "poke",
            utterance_id="poke",
            speaker="robot",
            heard_by=("emily",),
        )
    )


def two_reactions(first: list[dict], second: list[dict]) -> dict[str, UserModel]:
    """One owner, two reactions on two different events: the order they fire
    in is a run-time fact, not an authoring one."""
    return {
        "emily": UserModel.model_validate(
            {
                "reactions": [
                    {
                        "id": "r1",
                        "on": {"kind": "episode_started"},
                        "response": {"mode": "fixed", "actions": first},
                    },
                    {
                        "id": "r2",
                        "on": {"kind": "doorbell_rang"},
                        "response": {"mode": "fixed", "actions": second},
                    },
                ]
            }
        )
    }


def validate(tmp_path, models, *, people=None, things=None, floor_placements=None):
    world = two_room_world(tmp_path)
    validate_references(
        models,
        people if people is not None else {"emily": emily()},
        world.places,
        things or {},
        floor_placements,
    )


def cup_in_hand(at: str, robot_at: str = "floor-3") -> Scene:
    # The robot's default spot is floor-2; put it on floor-3 so emily may stand there.
    return scene_with(
        {"cup-0": ThingInScene(kind="cup", place=None, at=None)},
        people={"emily": emily(at=at, holding={"right": "cup-0"})},
        robot_at=robot_at,
    )
