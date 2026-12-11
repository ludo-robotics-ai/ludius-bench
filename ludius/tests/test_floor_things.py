"""A thing resting on a floor spot: placed by an episode, in everybody's way."""

from __future__ import annotations

from datetime import date

import pytest
import yaml
from character_fixtures import scene_with, two_room_world

from ludius.episodes import SetupError, compose
from ludius.episodes.model import Episode
from ludius.episodes.reactions import MoveAction
from ludius.house.places import Anchor, Places, Room
from ludius.people.model import Person
from ludius.scene import ThingInScene
from ludius.simulator.character_actions import apply
from ludius.simulator.topology import movement_key

BOX = {"box-0": ThingInScene(kind="box", place="hall", at="floor-3")}


def _episode(at: str) -> Episode:
    return Episode.model_validate(
        yaml.safe_load(
            f"""
id: clutter
rules: []
norms: []
requires: []
yields: []
people:
  - {{person: emily, at: "+0d 08:00-09:00", occupation: home}}
setup:
  robot: {{place: hall, at: floor-0, facing: emily}}
  people:
    emily: {{place: hall, at: floor-1}}
  things:
    - {{kind: box, place: hall, at: {at}}}
user_models: {{}}
"""
        )
    )


def _hall() -> Places:
    floors = tuple(
        Anchor(name=f"floor-{i}", kind="floor", at=(1.0 * i, 0.0, 0.0), clear_m=0.9)
        for i in range(3)
    )
    seat = Anchor(
        name="seat-0",
        kind="seat",
        at=(0.0, 1.0, 0.45),
        clear_m=0.0,
        facing=(0.0, -1.0),
        source="SimpleSofaFactory(1).spawn_asset(1)",
    )
    return Places(
        house_key="k", rooms=(Room(name="hall", floor_area_m2=9.0, anchors=(*floors, seat)),)
    )


def _compose(at: str):
    cast = {
        "emily": Person(name="emily", avatar="Female_Adult_01", identity="Emily, who lives here.")
    }
    return compose(_episode(at), cast, _hall(), date(2026, 8, 24), "mon", legible_m=1.52)


def test_an_episode_rests_a_thing_on_a_free_floor_spot():
    scene = _compose("floor-2")
    assert scene.things["box-0"].at == "floor-2"


@pytest.mark.parametrize(
    ("at", "why"), [("floor-1", "where emily stands"), ("seat-0", "seat spot")]
)
def test_a_floor_spot_someone_stands_on_or_a_seat_is_refused(at, why):
    with pytest.raises(SetupError, match=why):
        _compose(at)


def test_a_scene_refuses_a_thing_under_a_body():
    with pytest.raises(ValueError, match="where emily stands"):
        scene_with({"box-0": ThingInScene(kind="box", place="hall", at="floor-1")})


def test_only_a_thing_on_the_floor_changes_the_walks():
    bare = scene_with()
    shelved = scene_with({"box-0": ThingInScene(kind="box", place="hall", at="surface-0")})
    assert movement_key(shelved) == movement_key(bare)
    assert movement_key(scene_with(BOX)) != movement_key(bare)


def test_nobody_steps_onto_a_box(tmp_path):
    world = two_room_world(tmp_path)
    assert "hall/floor-3" not in world.topology(scene_with(BOX)).free_floor()
    moved, _ = apply(MoveAction(kind="move", near="robot"), "emily", scene_with(BOX), world)
    assert moved.people["emily"].at != "floor-3"
