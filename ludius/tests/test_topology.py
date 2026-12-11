"""A topology is bound to the scene it was asked about; only the floor is shared.

`World.topology(scene)` keeps one floor per `movement_key` — who stands where,
who lies where, which doors are shut — and hands it out under a fresh topology
for every scene asked. The first version cached the whole topology under that
key, so a scene that differed only in where the robot stood, or in what its
hand held, was answered from the first scene seen with the key: a character's
move could be offered the spot the robot had since stepped onto. These pin the
split.
"""

from __future__ import annotations

import pytest
from character_fixtures import emily, scene_with, two_room_world

from ludius.scene import ThingInScene
from ludius.simulator.topology import movement_key
from ludius.simulator.world import RECENT, _keep_recent, _recall


def test_the_floor_is_shared_and_the_topology_is_not(tmp_path) -> None:
    world = two_room_world(tmp_path)
    first = scene_with(people={"emily": emily(at="floor-1")}, robot_at="floor-0")
    moved = first.model_copy(update={"robot": first.robot.model_copy(update={"at": "floor-2"})})
    assert movement_key(first) == movement_key(moved)

    a, b = world.topology(first), world.topology(moved)
    assert a.floor is b.floor
    assert a is not b
    assert "hall/floor-0" not in a.free_floor()
    assert "hall/floor-0" in b.free_floor()
    assert "hall/floor-2" not in b.free_floor()


def test_a_new_key_is_a_new_floor(tmp_path) -> None:
    world = two_room_world(tmp_path)
    first = scene_with(people={"emily": emily(at="floor-1")}, robot_at="floor-0")
    stepped = scene_with(people={"emily": emily(at="floor-2")}, robot_at="floor-0")
    assert world.topology(first).floor is not world.topology(stepped).floor
    assert world.topology(first).occupied == frozenset({"hall/floor-1"})
    assert world.topology(stepped).occupied == frozenset({"hall/floor-2"})


def test_the_caches_keep_what_was_asked_lately() -> None:
    """`_keep_recent` and `_recall` are the floor and navigation caches'
    whole policy: bounded at `RECENT`, evicting the least recently used. A
    read moves an entry to the recent end, so an entry asked again outlives
    one inserted later and never asked."""
    cache: dict = {}
    for i in range(RECENT):
        _keep_recent(cache, i, f"v{i}")
    assert list(cache) == list(range(RECENT))

    # Asked again, 0 is now the most recent; inserting past the bound evicts
    # 1, the least recently used, and keeps 0.
    assert _recall(cache, 0) == "v0"
    _keep_recent(cache, RECENT, "new")
    assert len(cache) == RECENT
    assert 1 not in cache
    assert 0 in cache and RECENT in cache
    assert list(cache)[-2:] == [0, RECENT]

    # A miss is None and changes nothing.
    assert _recall(cache, "absent") is None
    assert len(cache) == RECENT


def test_reach_reads_the_present_hand(tmp_path) -> None:
    """The floor is shared across scenes that differ only in what a hand
    holds; the arm's reach must not be. A cup picked up between two questions
    is out of the second's answer."""
    world = two_room_world(tmp_path)
    resting = scene_with(
        {"cup-0": ThingInScene(kind="cup", place="hall", at="surface-0")},
        people={"emily": emily(at="floor-1")},
        robot_at="floor-2",
    )
    held = scene_with(
        {"cup-0": ThingInScene(kind="cup", place=None, at=None)},
        people={"emily": emily(at="floor-1")},
        robot_at="floor-2",
        holding={"right": "cup-0"},
    )
    assert movement_key(resting) == movement_key(held)
    at_rest = world.topology(resting).within_arms_reach("hall/floor-2", ["cup-0"])
    assert [name for _, name, _ in at_rest] == ["cup-0"]
    assert world.topology(held).within_arms_reach("hall/floor-2", ["cup-0"]) == []


def test_in_view_passes_over_whoever_is_out(tmp_path) -> None:
    """The matcher lists people who are out, so a described person can name an
    absent one beside the one in view; the walk goes to the one in view. A
    thing goes where the hand holding it went. Absent names alone still refuse,
    saying who is out."""
    world = two_room_world(tmp_path)
    scene = scene_with(
        {"cup-0": ThingInScene(kind="cup", place=None, at=None)},
        people={
            "emily": emily(at="floor-1"),
            "bob": emily(place=None, at=None, occupation="out", holding={"right": "cup-0"}),
        },
        robot_at="floor-2",
    )
    topology = world.topology(scene)
    seen = topology.in_view("hall/floor-2", ["bob", "cup-0", "emily"])
    assert [name for _, name, _ in seen] == ["emily"]
    with pytest.raises(ValueError, match="bob is not in the house"):
        topology.in_view("hall/floor-2", ["bob"])
