from datetime import timedelta

import pytest
from test_doors import leaf
from test_walk import START, sim, world

from ludius.house.doors import Doors
from ludius.house.nav import pack_card_sight_samples
from ludius.house.objects import FurnitureCard
from ludius.simulator.commands import KNOCK_SECONDS
from ludius.simulator.engine import BadCommand, ResourceHeld


def setup(tmp_path):
    w = world(tmp_path, [])
    door = leaf().model_copy(
        update={
            "rooms": ("hall", "bedroom"),
            "center": (0.5, 0.0, 1.0),
            "reachable": ("hall/floor-0", "bedroom/floor-0"),
            "approaches": {"hall": "hall/floor-0", "bedroom": "bedroom/floor-0"},
        }
    )
    w = w.model_copy(update={"doors": Doors(house_key="k", leaves=(door,))})
    targets = tuple(t for t in w.nav.sight_targets if t.startswith("hall/"))
    w = w.model_copy(
        update={
            "nav": w.nav.model_copy(
                update={
                    "sight_targets": targets,
                    "sights": {k: format((1 << len(targets)) - 1, "x") for k in w.nav.sights},
                }
            )
        }
    )
    s = sim(tmp_path, w)
    s.scene = s.scene.model_copy(update={"closed_doors": (door.id,)})
    return s


def add_visible_card(s, card, clear_samples):
    targets = (*s.world.nav.sight_targets, card.id)
    s.world = s.world.model_copy(
        update={
            "nav": s.world.nav.model_copy(
                update={
                    "sight_targets": targets,
                    "sights": {
                        spot: format(int(bits, 16) | (1 << (len(targets) - 1)), "x")
                        for spot, bits in s.world.nav.sights.items()
                    },
                    "card_sight_targets": (card.id,),
                    "card_sight_samples": pack_card_sight_samples(
                        {spot: {card.id: clear_samples} for spot in s.world.nav.sights},
                        (card.id,),
                    ),
                }
            ),
            "objects": s.world.objects.model_copy(update={"cards": (*s.world.objects.cards, card)}),
        }
    )


def test_knock_span_resources_and_stable_scene(tmp_path):
    s = setup(tmp_path)
    cid = s.issue("knock", {})
    assert s.scene.running[0].door_id == leaf().id
    with pytest.raises(ResourceHeld):
        s.issue("moveto", {"object": "anything"})
    with pytest.raises(ResourceHeld):
        s.issue("pickup", {"target": "anything"})
    before = s.scene.robot
    assert s.advance(until=START + timedelta(seconds=0.75)) is None
    assert s.scene.robot == before and s.scene.closed_doors == (leaf().id,)
    result = s.advance()
    assert result.command_id == cid and result.output == "success"
    assert result.time == START + timedelta(seconds=KNOCK_SECONDS)


def test_stopped_knock_never_succeeds(tmp_path):
    s = setup(tmp_path)
    cid = s.issue("knock", {})
    s.issue("stop", {"command_id": cid})
    results = []
    while (ev := s.advance()) is not None:
        if getattr(ev, "command_id", None) == cid:
            results.append(ev.output)
    assert results == ["failed"]


def test_open_door_fails_and_obsolete_room_argument_refuses(tmp_path):
    s = setup(tmp_path)

    with pytest.raises(BadCommand, match="Extra inputs"):
        s.issue("knock", {"room_id": "kitchen"})
    s.scene = s.scene.model_copy(update={"closed_doors": ()})
    s.issue("knock", {})
    result = s.advance()
    assert (result.output, result.reason) == ("failed", "no closed door here")


@pytest.mark.parametrize(("facing", "knocked"), [("floor-1", "front"), ("surface-1", "behind")])
def test_the_facing_chooses_among_doors_in_reach(tmp_path, facing, knocked):
    # Two closed doors within reach of floor-0, the one behind it nearer.
    # Facing down the corridor it knocks on the door ahead. No spot of the
    # corridor lies behind floor-0, so the turn toward the door there is the
    # one that points least away from it (surface-1): turned so, the nearer
    # door behind it is the one faced.
    s = setup(tmp_path)
    front = s.world.doors.leaves[0].model_copy(update={"id": "front"})
    behind = front.model_copy(update={"id": "behind", "center": (-0.2, 0.125, 1.0)})
    s.world = s.world.model_copy(update={"doors": Doors(house_key="k", leaves=(front, behind))})
    robot = s.scene.robot.model_copy(update={"facing": facing})
    s.scene = s.scene.model_copy(update={"robot": robot, "closed_doors": ("front", "behind")})
    s.issue("knock", {})
    assert s.scene.running[0].door_id == knocked


def test_knock_without_a_facing_direction_returns_failed(tmp_path):
    s = setup(tmp_path)
    s.scene = s.scene.model_copy(
        update={"robot": s.scene.robot.model_copy(update={"facing": s.scene.robot.at})}
    )
    command_id = s.issue("knock", {})
    result = s.advance()
    assert result.command_id == command_id
    assert result.output == "failed"
    assert result.time == START


def test_closed_state_filters_walk_edges_and_visibility(tmp_path):
    s = setup(tmp_path)
    nav = s.world.navigation(s.scene)
    assert not nav.sees("hall/floor-0", "hall/floor-4")
    assert not any(e.a == "hall/floor-0" and e.b == "hall/floor-2" for e in nav.edges)
    s.scene = s.scene.model_copy(update={"closed_doors": ()})
    assert s.world.navigation(s.scene).sees("hall/floor-0", "hall/floor-4")


def test_closed_door_blocks_what_is_behind_it_but_remains_visible(tmp_path):
    s = setup(tmp_path)
    door = s.world.doors.leaves[0]
    card = FurnitureCard(
        id=door.id,
        kind="door",
        room="hall",
        box_lo=(0.45, -0.5, 0.0),
        box_hi=(0.55, 0.5, 2.0),
        against_wall=False,
    )
    add_visible_card(s, card, 0x3F)

    nav = s.world.navigation(s.scene)
    assert nav.sees("hall/floor-0", door.id)
    assert not nav.sees("hall/floor-0", "hall/floor-4")


def test_closed_door_keeps_a_card_visible_through_its_original_clear_sample(tmp_path):
    s = setup(tmp_path)
    card = FurnitureCard(
        id="wide-card",
        kind="cabinet",
        room="hall",
        box_lo=(1.4, -5.0, 0.0),
        box_hi=(1.6, 5.0, 2.0),
        against_wall=False,
    )
    add_visible_card(s, card, 1 << 2)

    assert s.world.navigation(s.scene).sees("hall/floor-0", card.id)


def test_closed_door_ignores_samples_that_static_geometry_had_already_blocked(tmp_path):
    s = setup(tmp_path)
    card = FurnitureCard(
        id="offset-card",
        kind="cabinet",
        room="hall",
        box_lo=(1.4, -5.0, 0.0),
        box_hi=(1.6, 11.0, 2.0),
        against_wall=False,
    )
    add_visible_card(s, card, 1 << 2)

    assert not s.world.navigation(s.scene).sees("hall/floor-0", card.id)


def test_door_opening_during_knock_prevents_success(tmp_path):
    s = setup(tmp_path)
    cid = s.issue("knock", {})
    assert s.advance(until=START + timedelta(seconds=0.75)) is None
    s.scene = s.scene.model_copy(update={"closed_doors": ()})
    result = s.advance()
    assert result.command_id == cid
    assert result.time == START + timedelta(seconds=KNOCK_SECONDS)
    assert result.output == "failed"


@pytest.mark.parametrize("center", [(-0.3, 0.125, 1.0), (0.125, 0.8, 1.0), (3.0, 0.125, 1.0)])
def test_no_reachable_front_door_returns_failed_without_knock_stimulus(tmp_path, center):
    import json

    s = setup(tmp_path)
    door = s.world.doors.leaves[0].model_copy(update={"center": center})
    s.world = s.world.model_copy(
        update={"doors": s.world.doors.model_copy(update={"leaves": (door,)})}
    )
    before = s.scene.robot
    cid = s.issue("knock", {})
    result = s.advance()
    assert result.command_id == cid and result.output == "failed"
    assert result.time == START
    assert s.scene.robot == before and s.scene.closed_doors == (door.id,)
    records = [json.loads(line) for line in (tmp_path / "run.jsonl").read_text().splitlines()]
    assert not any(r.get("kind") == "robot_knock_finished" for r in records)


@pytest.mark.parametrize("deep", [False, True])
def test_world_copy_recomputes_navigation_after_geometry_update(tmp_path, deep):
    s = setup(tmp_path)
    original = s.world.navigation(s.scene)
    assert not original.sees("hall/floor-0", "hall/floor-4")
    moved = s.world.doors.leaves[0].model_copy(update={"center": (100.0, 100.0, 1.0)})
    copied = s.world.model_copy(
        update={"doors": s.world.doors.model_copy(update={"leaves": (moved,)})}, deep=deep
    )
    assert copied.navigation(s.scene).sees("hall/floor-0", "hall/floor-4")
    assert copied.navigation(s.scene).edges == s.world.nav.edges
    assert s.world.navigation(s.scene) == original
