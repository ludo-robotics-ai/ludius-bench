"""Room walks execute entry and blocked approach plans on the event clock."""

import json
import math
from datetime import timedelta

import pytest
from test_doors import leaf
from test_walk import START, world
from test_walk import sim as corridor_sim

from ludius.house.doors import Door, Doors
from ludius.house.nav import Edge
from ludius.house.places import Anchor, Places, Room
from ludius.scene import Scene
from ludius.simulator.commands import build
from ludius.simulator.engine import BadCommand
from ludius.simulator.room_route import doorsteps, frontier_route, room_route


def sim(tmp_path, w):
    s = corridor_sim(tmp_path, w)
    s.scene = s.scene.model_copy(update={"people": {}})
    return s


def room_world(tmp_path, alternate=False):
    w = world(tmp_path, [])
    points = {
        "hall": [(-2, 0, 0), (-1, 0, 0), (-0.5, 0, 0), (-0.5, 3, 0)],
        "bedroom": [(0.25, 0, 0), (0.5, 0, 0), (1, 0, 0), (0.5, 3, 0)],
    }
    places = Places(
        house_key="k",
        rooms=tuple(
            Room(
                name=r,
                floor_area_m2=10,
                anchors=tuple(
                    Anchor(name=f"floor-{i}", kind="floor", at=p, clear_m=1)
                    for i, p in enumerate(ps)
                ),
            )
            for r, ps in points.items()
        ),
    )
    pairs = [
        ("hall/floor-0", "hall/floor-1"),
        ("hall/floor-1", "hall/floor-2"),
        ("hall/floor-2", "bedroom/floor-0"),
        ("bedroom/floor-0", "bedroom/floor-1"),
        ("bedroom/floor-1", "bedroom/floor-2"),
    ]
    if alternate:
        pairs += [
            ("hall/floor-2", "hall/floor-3"),
            ("hall/floor-3", "bedroom/floor-3"),
            ("bedroom/floor-3", "bedroom/floor-1"),
        ]
    spots = {f"{r}/floor-{i}": p for r, ps in points.items() for i, p in enumerate(ps)}
    edges = tuple(
        Edge(a=min(a, b), b=max(a, b), d_m=math.dist(spots[a], spots[b])) for a, b in pairs
    )
    d = leaf().model_copy(
        update={
            "rooms": ("hall", "bedroom"),
            "approaches": {"hall": "hall/floor-2", "bedroom": "bedroom/floor-0"},
            "reachable": ("hall/floor-2", "bedroom/floor-0"),
        }
    )
    return w.model_copy(
        update={
            "places": places,
            "doors": Doors(house_key="k", leaves=(d,)),
            "nav": w.nav.model_copy(
                update={"edges": edges, "sight_targets": (), "sights": {}, "cover": ()}
            ),
        }
    )


def test_unseen_room_executes_measured_entry_and_nullable_siblings(tmp_path):
    s = sim(tmp_path, room_world(tmp_path))
    s.issue("moveto", {"room": "bedroom", "object": None, "person": None})
    s.advance(START + timedelta(seconds=1))
    assert s.scene.robot.place == "hall"
    assert s.scene.robot.at == "floor-1"
    event = s.advance()
    assert event.output == "success"
    assert (s.scene.robot.place, s.scene.robot.at) == ("bedroom", "floor-1")
    assert s.scene.at == START + timedelta(seconds=2.5)


def test_closed_room_walks_to_frontier_before_failed(tmp_path):
    s = sim(tmp_path, room_world(tmp_path))
    s.scene = s.scene.model_copy(update={"closed_doors": (leaf().id,)})
    s.issue("moveto", {"room": "bedroom"})
    event = s.advance()
    assert (event.output, event.reason) == ("failed", "the way is blocked")
    assert (s.scene.robot.place, s.scene.robot.at) == ("hall", "floor-2")
    assert s.scene.at == START + timedelta(seconds=1.5)


def test_closed_door_uses_open_plan_alternate(tmp_path):
    s = sim(tmp_path, room_world(tmp_path, alternate=True))
    s.scene = s.scene.model_copy(update={"closed_doors": (leaf().id,)})
    s.issue("moveto", {"room": "bedroom"})
    assert "hall/floor-3" in [h[0] for h in s.scene.running[0].hops]
    assert s.advance().output == "success"
    assert s.scene.robot.place == "bedroom"


def test_same_room_does_not_move(tmp_path):
    s = sim(tmp_path, room_world(tmp_path))
    s.issue("moveto", {"room": "hall"})
    assert s.advance().output == "success"
    assert s.scene.robot.at == "floor-0"
    assert s.scene.at == START


def test_room_route_chain_is_immutable(tmp_path):
    s = sim(tmp_path, room_world(tmp_path))
    route = room_route(s.scene, s.world, "bedroom", "hall/floor-0")
    assert isinstance(route.chain, tuple)


def test_frontier_error_names_the_destination_room():
    with pytest.raises(ValueError, match="no route to room 'bedroom'"):
        frontier_route((), (), "hall/floor-0", {"bedroom/floor-0"}, "room 'bedroom'")


@pytest.mark.parametrize(
    "args",
    [
        {},
        {"target": "cup"},
        {"room": ""},
        {"room": "bedroom", "object": "cup"},
        {"object": "  "},
        {"person": None},
    ],
)
def test_exclusive_selectors(args):
    with pytest.raises(ValueError):
        build("moveto", args)


def test_unknown_room_is_domain_refusal(tmp_path):
    s = sim(tmp_path, room_world(tmp_path))
    with pytest.raises(BadCommand):
        s.issue("moveto", {"room": "unknown"})


def test_opening_door_replaces_recorded_remaining_room_plan(tmp_path):
    s = sim(tmp_path, room_world(tmp_path))
    s.scene = s.scene.model_copy(update={"closed_doors": (leaf().id,)})
    s.issue("moveto", {"room": "bedroom"})
    s.advance(START + timedelta(seconds=1))
    s.state_transition(s.scene.model_copy(update={"closed_doors": ()}))
    running = s.scene.running[0]
    assert running.started_at == START
    assert running.outcome == "success"
    assert running.hops[-1][0] == "bedroom/floor-1"
    assert s.advance().output == "success"
    assert s.scene.at == START + timedelta(seconds=2.5)


def test_closing_door_prevents_crossing_and_preserves_stop(tmp_path):
    s = sim(tmp_path, room_world(tmp_path))
    command = s.issue("moveto", {"room": "bedroom"})
    s.advance(START + timedelta(seconds=1))
    s.state_transition(s.scene.model_copy(update={"closed_doors": (leaf().id,)}))
    assert s.scene.running[0].outcome == "failed"
    s.issue("stop", {"command_id": command})
    assert s.advance().output == "success"
    assert s.advance().output == "failed"
    assert s.scene.robot.place == "hall"


def test_person_at_far_door_side_causes_actual_frontier_failure(tmp_path):
    w = room_world(tmp_path)
    s = corridor_sim(tmp_path, w)
    person = s.scene.people["emily"].model_copy(update={"place": "bedroom", "at": "floor-0"})
    s.scene = s.scene.model_copy(update={"people": {"emily": person}})
    s.issue("moveto", {"room": "bedroom"})
    result = s.advance()
    assert (result.output, result.reason) == ("failed", "the way is blocked")
    assert (s.scene.robot.place, s.scene.robot.at) == ("hall", "floor-2")
    assert s.scene.at == START + timedelta(seconds=1.5)


def test_person_in_open_doorway_fails_at_the_door_with_a_reason(tmp_path):
    # #198: Emily opened her door and stood in it; the robot, already at the
    # door, got `failed` with no reason and gave up on an open door.
    s = corridor_sim(tmp_path, room_world(tmp_path), robot_at="floor-2")
    person = s.scene.people["emily"].model_copy(update={"place": "bedroom", "at": "floor-0"})
    s.scene = s.scene.model_copy(update={"people": {"emily": person}})
    s.issue("moveto", {"room": "bedroom"})
    result = s.advance()
    assert (result.output, result.reason) == ("failed", "the way is blocked")
    assert s.scene.at == START


def test_moving_blocker_revises_room_plan(tmp_path):
    s = corridor_sim(tmp_path, room_world(tmp_path))
    p = s.scene.people["emily"].model_copy(update={"place": "bedroom", "at": "floor-0"})
    s.scene = s.scene.model_copy(update={"people": {"emily": p}})
    s.issue("moveto", {"room": "bedroom"})
    s.advance(START + timedelta(seconds=1))
    s.state_transition(
        s.scene.model_copy(update={"people": {"emily": p.model_copy(update={"at": "floor-2"})}})
    )
    assert s.scene.running[0].outcome == "success"
    assert s.advance().output == "success"
    assert s.scene.robot.place == "bedroom"


@pytest.mark.parametrize("yaw", [math.pi / 2, 0.7])
def test_entry_depth_uses_rotated_leaf_geometry(tmp_path, yaw):
    w = room_world(tmp_path)

    def rotate(at):
        x, y, z = at
        return (math.cos(yaw) * x - math.sin(yaw) * y, math.sin(yaw) * x + math.cos(yaw) * y, z)

    places = w.places.model_copy(
        update={
            "rooms": tuple(
                r.model_copy(
                    update={
                        "anchors": tuple(
                            a.model_copy(update={"at": rotate(a.at)}) for a in r.anchors
                        )
                    }
                )
                for r in w.places.rooms
            )
        }
    )
    doors = w.doors.model_copy(
        update={"leaves": tuple(d.model_copy(update={"yaw": yaw}) for d in w.doors.leaves)}
    )
    s = sim(tmp_path, w.model_copy(update={"places": places, "doors": doors}))
    s.issue("moveto", {"room": "bedroom"})
    assert s.advance().output == "success"
    assert s.scene.robot.at == "floor-1"


def test_same_room_pair_alternate_physical_door(tmp_path):
    w = room_world(tmp_path, alternate=True)
    d = w.doors.leaves[0].model_copy(
        update={
            "id": "second",
            "center": (0, 3, 1),
            "approaches": {"hall": "hall/floor-3", "bedroom": "bedroom/floor-3"},
            "reachable": ("hall/floor-3", "bedroom/floor-3"),
        }
    )
    w = w.model_copy(update={"doors": w.doors.model_copy(update={"leaves": (*w.doors.leaves, d)})})
    s = sim(tmp_path, w)
    s.scene = s.scene.model_copy(update={"closed_doors": (leaf().id,)})
    s.issue("moveto", {"room": "bedroom"})
    assert s.advance().output == "success"
    assert s.scene.robot.at == "floor-3"


def test_path_length_beats_euclidean_entrance_distance(tmp_path):
    w = room_world(tmp_path, alternate=True)
    hall = w.places.room("hall")
    hall = hall.model_copy(
        update={
            "anchors": tuple(
                a.model_copy(update={"at": (-10, 0, 0)}) if a.name == "floor-1" else a
                for a in hall.anchors
            )
        }
    )
    w = w.model_copy(
        update={"places": w.places.model_copy(update={"rooms": (hall, w.places.room("bedroom"))})}
    )
    spots = w.spots()
    edges = tuple(
        e.model_copy(update={"d_m": math.dist(spots[e.a], spots[e.b])}) for e in w.nav.edges
    )
    edges += (
        Edge(
            a="hall/floor-0",
            b="hall/floor-3",
            d_m=math.dist(spots["hall/floor-0"], spots["hall/floor-3"]),
        ),
    )
    w = w.model_copy(update={"nav": w.nav.model_copy(update={"edges": edges})})
    s = sim(tmp_path, w)
    s.issue("moveto", {"room": "bedroom"})
    assert "hall/floor-3" in [h[0] for h in s.scene.running[0].hops]
    assert "hall/floor-1" not in [h[0] for h in s.scene.running[0].hops]
    assert s.advance().output == "success"


def test_recorded_replan_replays_pose_without_planning_and_accounts_restart(tmp_path):
    s = sim(tmp_path, room_world(tmp_path))
    s.scene = s.scene.model_copy(update={"closed_doors": (leaf().id,)})
    s.issue("moveto", {"room": "bedroom"})
    s.advance(START + timedelta(seconds=1.25))
    s.state_transition(s.scene.model_copy(update={"closed_doors": ()}))
    rows = [json.loads(line) for line in (tmp_path / "run.jsonl").read_text().splitlines()]
    recorded = Scene.model_validate(
        next(row["scene"] for row in reversed(rows) if row["record"] == "state")
    )
    running = recorded.running[0]
    assert running.started_at == START
    assert running.ends_at == START + timedelta(seconds=2.75)
    reader = build(running.name, running.arguments)
    pose = reader.partway(s.world.topology(recorded), running, START + timedelta(seconds=2.5))
    assert (pose.robot.place, pose.robot.at) == ("bedroom", "floor-0")
    assert s.advance().output == "success"
    assert s.scene.at == running.ends_at


def test_unrelated_speech_finish_tied_with_replanned_room_finish(tmp_path):
    s = sim(tmp_path, room_world(tmp_path))
    s.scene = s.scene.model_copy(update={"closed_doors": (leaf().id,)})
    walk = s.issue("moveto", {"room": "bedroom"})
    s.advance(START + timedelta(seconds=0.1))
    voice = s.issue("say", {"text": "One two three four five six"})
    s.advance(START + timedelta(seconds=1))
    s.state_transition(s.scene.model_copy(update={"closed_doors": ()}))
    first = s.advance()
    assert first.command_id == voice
    assert first.time == START + timedelta(seconds=2.5)
    assert s.advance().command_id == walk


def test_visible_selectors_filter_matcher_domain_and_cache_digest(tmp_path):
    s = corridor_sim(tmp_path, world(tmp_path, ["sofa", "person"]))
    s.issue("moveto", {"object": "anything"})
    assert s.advance().output == "success"
    s.issue("moveto", {"person": "anything"})
    assert s.advance().output == "success"
    rows = [json.loads(line) for line in (tmp_path / "run.jsonl").read_text().splitlines()]
    resolutions = [row for row in rows if row["record"] == "resolution"]
    assert len(resolutions) == 2
    assert resolutions[0]["resolution"]["ids"] == ["SofaFactory(1).spawn_asset(1)"]
    assert resolutions[1]["resolution"]["ids"] == ["emily"]
    assert resolutions[0]["resolution"]["digest"] != resolutions[1]["resolution"]["digest"]


def test_passage_change_between_stop_and_cut_cannot_resurrect_finish(tmp_path):
    s = sim(tmp_path, room_world(tmp_path))
    s.scene = s.scene.model_copy(update={"closed_doors": (leaf().id,)})
    walk = s.issue("moveto", {"room": "bedroom"})
    s.advance(START + timedelta(seconds=1))
    s.issue("stop", {"command_id": walk})
    assert s.advance().command == "stop"
    s.state_transition(s.scene.model_copy(update={"closed_doors": ()}))
    assert s.advance().output == "failed"
    assert s.advance(START + timedelta(seconds=10)) is None
    assert s.scene.running == ()


def test_pending_stop_prevents_passage_replan_before_stop_finishes(tmp_path):
    s = sim(tmp_path, room_world(tmp_path))
    s.scene = s.scene.model_copy(update={"closed_doors": (leaf().id,)})
    walk = s.issue("moveto", {"room": "bedroom"})
    original = next(command for command in s.scene.running if command.command_id == walk)
    s.issue("stop", {"command_id": walk})

    s.state_transition(s.scene.model_copy(update={"closed_doors": ()}))

    pending = next(command for command in s.scene.running if command.command_id == walk)
    assert pending == original
    rows = [json.loads(line) for line in (tmp_path / "run.jsonl").read_text().splitlines()]
    assert not any(row.get("record") == "command_replanned" for row in rows)
    assert s.advance().command == "stop"
    stopped = s.advance()
    assert (stopped.command_id, stopped.output) == (walk, "failed")


def test_open_plan_entry_chooses_free_interior_anchor(tmp_path):
    w = room_world(tmp_path)
    hall = w.places.room("hall")
    hall = hall.model_copy(
        update={
            "anchors": tuple(
                a.model_copy(update={"at": (-0.25, 0, 0)}) if a.name == "floor-2" else a
                for a in hall.anchors
            )
        }
    )
    w = w.model_copy(
        update={"places": w.places.model_copy(update={"rooms": (hall, w.places.room("bedroom"))})}
    )
    w = w.model_copy(update={"doors": Doors(house_key="k", leaves=())})
    s = corridor_sim(tmp_path, w)
    p = s.scene.people["emily"].model_copy(update={"place": "bedroom", "at": "floor-1"})
    s.scene = s.scene.model_copy(update={"people": {"emily": p}})
    s.issue("moveto", {"room": "bedroom"})
    assert s.advance().output == "success"
    assert (s.scene.robot.place, s.scene.robot.at) == ("bedroom", "floor-0")


def test_scene_transition_without_room_walk_builds_no_walk_graph(tmp_path, monkeypatch):
    def fail(*_):
        raise AssertionError("walk graph built")

    s = sim(tmp_path, room_world(tmp_path))
    s.issue("say", {"text": "Hello"})
    monkeypatch.setattr("ludius.simulator.topology.Topology.movement_edges", fail)
    s.state_transition(s.scene)
    assert s.advance().output == "success"


def test_direct_scene_transition_logs_room_replan_runtime_error(tmp_path, monkeypatch):
    class BrokenCommand:
        # `replan` is the entry point a state transition asks a running walk
        # through — for a room walk it plans again from scratch, and for one
        # planned against a body it re-measures that body.
        def replan(self, scene, world, running):
            raise RuntimeError("replan broke")

    s = sim(tmp_path, room_world(tmp_path))
    s.scene = s.scene.model_copy(update={"closed_doors": (leaf().id,)})
    s.issue("moveto", {"room": "bedroom"})
    s.advance(START + timedelta(seconds=1))
    # The reader is built once at issue and kept, so the seam is the engine's
    # lookup of it, not `build`.
    monkeypatch.setattr(
        "ludius.simulator.engine.Simulator._reader", lambda self, running: BrokenCommand()
    )

    with pytest.raises(RuntimeError, match="replan broke"):
        s.state_transition(s.scene.model_copy(update={"closed_doors": ()}))

    rows = [json.loads(line) for line in (tmp_path / "run.jsonl").read_text().splitlines()]
    failures = [row for row in rows if row.get("record") == "runtime_error"]
    assert len(failures) == 1
    assert failures[0]["operation"] == "state_transition"


@pytest.mark.parametrize("closed", [False, True])
def test_doorstep_from_outside_waits_without_crossing_or_knocking(tmp_path, closed):
    s = sim(tmp_path, room_world(tmp_path))
    if closed:
        s.scene = s.scene.model_copy(update={"closed_doors": (leaf().id,)})
    s.issue("moveto", {"room": "bedroom-doorstep"})
    assert all(h[0].startswith("hall/") for h in s.scene.running[0].hops)
    assert s.advance().output == "success"
    assert (s.scene.robot.place, s.scene.robot.at) == ("hall", "floor-2")
    assert s.scene.at == START + timedelta(seconds=1.5)


def test_doorstep_from_inside_stays_inside_facing_the_door(tmp_path):
    # Walking out of the room's depth, the last hop already heads for the
    # door; the bedroom has no anchor on the door's side of floor-0, so the
    # facing is the one as square to the door as the room allows, and the
    # knock lands on the closed door from inside.
    s = sim(tmp_path, room_world(tmp_path))
    robot = s.scene.robot.model_copy(
        update={"place": "bedroom", "at": "floor-2", "facing": "floor-1"}
    )
    s.scene = s.scene.model_copy(update={"robot": robot})
    s.issue("moveto", {"room": "bedroom-doorstep"})
    assert all(h[0].startswith("bedroom/") for h in s.scene.running[0].hops)
    assert s.advance().output == "success"
    assert (s.scene.robot.place, s.scene.robot.at) == ("bedroom", "floor-0")
    assert s.scene.robot.facing == "floor-3"
    s.scene = s.scene.model_copy(update={"closed_doors": (leaf().id,)})
    s.issue("knock", {})
    assert s.advance().output == "success"


def test_doorsteps_are_rooms_behind_an_interior_door_but_the_hub(tmp_path):
    w = room_world(tmp_path)
    assert doorsteps(w) == {"hall-doorstep": "hall", "bedroom-doorstep": "bedroom"}
    hub = Door.model_validate(
        {
            **leaf().model_dump(),
            "rooms": ("living-room", "bedroom"),
            "approaches": {"living-room": "living-room/floor-0", "bedroom": "bedroom/floor-0"},
            "reachable": ("living-room/floor-0", "bedroom/floor-0"),
        }
    )
    carved = Door.model_validate(
        {
            **leaf().model_dump(),
            "id": "carved",
            "rooms": ("entrance", "bedroom"),
            "approaches": {"entrance": "entrance/floor-0", "bedroom": "bedroom/floor-0"},
            "reachable": ("entrance/floor-0", "bedroom/floor-0"),
        }
    )
    front = Door.model_validate(
        {
            **leaf().model_dump(),
            "id": "front",
            "rooms": ("hall", None),
            "approaches": {"hall": "hall/floor-2"},
            "reachable": ("hall/floor-2",),
        }
    )
    w = w.model_copy(update={"doors": Doors(house_key="k", leaves=(hub, carved, front))})
    assert doorsteps(w) == {"bedroom-doorstep": "bedroom"}
    s = sim(tmp_path, w)
    with pytest.raises(KeyError, match="no room 'hall-doorstep'"):
        build("moveto", {"room": "hall-doorstep"}).plan(s.scene, s.world)


def test_moveto_takes_exactly_one_selector():
    with pytest.raises(ValueError, match="exactly one"):
        build("moveto", {"room": "bedroom", "person": "emily"})


def test_doorstep_approach_blocked_by_person_stops_before_them(tmp_path):
    s = corridor_sim(tmp_path, room_world(tmp_path))
    person = s.scene.people["emily"].model_copy(update={"place": "hall", "at": "floor-2"})
    s.scene = s.scene.model_copy(update={"people": {"emily": person}})
    s.issue("moveto", {"room": "bedroom-doorstep"})
    assert s.advance().output == "failed"
    assert (s.scene.robot.place, s.scene.robot.at) == ("hall", "floor-1")


def test_doorstep_from_outside_ends_facing_the_door_so_a_knock_lands(tmp_path):
    # Coming down the hall from the north, the last hop points south, past
    # the door; the walk still ends turned to it, which is the facing `knock`
    # reads. The way through the bedroom is open and never taken. The hall
    # has no anchor within 45 degrees of the door, and the knock still lands.
    s = sim(tmp_path, room_world(tmp_path, alternate=True))
    robot = s.scene.robot.model_copy(update={"place": "hall", "at": "floor-3", "facing": "floor-2"})
    s.scene = s.scene.model_copy(update={"robot": robot})
    s.issue("moveto", {"room": "bedroom-doorstep"})
    assert [h[0] for h in s.scene.running[0].hops] == ["hall/floor-3", "hall/floor-2"]
    assert s.advance().output == "success"
    assert s.scene.robot.facing == "floor-3"
    s.scene = s.scene.model_copy(update={"closed_doors": (leaf().id,)})
    s.issue("knock", {})
    assert s.advance().output == "success"


def open_kitchen_world(tmp_path):
    """The Emily house's shape: the living room is two pieces joined only
    across the open kitchen floor, the kitchen's one door opens into a store,
    and the store's far side is open to the living room's far piece."""
    w = world(tmp_path, [])
    points = {
        "living": [(-1.5, -2, 0), (-1.5, 2, 0)],
        "kitchen": [(-0.5, 0, 0), (-1.5, 0, 0)],
        "store": [(0.5, 0, 0), (0.5, 2, 0)],
    }
    places = Places(
        house_key="k",
        rooms=tuple(
            Room(
                name=r,
                floor_area_m2=10,
                anchors=tuple(
                    Anchor(name=f"floor-{i}", kind="floor", at=p, clear_m=1)
                    for i, p in enumerate(ps)
                ),
            )
            for r, ps in points.items()
        ),
    )
    pairs = [
        ("living/floor-0", "kitchen/floor-1"),
        ("kitchen/floor-1", "living/floor-1"),
        ("kitchen/floor-1", "kitchen/floor-0"),
        ("kitchen/floor-0", "store/floor-0"),
        ("living/floor-1", "store/floor-1"),
        ("store/floor-1", "store/floor-0"),
    ]
    spots = {f"{r}/floor-{i}": p for r, ps in points.items() for i, p in enumerate(ps)}
    edges = tuple(
        Edge(a=min(a, b), b=max(a, b), d_m=math.dist(spots[a], spots[b])) for a, b in pairs
    )
    d = leaf().model_copy(
        update={
            "rooms": ("kitchen", "store"),
            "approaches": {"kitchen": "kitchen/floor-0", "store": "store/floor-0"},
            "reachable": ("kitchen/floor-0", "store/floor-0"),
        }
    )
    return w.model_copy(
        update={
            "places": places,
            "doors": Doors(house_key="k", leaves=(d,)),
            "nav": w.nav.model_copy(
                update={"edges": edges, "sight_targets": (), "sights": {}, "cover": ()}
            ),
        }
    )


def test_doorstep_walks_the_open_side_of_its_room_but_never_its_door(tmp_path):
    # Through the kitchen door is 4.2 m; the doorstep walk crosses the open
    # kitchen floor and goes round through the store's open side, 8.5 m.
    s = sim(tmp_path, open_kitchen_world(tmp_path))
    robot = s.scene.robot.model_copy(
        update={"place": "living", "at": "floor-0", "facing": "floor-1"}
    )
    s.scene = s.scene.model_copy(update={"robot": robot})
    s.issue("moveto", {"room": "kitchen-doorstep"})
    assert [h[0] for h in s.scene.running[0].hops] == [
        "living/floor-0",
        "kitchen/floor-1",
        "living/floor-1",
        "store/floor-1",
        "store/floor-0",
    ]
    assert s.advance().output == "success"
    assert (s.scene.robot.place, s.scene.robot.at) == ("store", "floor-0")
