"""The commands that move the robot: search, moveto, and stopping a walk.

Driven on a hand-built world — a straight corridor of spots, one sofa card at
the far end, one cup on a surface halfway — with the matcher answered by a
recorded post. Nothing here opens a `.blend` or a network.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest
from matcher_stub import answer
from sights import open_sights

from ludius.house.body import ROBOT_EYE_M
from ludius.house.doors import Doors
from ludius.house.nav import Nav, NavGrid, walk_edges
from ludius.house.objects import FurnitureCard, Objects
from ludius.house.places import Anchor, Places, Room
from ludius.scene import PersonInScene, RobotInScene, Scene, ThingInScene
from ludius.simulator.engine import BadCommand, Simulator
from ludius.simulator.log import RunLog
from ludius.simulator.world import World
from ludius.things import ThingKind
from ludius.things.looks import KindLook

START = datetime(2026, 8, 24, 8, 0)
END = datetime(2026, 8, 24, 9, 0)

# A corridor: eight floor spots half a metre apart, a surface spot beside the
# fifth, all in one room.
N = 8


def corridor() -> tuple[Places, Nav]:
    anchors = [
        Anchor(name=f"floor-{i}", kind="floor", at=(0.125 + 0.5 * i, 0.125, 0.0), clear_m=0.9)
        for i in range(N)
    ]
    # Three surface spots: one above floor-4, and a pair symmetric about it —
    # what a pickup's nearest-with-ties-on-the-name rule is exercised against.
    for i, x in enumerate((2.125, 1.625, 2.625)):
        anchors.append(
            Anchor(
                name=f"surface-{i}",
                kind="surface",
                at=(x, 0.625, 0.8),
                clear_m=0.2,
                source="SimpleDeskFactory(1).spawn_asset(1)",
            )
        )
    places = Places(
        house_key="k",
        rooms=(Room(name="hall", floor_area_m2=20.0, anchors=tuple(anchors)),),
    )
    grid = NavGrid(
        x0=0.0,
        y0=0.0,
        step=0.25,
        nx=24,
        ny=4,
        walk=tuple(["1" * 24] * 4),
    )
    spots = {f"hall/{a.name}": a.at for a in anchors if a.kind == "floor"}
    edges = walk_edges(grid, spots)
    # The corridor has no occluders, so the truthful sight table is the full
    # one — over every anchor and every card id a corridor test ever matches.
    sight_targets, sights = open_sights(
        spots,
        [f"hall/{a.name}" for a in anchors]
        + [
            "SofaFactory(1).spawn_asset(1)",
            "ShelfFactory(1).spawn_asset(1)",
            "SimpleDeskFactory(1).spawn_asset(1)",
            "LampFactory(1).spawn_asset(1)",
        ],
    )
    nav = Nav(
        house_key="k",
        sight_m=1.0,
        eye_m=ROBOT_EYE_M,
        grid=grid,
        edges=edges,
        cover=("hall/floor-7", "hall/floor-3"),
        sight_targets=sight_targets,
        sights=sights,
        card_sight_targets=(),
        card_sight_samples={},
    )
    return places, nav


def furniture() -> Objects:
    return Objects(
        house_key="k",
        looks_model="gpt-4o-mini",
        looks_prompt=1,
        cards=(
            FurnitureCard(
                id="SofaFactory(1).spawn_asset(1)",
                kind="sofa",
                room="hall",
                box_lo=(3.4, 0.4, 0.0),
                box_hi=(4.4, 0.9, 1.0),
                against_wall=False,
                looks="A low grey fabric sofa.",
            ),
            # The desk every corridor surface spot rests on: a thing on it is
            # listed as "on the desk", the way a baked house lists it.
            FurnitureCard(
                id="SimpleDeskFactory(1).spawn_asset(1)",
                kind="desk",
                room="hall",
                box_lo=(1.5, 0.5, 0.0),
                box_hi=(2.75, 0.75, 0.8),
                against_wall=False,
                looks="A pale laminate desk.",
            ),
        ),
    )


def recorded(kinds: list[str]):
    """Answers the way the model does since prompt v2: with the numbers of
    every catalogue line whose kind column is one of `kinds`."""

    def post(payload):
        picks = []
        for line in payload["messages"][0]["content"].splitlines():
            parts = line.split(" | ", 2)
            if len(parts) == 3 and parts[0].strip().isdigit() and parts[1] in kinds:
                picks.append(int(parts[0]))
        return answer(picks)

    return post


def world(tmp_path, kinds: list[str]) -> World:
    places, nav = corridor()
    return World(
        doors=Doors(house_key="k", leaves=()),
        door_swings={},
        places=places,
        nav=nav,
        objects=furniture(),
        thing_kinds={"cup": ThingKind(footprint_m=(0.1, 0.1), height_m=0.1)},
        kind_looks={"cup": KindLook(label="cup", looks="A plain white ceramic cup.")},
        resolutions_path=tmp_path / "resolutions.json",
        cache_dir=tmp_path / "cache",
        post=recorded(kinds),
    )


def sim(
    tmp_path, w: World, things=None, robot_at="floor-0", holding=None, people=None
) -> Simulator:
    if people is None:
        people = {
            "emily": PersonInScene(
                avatar="Female_Adult_01",
                place="hall",
                at="floor-1",
                posture="standing",
                mood="neutral",
                occupation="home",
            )
        }
    scene = Scene(
        at=START,
        house_key="k",
        robot=RobotInScene(place="hall", at=robot_at, facing="floor-1", holding=holding or {}),
        people=people,
        things=things or {},
    )
    made = Simulator(scene, END, {}, RunLog(tmp_path / "run.jsonl", {"scenario": "test"}), world=w)
    return made


# -- search ------------------------------------------------------------------------


def test_search_stops_at_the_first_spot_that_sees_the_sofa(tmp_path) -> None:
    s = sim(tmp_path, world(tmp_path, ["sofa"]))
    s.issue("search", {"object": "the sofa", "room": "hall"})
    result = s.advance()
    assert result.command == "search" and result.output == "success"
    # A 1 m sofa is identifiable from ~19 m: the very first spot sees it, so no
    # time passes beyond the zero-length walk — but the robot has turned towards
    # what it found: from floor-0 the sofa's bearing is 7.9°, and surface-2 at
    # 11.3° is the room's anchor nearest that bearing.
    assert s.scene.robot.at == "floor-0"
    assert s.scene.robot.facing == "surface-2"
    assert s.scene.at == START


def test_search_for_a_small_thing_walks_and_time_passes(tmp_path) -> None:
    things = {"cup-0": ThingInScene(kind="cup", place="hall", at="surface-0")}
    s = sim(tmp_path, world(tmp_path, ["cup"]), things=things)
    s.issue("search", {"object": "the cup", "room": "hall"})
    result = s.advance()
    assert result.output == "success"
    # The 0.1 m cup is identifiable within ~1.9 m; the robot had to walk.
    assert s.scene.robot.at != "floor-0"
    assert s.scene.at > START


def test_search_for_nothing_walks_the_whole_patrol_and_fails(tmp_path) -> None:
    s = sim(tmp_path, world(tmp_path, []))
    s.issue("search", {"object": "the coffee machine", "room": "hall"})
    result = s.advance()
    assert result.output == "not_found"
    # The measured radius at floor-5 covers the corridor's far end.
    assert s.scene.robot.at == "floor-5"
    assert (s.scene.at - START).total_seconds() == 2.5


def test_a_reading_mid_walk_shows_the_last_spot_reached(tmp_path) -> None:
    # A say runs beside the walk (voice is free while the legs are busy) and
    # its finish stops the clock mid-walk; the reading applied at that instant
    # is the walk's partway answer.
    s = sim(tmp_path, world(tmp_path, ["sofa"]))
    s.issue("moveto", {"object": "the sofa"})  # 3.5 m, 3.5 s
    s.issue("say", {"text": "one two three four five"})  # 2.0 s, mid-walk
    first = s.advance()
    assert first.command == "say"
    # Two seconds into a 1 m/s walk the robot has left floor-0 and cannot yet
    # have arrived: its position is the last named spot it reached.
    assert s.scene.robot.at not in ("floor-0", "floor-7")
    assert any(c.name == "moveto" for c in s.scene.running)


def test_a_park_mid_walk_reads_the_walk_at_that_instant(tmp_path) -> None:
    # advance(until=...) with nothing due parks the clock — and a parked scene
    # is one someone will read, so the running walk is read at that instant
    # like at any event. The walk itself is not consumed: it still ends on its
    # own at its own time.
    s = sim(tmp_path, world(tmp_path, ["sofa"]))
    s.issue("moveto", {"object": "the sofa"})  # 3.5 m, 3.5 s
    assert s.advance(until=START + timedelta(seconds=2)) is None
    assert s.scene.at == START + timedelta(seconds=2)
    assert s.scene.robot.at not in ("floor-0", "floor-7")  # two seconds along
    result = s.advance()
    assert (result.command, result.output) == ("moveto", "success")
    assert s.scene.robot.at == "floor-7"


def test_stop_ends_the_walk_where_it_got_to(tmp_path) -> None:
    s = sim(tmp_path, world(tmp_path, ["sofa"]))
    walking = s.issue("moveto", {"object": "the sofa"})
    s.issue("say", {"text": "one two three four five"})
    s.advance()  # the say, mid-walk
    where = s.scene.robot.at
    s.issue("stop", {"command_id": walking})
    assert s.advance().output == "success"  # the stop
    cut = s.advance()
    assert (cut.command_id, cut.output) == (walking, "failed")
    assert s.scene.robot.at == where  # ended where it got to
    assert s.scene.robot.at not in ("floor-0", "floor-7")


# -- moveto ------------------------------------------------------------------------


def test_moveto_crosses_to_the_visible_sofa(tmp_path) -> None:
    s = sim(tmp_path, world(tmp_path, ["sofa"]))
    s.issue("moveto", {"object": "the sofa"})
    result = s.advance()
    assert result.command == "moveto" and result.output == "success"
    # The sofa's centre is at x=3.9; the nearest floor spot is floor-7 (3.625).
    assert s.scene.robot.at == "floor-7"
    assert (s.scene.at - START).total_seconds() == pytest.approx(3.5, abs=0.1)


def test_moveto_with_no_spot_near_enough_walks_as_close_as_it_gets(tmp_path) -> None:
    # A shelf in the far corner: the nearest floor spot stands over two metres
    # away. The robot walks to that spot — as close as the floor goes — and
    # that is success: whether the arm reaches from there is the next
    # manipulation's answer (`out_of_reach`), measured at its own instant.
    cards = (
        *furniture().cards,
        FurnitureCard(
            id="ShelfFactory(1).spawn_asset(1)",
            kind="shelf",
            room="hall",
            box_lo=(5.2, 0.75, 0.0),
            box_hi=(5.8, 1.0, 0.5),
            against_wall=True,
            looks="A short corner shelf.",
        ),
    )
    w = world(tmp_path, ["shelf"]).model_copy(
        update={"objects": furniture().model_copy(update={"cards": cards})}
    )
    s = sim(tmp_path, w)
    s.issue("moveto", {"object": "the shelf"})
    result = s.advance()
    assert result.command == "moveto" and result.output == "success"
    assert s.scene.robot.at == "floor-7"
    assert (s.scene.at - START).total_seconds() == pytest.approx(3.5, abs=0.1)


def test_moveto_picks_the_nearest_spot_that_sights_the_target(tmp_path) -> None:
    # Distance alone can end a walk against the blind side of a wall — arrived,
    # yet every manipulation refuses on sight. The destination is the
    # nearest standable spot *from which the target is sighted*: floor-7, the
    # nearest to the sofa, goes blind here, so the walk ends on floor-6 — and a
    # manipulation that still refuses from there refuses on distance, honestly.
    from ludius.house.nav import pack_sights

    w = world(tmp_path, ["sofa"])
    sees = {s: {t for t in w.nav.sight_targets if w.nav.sees(s, t)} for s in w.spots()}
    sees["hall/floor-7"].discard("SofaFactory(1).spawn_asset(1)")
    w = w.model_copy(
        update={"nav": w.nav.model_copy(update={"sights": pack_sights(sees, w.nav.sight_targets)})}
    )
    s = sim(tmp_path, w)
    s.issue("moveto", {"object": "the sofa"})
    result = s.advance()
    assert result.command == "moveto" and result.output == "success"
    assert s.scene.robot.at == "floor-6"


def test_moveto_a_sentence_matching_nothing_comes_back_cannot_find(tmp_path) -> None:
    # Not a refusal: the robot accepted the errand and reports there is no such
    # thing to go to. It has not moved and no time has passed.
    s = sim(tmp_path, world(tmp_path, []))
    s.issue("moveto", {"object": "the coffee machine"})
    result = s.advance()
    assert result.command == "moveto" and result.output == "cannot_find"
    assert s.scene.robot.at == "floor-0"
    assert s.scene.at == START


def test_moveto_refuses_a_thing_out_of_view_in_the_platforms_own_words(tmp_path) -> None:
    # From floor-0 the cup is ~2.06 m off, past the ~1.9 m a 0.1 m thing is
    # identifiable from — matched, but not in sight. The refusal speaks as a
    # platform would: what the robot cannot see, not which catalogue ids the
    # matcher returned or which spot the simulator stood it on.
    things = {"cup-0": ThingInScene(kind="cup", place="hall", at="surface-0")}
    s = sim(tmp_path, world(tmp_path, ["cup"]), things=things)
    with pytest.raises(BadCommand, match="not in view from here"):
        s.issue("moveto", {"object": "the cup"})
    assert s.scene.robot.at == "floor-0"
    assert s.scene.at == START


def test_moveto_never_stands_on_somebody(tmp_path) -> None:
    # Emily stands on floor-7, the spot nearest the sofa. Landing there would
    # draw two bodies inside each other, so the route ends one spot short —
    # floor-6 is 0.94 m from the sofa's centre, still within reach.
    people = {
        "emily": PersonInScene(
            avatar="Female_Adult_01",
            place="hall",
            at="floor-7",
            posture="standing",
            mood="neutral",
            occupation="home",
        )
    }
    s = sim(tmp_path, world(tmp_path, ["sofa"]), people=people)
    s.issue("moveto", {"object": "the sofa"})
    result = s.advance()
    assert result.command == "moveto" and result.output == "success"
    assert s.scene.robot.at == "floor-6"


def test_search_uses_alternative_views_when_a_person_occupies_a_baked_cover_spot(tmp_path) -> None:
    # Emily occupies a baked cover spot. Other measured views cover its targets.
    people = {
        "emily": PersonInScene(
            avatar="Female_Adult_01",
            place="hall",
            at="floor-3",
            posture="standing",
            mood="neutral",
            occupation="home",
        )
    }
    s = sim(tmp_path, world(tmp_path, []), people=people)
    from ludius.simulator.commands import Search

    planned = Search(object="the coffee machine", room="hall").plan(s.scene, s.world)
    assert planned.outcome == "not_found"
    assert planned.hops[-1][0] == "hall/floor-5"
    assert "hall/floor-3" not in [spot for spot, _, _ in planned.hops]


def test_arrival_facing_puts_the_target_dead_ahead(tmp_path) -> None:
    # The facing anchor is chosen by bearing, not by distance to the target.
    # From floor-0 the sofa sits at 7.9°; surface-2 (11.3°) beats every floor
    # spot (0°). From floor-7 — right beside the sofa — the old nearest-anchor
    # rule picked floor-6, which is dead behind; by bearing, surface-2 is the
    # least wrong anchor the corridor has.
    from ludius.simulator.commands.walk import facing_toward

    places, _ = corridor()
    sofa_centre = (3.9, 0.65)
    assert facing_toward(places, "hall/floor-0", sofa_centre) == "surface-2"
    assert facing_toward(places, "hall/floor-7", sofa_centre) == "surface-2"


def test_a_search_lays_a_route_over_the_shipped_house(tmp_path) -> None:
    """The real graph under the real cards — skipped where the house is not baked.

    The shipped `objects.json` has no looks yet (the sentence bake needs a key),
    so the cards get placeholders: what is under test is the route, not the
    words.
    """
    from ludius.house import HouseSpec, HouseStore, split_spot
    from ludius.simulator.commands import Search
    from ludius.simulator.matcher import catalogue

    spec = HouseSpec(version="1.19.0", seed=0, variant="singleroom")
    store = HouseStore()
    if not store.path(spec, "nav.json").is_file():
        pytest.skip(f"house {spec.key} has no nav.json on this machine")
    house = store.load(spec)
    places = house.places
    objects = house.objects.model_copy(
        update={
            "looks_model": "placeholder",
            "looks_prompt": 0,
            "cards": tuple(
                c.model_copy(update={"looks": f"A {c.kind}."}) for c in house.objects.cards
            ),
        }
    )
    room = next(r for r in places.rooms if len(r.of_kind("floor")) >= 2)
    floors = room.of_kind("floor")
    scene = Scene(
        at=START,
        house_key=spec.key,
        robot=RobotInScene(place=room.name, at=floors[0].name, facing=floors[1].name),
        people={},
        things={},
    )
    # The recorded answer names exactly one card by its catalogue number —
    # kinds repeat in a real house, and this test routes to a single thing.
    target = min(objects.cards, key=lambda c: c.id)
    entries = catalogue(scene, objects, {})
    pick = next(n for n, e in enumerate(entries, 1) if e.id == target.id)
    w = World(
        doors=Doors(house_key="k", leaves=()),
        door_swings={},
        places=places,
        nav=house.nav,
        objects=objects,
        thing_kinds={},
        kind_looks={},
        resolutions_path=tmp_path / "resolutions.json",
        cache_dir=tmp_path / "cache",
        post=lambda p: answer([pick]),
    )
    planned = Search(object="the piece of furniture", room=scene.robot.place).plan(scene, w)
    assert planned.outcome == "success"
    assert planned.hops[0][0] == f"{room.name}/{floors[0].name}"
    spots = w.spots()
    times = [t for _, t, _ in planned.hops]
    assert times == sorted(times) and times[0] == 0.0
    for spot, _, facing in planned.hops:
        assert spot in spots
        spot_room, _ = split_spot(spot)
        assert places.room(spot_room).anchor(facing) is not None


def test_search_never_refuses_on_the_target(tmp_path) -> None:
    # The simulator knows the instant the matcher returns that nothing is
    # there — and withholds it, because the walking is what is being modelled.
    s = sim(tmp_path, world(tmp_path, []))
    s.issue("search", {"object": "the coffee machine", "room": "hall"})  # no raise
    assert any(c.name == "search" for c in s.scene.running)


def test_names_say_what_the_ids_in_a_record_are(tmp_path) -> None:
    # A judge reads `hall` `surface-1` and `cup-0`; the names say desk and what the cup is.
    s = sim(
        tmp_path,
        world(tmp_path, []),
        things={"cup-0": ThingInScene(kind="cup", place="hall", at="surface-1")},
    )
    assert s.world.names(s.scene) == {
        "things": {"cup-0": "cup: A plain white ceramic cup."},
        "spots": {f"hall/surface-{i}": "desk" for i in range(3)},
    }


def test_what_the_household_calls_a_piece_comes_before_its_looks() -> None:
    from ludius.capabilities.build import named

    labelled = named(furniture(), {"SofaFactory(1).spawn_asset(1)": "reading couch"})
    sofa = labelled.card("SofaFactory(1).spawn_asset(1)")
    assert sofa.looks.startswith("The household calls it the reading couch. ")
    with pytest.raises(KeyError):
        named(furniture(), {"no-such-card": "reading table"})
    # Before the looks are baked a name has nothing to stand before.
    bare = furniture()
    bare = bare.model_copy(
        update={"cards": tuple(c.model_copy(update={"looks": None}) for c in bare.cards)}
    )
    with pytest.raises(ValueError, match="no looks"):
        named(bare, {"SofaFactory(1).spawn_asset(1)": "reading couch"})
