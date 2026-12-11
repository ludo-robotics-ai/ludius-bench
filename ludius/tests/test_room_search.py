"""Room search executes measured coverage without claiming blocked absence
of a match the room holds."""

from datetime import timedelta

import pytest
from matcher_stub import answer
from room_search_fixtures import adjacent_world, search_world, sight_only_world
from test_doors import leaf
from test_room_navigation import sim
from test_walk import START

from ludius.house.nav import pack_sights
from ludius.house.objects import Objects
from ludius.house.places import Anchor
from ludius.scene import ThingInScene
from ludius.simulator.commands import build
from ludius.simulator.engine import BadCommand
from ludius.simulator.locate import object_room
from ludius.simulator.search_route import search_route


@pytest.mark.parametrize(
    "args",
    [
        {},
        {"target": "cup"},
        {"object": "cup"},
        {"room": "bedroom"},
        {"object": " ", "room": "bedroom"},
        {"object": "cup", "room": " "},
        {"object": "cup", "room": "bedroom", "person": "emily"},
    ],
)
def test_search_requires_only_object_and_room(args):
    with pytest.raises(ValueError):
        build("search", args)


def test_blocked_entry_moves_before_failure_without_matching(tmp_path):
    w = search_world(tmp_path)

    def forbidden(_payload):
        raise AssertionError("blocked entry called matcher")

    s = sim(tmp_path, w.model_copy(update={"post": forbidden}))
    s.scene = s.scene.model_copy(update={"closed_doors": (leaf().id,)})
    s.issue("search", {"object": "cup", "room": "bedroom"})
    s.advance(START + timedelta(seconds=1))
    assert (s.scene.robot.place, s.scene.robot.at) == ("hall", "floor-1")
    result = s.advance()
    assert (result.output, result.reason) == ("failed", "the way is blocked")
    assert s.scene.at == START + timedelta(seconds=1.5)
    assert (s.scene.robot.place, s.scene.robot.at) == ("hall", "floor-2")


def test_absence_enters_unseen_room_and_keeps_plan_private(tmp_path):
    s = sim(tmp_path, search_world(tmp_path))
    s.issue("search", {"object": "cup", "room": "bedroom"})
    assert set(s.scene_observation()) == {"clock", "running", "room", "held", "busy"}
    assert s.advance().output == "not_found"
    assert s.scene.at >= START + timedelta(seconds=2.5)
    assert s.scene.robot.place == "bedroom"


def test_search_route_progress_is_immutable(tmp_path):
    s = sim(tmp_path, search_world(tmp_path))
    route = search_route(s.scene, s.world, "bedroom", "cup")
    assert isinstance(route.chain, tuple)
    assert isinstance(route.coverage, tuple)


def test_unknown_room_refuses_before_matching(tmp_path):
    s = sim(tmp_path, search_world(tmp_path))
    with pytest.raises(BadCommand, match="no room 'unknown' in house"):
        s.issue("search", {"object": "cup", "room": "unknown"})


def test_selected_room_surface_requires_adjacent_view_after_entry(tmp_path):
    s = sim(tmp_path, adjacent_world(tmp_path))
    s.issue("search", {"object": "cup", "room": "bedroom"})
    hops = [h[0] for h in s.scene.running[0].hops]
    assert "hall/floor-1" in hops[hops.index("bedroom/floor-0") + 1 :]
    assert s.advance().output == "not_found"
    assert s.scene.at > START + timedelta(seconds=2)


def test_a_room_is_covered_from_inside_before_next_door(tmp_path):
    # bedroom/floor-0 sees the hall's floor-1 as well as hall/floor-1 does, and
    # its name sorts first, yet a hall search covers it from the hall: a
    # doorway is no wall to sight, and a search of the living room whose cover
    # stood in a bedroom walked into a room nobody had let the robot into.
    w = adjacent_world(tmp_path)
    targets = w.nav.sight_targets
    sees = {s: {t for t in targets if w.nav.sees(s, t)} for s in w.spots()}
    sees["bedroom/floor-0"].add("hall/floor-1")
    w = w.model_copy(
        update={"nav": w.nav.model_copy(update={"sights": pack_sights(sees, targets)})}
    )
    s = sim(tmp_path, w)
    s.issue("search", {"object": "cup", "room": "hall"})
    hops = [h[0] for h in s.scene.running[0].hops]
    assert "hall/floor-1" in hops and not any(h.startswith("bedroom/") for h in hops)
    assert s.advance().output == "not_found"


def hall_shelf_world(tmp_path):
    """`adjacent_world` with a shelf in the hall that only bedroom/floor-0 sees."""
    w = adjacent_world(tmp_path)
    hall = w.places.room("hall")
    shelf = Anchor(name="surface-0", kind="surface", at=(2, 0.2, 0.8), clear_m=0.2, source="desk")
    hall = hall.model_copy(update={"anchors": (*hall.anchors, shelf)})
    places = w.places.model_copy(
        update={"rooms": tuple(hall if r.name == "hall" else r for r in w.places.rooms)}
    )
    targets = (*w.nav.sight_targets, "hall/surface-0")
    sees = {s: {t for t in w.nav.sight_targets if w.nav.sees(s, t)} for s in w.spots()}
    sees["bedroom/floor-0"].add("hall/surface-0")
    nav = w.nav.model_copy(update={"sight_targets": targets, "sights": pack_sights(sees, targets)})
    return w.model_copy(update={"places": places, "nav": nav})


def test_next_door_is_walked_after_the_inside_cover(tmp_path):
    # From hall/floor-1, hall/floor-0 and bedroom/floor-0 are a metre away
    # each and the bedroom's name sorts first. Only the bedroom sees the hall's
    # shelf, yet the hall's own floor is walked first: one patrol over both
    # toured the entrance before the living-room side table (Theo week).
    s = sim(tmp_path, hall_shelf_world(tmp_path))
    s.scene = s.scene.model_copy(
        update={"robot": s.scene.robot.model_copy(update={"at": "floor-1"})}
    )
    s.issue("search", {"object": "cup", "room": "hall"})
    hops = [h[0] for h in s.scene.running[0].hops]
    assert hops == ["hall/floor-1", "hall/floor-0", "hall/floor-1", "bedroom/floor-0"]
    assert s.advance().output == "not_found"


def person_or_cup():
    """A matcher that names the person when the catalogue lists one, and a
    thing otherwise: what the model did with 'Aria' in a bathroom whose
    catalogue had no Aria."""

    def post(payload):
        lines = [line.split(" | ", 2) for line in payload["messages"][0]["content"].splitlines()]
        lines = [p for p in lines if len(p) == 3 and p[0].strip().isdigit()]
        picks = [int(p[0]) for p in lines if p[1] == "person"] or [
            int(p[0]) for p in lines if p[1] == "cup"
        ]
        return answer(picks)

    return post


@pytest.mark.parametrize("place", ["bedroom", None])
def test_a_person_elsewhere_is_not_found_and_never_a_thing(tmp_path, place):
    from test_walk import sim as populated_sim

    w = hall_shelf_world(tmp_path).model_copy(update={"post": person_or_cup()})
    s = populated_sim(tmp_path, w)
    emily = s.scene.people["emily"].model_copy(
        update={"place": place, "at": None if place is None else "floor-1"}
    )
    s.scene = s.scene.model_copy(
        update={
            "people": {"emily": emily},
            "things": {"cup-0": ThingInScene(kind="cup", place="hall", at="surface-0")},
        }
    )
    route = search_route(s.scene, s.world, "hall", "emily")
    assert (route.outcome, route.resolution.ids) == ("not_found", ("emily",))


def test_a_person_standing_in_the_room_is_found(tmp_path):
    from test_walk import sim as populated_sim

    w = adjacent_world(tmp_path)
    sees = {s: {t for t in w.nav.sight_targets if w.nav.sees(s, t)} for s in w.spots()}
    sees["hall/floor-0"].add("hall/floor-1")
    nav = w.nav.model_copy(update={"sights": pack_sights(sees, w.nav.sight_targets)})
    s = populated_sim(tmp_path, w.model_copy(update={"nav": nav, "post": person_or_cup()}))
    s.issue("search", {"object": "emily", "room": "hall"})
    assert s.advance().output == "success"
    assert (s.scene.robot.place, s.scene.robot.at) == ("hall", "floor-0")


def _cup_at(s, at):
    s.scene = s.scene.model_copy(
        update={"things": {"cup-0": ThingInScene(kind="cup", place="bedroom", at=at)}}
    )


@pytest.mark.parametrize(("cup", "output"), [("floor-1", "failed"), (None, "not_found")])
def test_blocked_internal_coverage_is_failed_only_when_a_match_is_unseen(tmp_path, cup, output):
    from test_walk import recorded
    from test_walk import sim as populated_sim

    w = adjacent_world(tmp_path).model_copy(update={"post": recorded(["cup"])})
    s = populated_sim(tmp_path, w)
    person = s.scene.people["emily"].model_copy(update={"place": "bedroom", "at": "floor-1"})
    s.scene = s.scene.model_copy(update={"people": {"emily": person}})
    if cup is not None:
        _cup_at(s, cup)
    s.issue("search", {"object": "cup", "room": "bedroom"})
    result = s.advance()
    assert result.output == output
    assert result.reason == ("the way is blocked" if output == "failed" else None)
    assert (s.scene.robot.place, s.scene.robot.at) == ("bedroom", "floor-0")
    assert s.scene.at > START + timedelta(seconds=2)


def test_room_object_scope_and_away_holder_do_not_refuse(tmp_path):
    from test_walk import recorded
    from test_walk import sim as populated_sim

    from ludius.house.places import Anchor
    from ludius.scene import ThingInScene

    w = adjacent_world(tmp_path)
    # The hall's cup rests on a shelf: on a floor spot it would block the way in.
    hall = w.places.room("hall")
    shelf = Anchor(name="surface-0", kind="surface", at=(0.5, 0.5, 0.8), clear_m=0.2, source="desk")
    hall = hall.model_copy(update={"anchors": (*hall.anchors, shelf)})
    places = w.places.model_copy(
        update={"rooms": tuple(hall if r.name == "hall" else r for r in w.places.rooms)}
    )
    w = w.model_copy(update={"places": places, "post": recorded(["cup"])})
    s = populated_sim(tmp_path, w)
    s.scene = s.scene.model_copy(
        update={
            "things": {
                "cup-0": ThingInScene(kind="cup", place="hall", at="surface-0"),
                "cup-1": ThingInScene(kind="cup", place=None, at=None),
            }
        }
    )
    person = s.scene.people["emily"].model_copy(
        update={"place": None, "at": None, "holding": {"right": "cup-1"}}
    )
    s.scene = s.scene.model_copy(update={"people": {"emily": person}})
    s.issue("search", {"object": "cup", "room": "bedroom"})
    assert s.advance().output == "not_found"


def test_room_scoped_resolution_lists_only_what_is_in_that_room(tmp_path):
    # A hand reaches only what is in the robot's own room, so pickup, place and
    # put_inside resolve against that room — people too, since reaching for a
    # person is tried and fails like reaching for a sofa.
    from test_walk import recorded
    from test_walk import sim as populated_sim

    w = adjacent_world(tmp_path).model_copy(update={"post": recorded(["person", "cup"])})
    s = populated_sim(tmp_path, w)
    s.scene = s.scene.model_copy(
        update={"things": {"cup-0": ThingInScene(kind="cup", place="bedroom", at="surface-0")}}
    )
    assert w.resolve("emily", s.scene, room="hall").ids == ("emily",)
    assert w.resolve("emily", s.scene, room="bedroom").ids == ("cup-0",)
    assert w.resolve("emily", s.scene, category="person", room="bedroom").ids == ()


def test_room_ownership_rejects_unknown_object(tmp_path):
    w = search_world(tmp_path)
    s = sim(tmp_path, w)
    with pytest.raises(KeyError, match="nothing in this world answers to 'missing'"):
        object_room("missing", s.scene, w.objects)


def test_selected_room_object_found_from_adjacent_view(tmp_path):
    from test_walk import recorded

    from ludius.scene import ThingInScene

    s = sim(tmp_path, adjacent_world(tmp_path).model_copy(update={"post": recorded(["cup"])}))
    s.scene = s.scene.model_copy(
        update={"things": {"cup-0": ThingInScene(kind="cup", place="bedroom", at="surface-0")}}
    )
    s.issue("search", {"object": "cup", "room": "bedroom"})
    assert s.advance().output == "success"
    assert (s.scene.robot.place, s.scene.robot.at) == ("hall", "floor-1")
    assert s.scene.at >= START + timedelta(seconds=3)


def test_held_room_digest_and_unrelated_missing_looks(tmp_path):
    from test_walk import furniture, recorded
    from test_walk import sim as populated_sim

    from ludius.scene import ThingInScene

    w = adjacent_world(tmp_path).model_copy(update={"post": recorded(["cup"])})
    # A different room's unavailable looks must not enter this catalogue.
    card = furniture().cards[0].model_copy(update={"looks": None})
    w = w.model_copy(update={"objects": Objects(house_key="k", cards=(card,))})
    s = populated_sim(tmp_path, w)
    s.scene = s.scene.model_copy(
        update={"things": {"cup-0": ThingInScene(kind="cup", place=None, at=None)}}
    )
    person = s.scene.people["emily"].model_copy(
        update={"place": "bedroom", "at": "floor-1", "holding": {"right": "cup-0"}}
    )
    s.scene = s.scene.model_copy(update={"people": {"emily": person}})
    a = w.resolve("cup", s.scene, category="object", room="bedroom")
    assert a.ids == ("cup-0",)
    changed = s.scene.model_copy(
        update={"people": {"emily": person.model_copy(update={"place": "hall"})}}
    )
    b = w.resolve("cup", changed, category="object", room="bedroom")
    assert b.ids == () and a.digest != b.digest
    # Robot-held things share the same room ownership rule.
    changed = s.scene.model_copy(
        update={
            "people": {},
            "robot": s.scene.robot.model_copy(
                update={"place": "bedroom", "holding": {"right": "cup-0"}}
            ),
        }
    )
    assert w.resolve("cup", changed, category="object", room="bedroom").ids == ("cup-0",)


def test_robot_held_object_enters_before_success(tmp_path):
    from test_walk import recorded

    from ludius.scene import ThingInScene

    s = sim(tmp_path, search_world(tmp_path).model_copy(update={"post": recorded(["cup"])}))
    s.scene = s.scene.model_copy(
        update={
            "things": {"cup-0": ThingInScene(kind="cup", place=None, at=None)},
            "robot": s.scene.robot.model_copy(update={"holding": {"right": "cup-0"}}),
        }
    )
    s.issue("search", {"object": "cup", "room": "bedroom"})
    assert s.advance().output == "success"
    assert (s.scene.robot.place, s.scene.robot.at) == ("bedroom", "floor-1")
    assert s.scene.at == START + timedelta(seconds=2.5)


def test_sight_only_closed_door_fails_at_reachable_near_side(tmp_path):
    from test_walk import recorded

    s = sim(tmp_path, sight_only_world(tmp_path).model_copy(update={"post": recorded(["cup"])}))
    _cup_at(s, "surface-0")
    before = s.world.topology(s.scene).movement_edges("hall/floor-0")
    s.scene = s.scene.model_copy(update={"closed_doors": (leaf().id,)})
    assert s.world.topology(s.scene).movement_edges("hall/floor-0") == before
    s.issue("search", {"object": "cup", "room": "bedroom"})
    assert s.advance().output == "failed"
    assert (s.scene.robot.place, s.scene.robot.at) == ("bedroom", "floor-0")


def test_found_before_unreachable_coverage_can_succeed(tmp_path):
    from test_walk import recorded
    from test_walk import sim as populated_sim

    from ludius.scene import ThingInScene

    s = populated_sim(
        tmp_path, adjacent_world(tmp_path).model_copy(update={"post": recorded(["cup"])})
    )
    person = s.scene.people["emily"].model_copy(update={"place": "bedroom", "at": "floor-1"})
    s.scene = s.scene.model_copy(
        update={
            "people": {"emily": person},
            "things": {"cup-0": ThingInScene(kind="cup", place="bedroom", at="surface-0")},
        }
    )
    s.issue("search", {"object": "cup", "room": "bedroom"})
    assert s.advance().output == "success"
    assert (s.scene.robot.place, s.scene.robot.at) == ("hall", "floor-1")


def test_disconnected_selected_room_sections_transit_another_room(tmp_path):
    from ludius.house.nav import Edge

    w = adjacent_world(tmp_path)
    edges = tuple(e for e in w.nav.edges if e.a != "bedroom/floor-0" or e.b != "bedroom/floor-1")
    edges += (Edge(a="bedroom/floor-1", b="hall/floor-1", d_m=2),)
    s = sim(tmp_path, w.model_copy(update={"nav": w.nav.model_copy(update={"edges": edges})}))
    s.issue("search", {"object": "cup", "room": "bedroom"})
    hops = [spot for spot, _, _ in s.scene.running[0].hops]
    entry = hops.index("bedroom/floor-0")
    assert hops[entry : entry + 3] == ["bedroom/floor-0", "hall/floor-1", "bedroom/floor-1"]
    assert s.advance().output == "not_found"
    assert s.scene.at == START + timedelta(seconds=5)


def test_closed_door_hides_and_disconnects_required_viewpoint(tmp_path):
    from test_walk import recorded

    from ludius.house.doors import Doors

    w = adjacent_world(tmp_path)
    room = w.places.room("bedroom")
    room = room.model_copy(
        update={
            "anchors": tuple(
                a.model_copy(update={"at": (2.2, 0.2, 0.8)}) if a.kind == "surface" else a
                for a in room.anchors
            )
        }
    )
    places = w.places.model_copy(update={"rooms": (w.places.room("hall"), room)})
    door = leaf().model_copy(
        update={
            "center": (1.5, 0, 1),
            "rooms": ("hall", "bedroom"),
            "approaches": {"hall": "hall/floor-1", "bedroom": "bedroom/floor-0"},
            "reachable": ("hall/floor-1", "bedroom/floor-0"),
        }
    )
    w = w.model_copy(
        update={
            "places": places,
            "doors": Doors(house_key="k", leaves=(door,)),
            "nav": w.nav.model_copy(update={"sight_m": 1.3}),
            "post": recorded(["cup"]),
        }
    )
    s = sim(tmp_path, w)
    _cup_at(s, "surface-0")
    s.scene = s.scene.model_copy(
        update={
            "closed_doors": (door.id,),
            "robot": s.scene.robot.model_copy(update={"place": "bedroom", "at": "floor-0"}),
        }
    )
    s.issue("search", {"object": "cup", "room": "bedroom"})
    assert s.advance().output == "failed"
    assert (s.scene.robot.place, s.scene.robot.at) == ("bedroom", "floor-0")
    assert s.scene.at == START + timedelta(seconds=2)


def test_visible_object_across_person_blocked_entry_cannot_succeed(tmp_path):
    from sights import open_sights
    from test_walk import furniture
    from test_walk import sim as populated_sim

    w = search_world(tmp_path)
    card = furniture().cards[0].model_copy(update={"room": "bedroom"})
    targets, sights = open_sights(w.spots(), (*w.nav.sight_targets, card.id))

    def forbidden(_payload):
        raise AssertionError("blocked entry resolved visible target")

    from ludius.house.objects import CARD_SIGHT_SAMPLE_COUNT

    samples = {spot: format((1 << CARD_SIGHT_SAMPLE_COUNT) - 1, "x") for spot in w.spots()}
    w = w.model_copy(
        update={
            "objects": furniture().model_copy(update={"cards": (card,)}),
            "nav": w.nav.model_copy(
                update={
                    "sight_targets": targets,
                    "sights": sights,
                    "card_sight_targets": (card.id,),
                    "card_sight_samples": samples,
                }
            ),
            "post": forbidden,
        }
    )
    s = populated_sim(tmp_path, w)
    person = s.scene.people["emily"].model_copy(update={"place": "bedroom", "at": "floor-0"})
    s.scene = s.scene.model_copy(update={"people": {"emily": person}})
    assert w.navigation(s.scene).sees("hall/floor-0", card.id)
    s.issue("search", {"object": "sofa", "room": "bedroom"})
    assert s.advance().output == "failed"
    assert s.scene.at == START + timedelta(seconds=1.5)
    assert (s.scene.robot.place, s.scene.robot.at) == ("hall", "floor-2")


def test_a_thing_too_small_to_identify_from_any_spot_is_still_found(tmp_path):
    """A 1 cm thing identifies within 11 cm, nearer than any spot stands to the
    desk. It is in the room and in plain sight, so the search finds it from the
    spot that came nearest, instead of answering `not_found` for a thing that
    is there."""
    from test_walk import recorded

    from ludius.scene import ThingInScene
    from ludius.things import ThingKind

    w = adjacent_world(tmp_path).model_copy(
        update={
            "post": recorded(["cup"]),
            "thing_kinds": {"cup": ThingKind(footprint_m=(0.01, 0.01), height_m=0.01)},
        }
    )
    s = sim(tmp_path, w)
    s.scene = s.scene.model_copy(
        update={"things": {"cup-0": ThingInScene(kind="cup", place="bedroom", at="surface-0")}}
    )
    s.issue("search", {"object": "cup", "room": "bedroom"})
    assert s.advance().output == "success"


def test_search_covers_identification_distance_not_only_surface_visibility(tmp_path):
    from test_walk import sim as make_sim
    from test_walk import world

    from ludius.scene import ThingInScene
    from ludius.simulator.route import identify_within
    from ludius.things import ThingKind

    w = world(tmp_path, ["cup"])
    w = w.model_copy(
        update={"thing_kinds": {"cup": ThingKind(footprint_m=(0.05, 0.05), height_m=0.1)}}
    )
    s = make_sim(
        tmp_path,
        w,
        things={"cup-0": ThingInScene(kind="cup", place="hall", at="surface-0")},
        people={},
    )
    route = search_route(s.scene, w, "hall", "cup")
    assert route.outcome == "success"
    here = w.spots()[route.chain[-1]]
    target = w.places.room("hall").anchor("surface-0").at
    import math

    assert math.dist(here[:2], target[:2]) <= identify_within(0.05)


def test_unidentifiable_object_uses_nearest_visible_spot(tmp_path):
    from test_walk import sim as make_sim
    from test_walk import world

    from ludius.scene import ThingInScene
    from ludius.things import ThingKind

    w = world(tmp_path, ["cup"])
    w = w.model_copy(
        update={"thing_kinds": {"cup": ThingKind(footprint_m=(0.01, 0.01), height_m=0.1)}}
    )
    s = make_sim(
        tmp_path,
        w,
        things={"cup-0": ThingInScene(kind="cup", place="hall", at="surface-0")},
        people={},
    )
    assert search_route(s.scene, w, "hall", "cup").outcome == "success"
