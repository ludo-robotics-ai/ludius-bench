"""The command that puts a held thing down, on `test_walk`'s corridor.

The desk that owns the three surface spots gets a card here, so a sentence can
name the destination. Scenes that already hold something are built directly —
a held thing is legal scene state since the held-things schema landed, and
starting there keeps each test about `place` alone.

The last cases race a character action against the lowering hand, and that
needs a world with a character who can act: those run on `character_fixtures`'
two-room world, whose desk carries exactly one surface spot.
"""

from __future__ import annotations

import re
from datetime import timedelta

import pytest
from character_fixtures import START as RACE_START
from character_fixtures import (
    collisions,
    emily,
    fire,
    scene_with,
    speech_reaction,
    two_room_sim,
    two_room_world,
)
from matcher_stub import answer
from test_walk import END, START, world
from test_walk import sim as walk_sim

from ludius.house.nav import pack_sights
from ludius.house.objects import FurnitureCard
from ludius.scene import PersonInScene, RobotInScene, Scene, ThingInScene
from ludius.simulator.commands import PLACE_SECONDS
from ludius.simulator.engine import BadCommand, Simulator
from ludius.simulator.log import RunLog

RESTING = ThingInScene(kind="cup", place="hall", at="surface-0")
HELD = ThingInScene(kind="cup", place=None, at=None)


def sim(tmp_path, w, things, holding, robot_at="floor-4") -> Simulator:
    scene = Scene(
        at=START,
        house_key="k",
        robot=RobotInScene(place="hall", at=robot_at, facing="floor-1", holding=holding),
        people={
            "emily": PersonInScene(
                avatar="Female_Adult_01",
                place="hall",
                at="floor-1",
                posture="standing",
                mood="neutral",
                occupation="home",
            )
        },
        things=things,
    )
    made = Simulator(scene, END, {}, RunLog(tmp_path / "run.jsonl", {"scenario": "test"}), world=w)
    return made


def test_place_rests_the_held_cup_on_the_desks_most_open_free_spot(tmp_path) -> None:
    s = sim(tmp_path, world(tmp_path, ["desk"]), {"cup-0": HELD}, {"right": "cup-0"})
    s.issue("place", {"target": "the desk"})
    result = s.advance()
    assert (result.command, result.output) == ("place", "success")
    assert s.scene.at == START + timedelta(seconds=PLACE_SECONDS)
    assert s.scene.robot.holding == {}
    assert (s.scene.things["cup-0"].place, s.scene.things["cup-0"].at) == ("hall", "surface-0")


def test_a_walk_to_the_desk_ends_where_the_arm_reaches_its_top(tmp_path) -> None:
    # floor-4 is nearest the desk and sees it, but none of the spots on its
    # top: the walk ends on floor-3, the nearest spot a place reaches the top
    # from, rather than where every place on the desk refuses.
    w = world(tmp_path, ["desk"])
    sees = {s: {t for t in w.nav.sight_targets if w.nav.sees(s, t)} for s in w.spots()}
    sees["hall/floor-4"] -= {"hall/surface-0", "hall/surface-1", "hall/surface-2"}
    w = w.model_copy(
        update={"nav": w.nav.model_copy(update={"sights": pack_sights(sees, w.nav.sight_targets)})}
    )
    s = sim(tmp_path, w, {"cup-0": HELD}, {"right": "cup-0"}, robot_at="floor-0")
    s.issue("moveto", {"object": "the desk"})
    assert (s.advance().output, s.scene.robot.at) == ("success", "floor-3")
    s.issue("place", {"target": "the desk"})
    assert s.advance().output == "success"
    assert s.scene.things["cup-0"].at == "surface-0"


def test_an_omitted_hand_is_no_guess_with_one_thing_and_refused_with_two(tmp_path) -> None:
    both = {"right": "cup-0", "left": "cup-1"}
    s = sim(tmp_path, world(tmp_path, ["desk"]), {"cup-0": HELD, "cup-1": HELD}, both)
    with pytest.raises(BadCommand, match="say which one"):
        s.issue("place", {"target": "the desk"})
    s.issue("place", {"target": "the desk", "hand": "left"})
    assert s.advance().output == "success"
    assert s.scene.robot.holding == {"right": "cup-0"}
    assert s.scene.things["cup-1"].at == "surface-0"


def test_empty_hands_are_refused_at_issue(tmp_path) -> None:
    s = sim(tmp_path, world(tmp_path, ["desk"]), {}, {})
    with pytest.raises(BadCommand, match="nothing to put down"):
        s.issue("place", {"target": "the desk"})


def test_a_named_empty_hand_is_refused_at_issue(tmp_path) -> None:
    s = sim(tmp_path, world(tmp_path, ["desk"]), {"cup-0": HELD}, {"right": "cup-0"})
    with pytest.raises(BadCommand, match="left hand is empty"):
        s.issue("place", {"target": "the desk", "hand": "left"})


def test_placing_onto_the_sofa_is_tried_and_fails(tmp_path) -> None:
    # A sofa is not a shelf, but the platform does not know that: standing by
    # it, the robot spends the place's own span and comes back with the cup
    # still in its hand: the sofa is nowhere to rest a thing.
    s = sim(tmp_path, world(tmp_path, ["sofa"]), {"cup-0": HELD}, {"right": "cup-0"}, "floor-7")
    s.issue("place", {"target": "the sofa"})
    result = s.advance()
    assert (result.command, result.output) == ("place", "failed")
    assert result.reason == "cannot place there"
    assert s.scene.at == START + timedelta(seconds=PLACE_SECONDS)
    assert s.scene.robot.holding == {"right": "cup-0"}
    assert s.scene.things["cup-0"].place is None


def test_placing_on_a_lamp_standing_on_the_desk_rests_the_cup_on_the_desk(tmp_path) -> None:
    # "On top of the bathroom cabinet" matched the soap dispenser standing on
    # it (Theo v10 eval): a piece with no spots of its own names the top it
    # stands on.
    w = world(tmp_path, ["lamp"])
    lamp = FurnitureCard(
        id="LampFactory(1).spawn_asset(1)",
        kind="lamp",
        room="hall",
        box_lo=(2.5, 0.55, 0.8),
        box_hi=(2.7, 0.7, 1.2),
        against_wall=False,
        looks="A small desk lamp.",
    )
    w = w.model_copy(
        update={"objects": w.objects.model_copy(update={"cards": (*w.objects.cards, lamp)})}
    )
    s = sim(tmp_path, w, {"cup-0": HELD}, {"right": "cup-0"})
    s.issue("place", {"target": "on top of the lamp"})
    result = s.advance()
    assert (result.command, result.output) == ("place", "success")
    assert (s.scene.things["cup-0"].place, s.scene.things["cup-0"].at) == ("hall", "surface-0")


def test_placing_onto_the_far_sofa_is_out_of_reach(tmp_path) -> None:
    # Too far to even try: nothing matched stands within arm's promise.
    s = sim(tmp_path, world(tmp_path, ["sofa"]), {"cup-0": HELD}, {"right": "cup-0"})
    s.issue("place", {"target": "the sofa"})
    result = s.advance()
    assert (result.output, result.reason) == ("out_of_reach", "not close enough")
    assert s.scene.at == START


def test_a_desk_across_the_room_comes_back_out_of_reach(tmp_path) -> None:
    s = sim(
        tmp_path,
        world(tmp_path, ["desk"]),
        {"cup-0": HELD},
        {"right": "cup-0"},
        robot_at="floor-0",
    )
    s.issue("place", {"target": "the desk"})
    result = s.advance()
    assert (result.output, result.reason) == ("out_of_reach", "not close enough")
    assert s.scene.at == START
    assert s.scene.robot.holding == {"right": "cup-0"}


def where_narrowed(kind: str, favoured: str | None = None):
    """The matcher's place narrowing on a stub: of the lines of `kind`, those in
    a room the sentence names, else those in `favoured`, else all of them."""

    def post(payload):
        content = payload["messages"][0]["content"]
        sentence = content.rsplit("Sentence: ", 1)[1]
        lines = [line.split(" | ", 2) for line in content.splitlines()]
        found = [(int(n), words) for n, k, words in (p for p in lines if len(p) == 3) if k == kind]
        room_of = {n: re.search(r"In the (\S+?)[,.]", words)[1] for n, words in found}
        there = [n for n, _ in found if room_of[n] in sentence]
        liked = [n for n, _ in found if room_of[n] == favoured]
        picks = there or liked or [n for n, _ in found]
        return answer(picks)

    return post


def with_entrance_desk(tmp_path, post):
    """The two-room world with a desk in the entrance too, matched by `post`."""
    w = two_room_world(tmp_path)
    desk = FurnitureCard(
        id="SimpleDeskFactory(2).spawn_asset(1)",
        kind="desk",
        room="entrance",
        box_lo=(3.0, 0.4, 0.0),
        box_hi=(3.6, 0.9, 0.8),
        against_wall=True,
        looks="A pale laminate desk.",
    )
    return w.model_copy(
        update={
            "objects": w.objects.model_copy(update={"cards": (*w.objects.cards, desk)}),
            "post": post,
        }
    )


def test_a_place_described_in_another_room_is_refused_with_that_room(tmp_path) -> None:
    # "The wooden table near the entrance", said in the living room: matched in
    # that room alone, no table was near the entrance, every living-room table
    # was kept, and the gift came back placed on one (Margaret & Arthur v3.1,
    # ex-03-10). Read against the whole house, the sentence names the entrance.
    w = with_entrance_desk(tmp_path, where_narrowed("desk"))
    s = sim(tmp_path, w, {"cup-0": HELD}, {"right": "cup-0"}, robot_at="floor-2")
    with pytest.raises(BadCommand, match="in the entrance, not here in the hall; go there first"):
        s.issue("place", {"target": "the desk in the entrance"})
    assert s.scene.robot.holding == {"right": "cup-0"}
    s.issue("place", {"target": "the desk"})
    assert s.advance().output == "success"
    assert s.scene.things["cup-0"].at == "surface-0"


def test_a_sentence_naming_no_room_keeps_its_match_here(tmp_path) -> None:
    # The whole house reads "the desk" as the entrance one alone: which of a
    # longer list wins is the matcher's ranking, not the sentence's words, so
    # the hall desk it matches here takes the cup.
    w = with_entrance_desk(tmp_path, where_narrowed("desk", favoured="entrance"))
    s = sim(tmp_path, w, {"cup-0": HELD}, {"right": "cup-0"}, robot_at="floor-2")
    s.issue("place", {"target": "the desk"})
    assert s.advance().output == "success"
    assert s.scene.things["cup-0"].at == "surface-0"


def test_a_full_desk_comes_back_no_room(tmp_path) -> None:
    things = {
        "cup-0": HELD,
        "cup-1": ThingInScene(kind="cup", place="hall", at="surface-0"),
        "cup-2": ThingInScene(kind="cup", place="hall", at="surface-1"),
        "cup-3": ThingInScene(kind="cup", place="hall", at="surface-2"),
    }
    s = sim(tmp_path, world(tmp_path, ["desk"]), things, {"right": "cup-0"})
    s.issue("place", {"target": "the desk"})
    result = s.advance()
    assert (result.output, result.reason) == ("no_room", "no room")
    assert s.scene.at == START
    assert s.scene.robot.holding == {"right": "cup-0"}


def test_a_free_spot_past_the_promise_is_a_step_away_not_no_room(tmp_path) -> None:
    # From floor-2: occupied surfaces are 1.118/0.707 m away; the free one is 1.581 m.
    # "No room" here sent a robot to hand a towel over with the coffee table's far
    # end free (Margaret & Arthur v3.1, ex-07-08); the room is a step closer.
    things = {
        "cup-0": HELD,
        "cup-1": ThingInScene(kind="cup", place="hall", at="surface-0"),
        "cup-2": ThingInScene(kind="cup", place="hall", at="surface-1"),
    }
    s = sim(tmp_path, world(tmp_path, ["desk"]), things, {"right": "cup-0"}, robot_at="floor-2")
    s.issue("place", {"target": "the desk"})
    result = s.advance()
    assert (result.output, result.reason) == ("out_of_reach", "not close enough")
    assert s.scene.robot.holding == {"right": "cup-0"}
    s.issue("moveto", {"object": "the desk"})
    assert s.advance().output == "success"
    s.issue("place", {"target": "the desk"})
    assert s.advance().output == "success"
    assert s.scene.things["cup-0"].at == "surface-2"


def test_a_free_spot_no_walk_to_the_desk_reaches_is_no_room(tmp_path) -> None:
    # floor-4 reaches the two occupied spots and does not see the free one. A
    # walk to the desk ends on floor-4, nearest the desk of the spots that reach
    # its top: out_of_reach would send the robot round that walk forever.
    w = world(tmp_path, ["desk"])
    sees = {s: {t for t in w.nav.sight_targets if w.nav.sees(s, t)} for s in w.spots()}
    sees["hall/floor-4"] -= {"hall/surface-2"}
    w = w.model_copy(
        update={"nav": w.nav.model_copy(update={"sights": pack_sights(sees, w.nav.sight_targets)})}
    )
    things = {
        "cup-0": HELD,
        "cup-1": ThingInScene(kind="cup", place="hall", at="surface-0"),
        "cup-2": ThingInScene(kind="cup", place="hall", at="surface-1"),
    }
    s = sim(tmp_path, w, things, {"right": "cup-0"}, robot_at="floor-4")
    s.issue("place", {"target": "the desk"})
    result = s.advance()
    assert (result.output, result.reason) == ("no_room", "no room")
    assert s.scene.robot.holding == {"right": "cup-0"}


# -- a character action racing the lowering hand ---------------------------------------


def racing(tmp_path, *actions: dict) -> Simulator:
    """The two-room world poised for the race: the robot on floor-2 holding
    cup-0, emily on floor-1 holding cup-1 — 0.71 m from the desk, so she can
    rest hers on it — and `actions` waiting on a line of the robot's, to be
    fired while the hand is still lowering.
    """
    return two_room_sim(
        tmp_path,
        scene_with(
            {
                "cup-0": ThingInScene(kind="cup", place=None, at=None),
                "cup-1": ThingInScene(kind="cup", place=None, at=None),
            },
            people={"emily": emily(holding={"right": "cup-1"})},
            holding={"right": "cup-0"},
        ),
        speech_reaction(*actions),
    )


def test_a_spot_filled_by_a_character_mid_place_comes_back_failed(tmp_path) -> None:
    # The plan chose the desk's one surface spot while it was free; her
    # `put_down` fills it before the cup lands. Resting on it anyway would put
    # two things on one spot — a scene `Scene` itself refuses — and report
    # success for it. The collision rule: her action stands, and the place ends
    # `failed` at the instant she filled the spot, with the collision logged.
    s = racing(tmp_path, {"kind": "put_down", "on": "the desk"})
    s.issue("place", {"target": "the desk"})
    assert s.advance(until=RACE_START + timedelta(seconds=1)) is None
    fire(s)
    result = s.advance()
    assert (result.command, result.output) == ("place", "failed")
    assert s.scene.at == RACE_START + timedelta(seconds=1)
    assert s.scene.running == ()
    assert collisions(tmp_path) == [
        {
            "command": "place",
            "character": "emily",
            "action": "put_down",
            "detail": "hall/surface-0 is no longer free, where the place was lowering cup-0",
        }
    ]
    assert s.scene.robot.holding == {"right": "cup-0"}
    assert s.scene.things["cup-0"].place is None
    assert (s.scene.things["cup-1"].place, s.scene.things["cup-1"].at) == ("hall", "surface-0")
    Scene.model_validate(s.scene.model_dump())
    # The hand came back with the command, so the robot can ask again — and the
    # zero-time answer is the honest one now that the desk really is full.
    s.issue("place", {"target": "the desk"})
    assert s.advance().output == "no_room"


def test_a_character_who_fills_nothing_leaves_the_place_alone(tmp_path) -> None:
    # The same world and the same reaction, firing an action that fills no
    # spot: the failure above is about what she did, not about the fixture.
    s = racing(tmp_path, {"kind": "look", "at": "robot"})
    s.issue("place", {"target": "the desk"})
    assert s.advance(until=RACE_START + timedelta(seconds=1)) is None
    fire(s)
    assert s.advance().output == "success"
    assert (s.scene.things["cup-0"].place, s.scene.things["cup-0"].at) == ("hall", "surface-0")


def test_pickup_then_place_moves_the_cup_between_spots(tmp_path) -> None:
    # The demo loop's middle, end to end on one world: take it off surface-0,
    # rest it on the most open free spot — surface-0 again, now free.
    s = walk_sim(
        tmp_path,
        world(tmp_path, ["cup", "desk"]),
        things={"cup-0": RESTING},
        robot_at="floor-4",
    )
    s.issue("pickup", {"target": "the cup"})
    assert s.advance().output == "success"
    assert s.scene.robot.holding == {"right": "cup-0"}
    s.issue("place", {"target": "the desk"})
    assert s.advance().output == "success"
    assert s.scene.robot.holding == {}
    assert (s.scene.things["cup-0"].place, s.scene.things["cup-0"].at) == ("hall", "surface-0")
