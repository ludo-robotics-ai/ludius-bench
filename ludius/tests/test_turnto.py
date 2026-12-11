"""The command that turns the robot on the spot, on `test_walk`'s corridor.

Eight floor spots half a metre apart along +X, Emily on floor-1, the sofa's
centre at (3.9, 0.65). A facing is an anchor, so a turn lands on the room's
anchor nearest the target's bearing, and its span is that bearing's swing at
`TURN_FULL_S` per revolution.
"""

from __future__ import annotations

import math
import re

import pytest
from test_walk import START, sim, world

from ludius.scene import ThingInScene
from ludius.simulator.commands import TURN_FULL_S, Turnto
from ludius.simulator.commands.walk import _nearest_in_view
from ludius.simulator.engine import BadCommand, ResourceHeld


def about_face(tmp_path, kinds):
    # The robot on floor-4 facing +X (floor-5); Emily behind it on floor-1.
    s = sim(tmp_path, world(tmp_path, kinds), robot_at="floor-4")
    s.scene = s.scene.model_copy(
        update={"robot": s.scene.robot.model_copy(update={"facing": "floor-5"})}
    )
    return s


def test_turning_to_a_person_behind_takes_half_a_revolution(tmp_path) -> None:
    s = about_face(tmp_path, ["person"])
    s.issue("turnto", {"person": "emily"})
    result = s.advance()
    assert (result.command, result.output) == ("turnto", "success")
    # Floors 0 to 3 all lie dead behind; the tie breaks on the name.
    assert s.scene.robot.facing == "floor-0"
    assert s.scene.robot.at == "floor-4"
    assert (s.scene.at - START).total_seconds() == pytest.approx(TURN_FULL_S / 2)


def test_the_facing_changes_at_the_end_of_the_span(tmp_path) -> None:
    s = about_face(tmp_path, ["person"])
    s.issue("turnto", {"person": "emily"})
    s.issue("say", {"text": "one"})  # 0.8 s: a reading before the turn is over
    s.advance()
    assert (s.scene.at - START).total_seconds() == pytest.approx(0.8)
    assert s.scene.robot.facing == "floor-5"
    s.advance()
    assert s.scene.robot.facing == "floor-0"


def test_turning_to_an_object_is_priced_by_its_bearing(tmp_path) -> None:
    s = sim(tmp_path, world(tmp_path, ["sofa"]))
    s.issue("turnto", {"object": "the sofa"})
    result = s.advance()
    assert (result.command, result.output) == ("turnto", "success")
    # From floor-0 the sofa bears 7.9°, and surface-2 at 11.3° is the anchor
    # nearest that — the swing from floor-1 (0°) is surface-2's own bearing.
    assert s.scene.robot.facing == "surface-2"
    swing = math.atan2(0.625 - 0.125, 2.625 - 0.125)
    seconds = (s.scene.at - START).total_seconds()
    assert seconds == pytest.approx(swing / math.tau * TURN_FULL_S, abs=1e-4)


def test_already_facing_it_takes_no_time(tmp_path) -> None:
    s = sim(tmp_path, world(tmp_path, ["person"]))  # facing floor-1, where Emily stands
    s.issue("turnto", {"person": "emily"})
    result = s.advance()
    assert (result.command, result.output) == ("turnto", "success")
    assert s.scene.robot.facing == "floor-1"
    assert s.scene.at == START


def test_a_sentence_matching_nothing_comes_back_cannot_find(tmp_path) -> None:
    s = sim(tmp_path, world(tmp_path, []))
    s.issue("turnto", {"object": "the coffee machine"})
    result = s.advance()
    assert (result.command, result.output) == ("turnto", "cannot_find")
    assert s.scene.robot.facing == "floor-1"
    assert s.scene.at == START


def test_a_thing_out_of_view_is_refused_in_the_platforms_own_words(tmp_path) -> None:
    things = {"cup-0": ThingInScene(kind="cup", place="hall", at="surface-0")}
    s = sim(tmp_path, world(tmp_path, ["cup"]), things=things)
    with pytest.raises(BadCommand, match="not in view from here"):
        s.issue("turnto", {"object": "the cup"})
    assert s.scene.robot.facing == "floor-1"


def test_the_out_of_view_hint_is_the_categorys(tmp_path) -> None:
    # A person out of view is sent to their room, not to `search`. The corridor sees everything and a body is identifiable from 5 m,
    # so the empty-view path is driven directly.
    s = sim(tmp_path, world(tmp_path, ["person"]))
    within = (
        "a person is recognised only within 5.0 m and in clear sight; go closer, or to their room"
    )
    with pytest.raises(KeyError, match=re.escape(f"not in view from here; {within}")):
        _nearest_in_view(s.scene, s.world, "hall/floor-0", "emily", (), "person")
    with pytest.raises(KeyError, match="not in view from here; search for it first"):
        _nearest_in_view(s.scene, s.world, "hall/floor-0", "the cup", (), "object")


def test_a_turn_holds_the_legs_and_frees_the_voice(tmp_path) -> None:
    s = about_face(tmp_path, ["person"])
    s.issue("turnto", {"person": "emily"})
    with pytest.raises(ResourceHeld, match="legs"):
        s.issue("moveto", {"room": "hall"})
    s.issue("say", {"text": "coming"})


def test_exactly_one_selector() -> None:
    with pytest.raises(ValueError, match="exactly one"):
        Turnto()
    with pytest.raises(ValueError, match="exactly one"):
        Turnto(object="the sofa", person="emily")
    with pytest.raises(ValueError):
        Turnto(room="hall")  # type: ignore[call-arg]


def test_moveto_stops_facing_the_way_it_walked(tmp_path) -> None:
    # Approaching is not turning: from floor-5 (1.12 m off, inside the 1.14 m
    # a 0.1 m thing is identifiable from) the walk to the cup on surface-1
    # ends on floor-3, still facing -X where the last hop pointed — not the
    # cup, which stands straight off to the side.
    things = {"cup-0": ThingInScene(kind="cup", place="hall", at="surface-1")}
    s = sim(tmp_path, world(tmp_path, ["cup"]), things=things, robot_at="floor-5")
    s.issue("moveto", {"object": "the cup"})
    assert s.advance().output == "success"
    assert s.scene.robot.at == "floor-3"
    assert s.scene.robot.facing == "floor-0"
    s.issue("turnto", {"object": "the cup"})
    assert s.advance().output == "success"
    assert s.scene.robot.facing == "surface-1"
