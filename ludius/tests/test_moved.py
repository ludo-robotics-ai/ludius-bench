from reaction_fixtures import scene_with

from ludius.episodes.reactions import Moved
from ludius.scene import ThingInScene

HELD_CUP = {"cup-0": ThingInScene(kind="cup", place=None, at=None)}


def test_moved_holds_only_once_the_thing_rests_somewhere_new() -> None:
    condition = Moved(kind="moved", thing_kind="cup")
    opening = scene_with({"cup-0": ThingInScene(kind="cup", place="hall", at="surface-0")})
    still = opening
    held = scene_with(HELD_CUP, holding={"right": "cup-0"})
    rested = scene_with({"cup-0": ThingInScene(kind="cup", place="hall", at="surface-1")})
    assert not condition.holds(still, opening)
    # In a hand it has left its spot but has not been put anywhere — an errand
    # is done when it rests, so mid-carry does not count.
    assert not condition.holds(held, opening)
    assert condition.holds(rested, opening)
