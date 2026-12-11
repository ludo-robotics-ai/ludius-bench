from reaction_fixtures import scene_with

from ludius.episodes.reactions import DisplacedCount, RestsOn, RobotInRoomCondition
from ludius.scene import ThingInScene


def test_excess_quantity_counts_displaced_objects_not_just_the_last_pickup():
    original = scene_with(
        {
            f"spoon-{i}": ThingInScene(kind="spoon", place="hall", at=f"surface-{i}")
            for i in range(3)
        }
    )
    condition = DisplacedCount(kind="displaced_count", thing_kind="spoon", at_least=3)
    changed = dict(original.things)
    for i in range(3):
        changed[f"spoon-{i}"] = changed[f"spoon-{i}"].model_copy(update={"at": f"surface-{i + 3}"})
        assert condition.holds(original.model_copy(update={"things": changed}), original) == (
            i == 2
        )
    changed["spoon-2"] = original.things["spoon-2"]
    assert not condition.holds(original.model_copy(update={"things": changed}), original)


def test_room_condition_uses_actual_room_not_intended_destination():
    scene = scene_with({})
    assert RobotInRoomCondition(kind="robot_in_room", room_id="hall").holds(scene, scene)
    assert not RobotInRoomCondition(kind="robot_in_room", room_id="bedroom").holds(scene, scene)


def test_a_thing_rests_on_the_named_spots_or_on_none_of_them():
    opening = scene_with({"bowl-0": ThingInScene(kind="bowl", place="hall", at="surface-0")})
    on = RestsOn(kind="rests_on", thing_kind="bowl", place="hall", at=("surface-0", "surface-1"))
    off = on.model_copy(update={"rests": False})
    moved = opening.model_copy(
        update={"things": {"bowl-0": ThingInScene(kind="bowl", place="hall", at="surface-2")}}
    )
    assert on.holds(opening, opening) and not off.holds(opening, opening)
    assert off.holds(moved, opening) and not on.holds(moved, opening)
