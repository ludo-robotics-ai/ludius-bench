"""What the render key must and must not notice."""

from __future__ import annotations

from datetime import datetime
from typing import get_args

import pytest
from pydantic import ValidationError

from ludius.scene import (
    Body,
    PersonInScene,
    RobotInScene,
    RunningCommand,
    Scene,
    ThingInScene,
)


def _scene(**over) -> Scene:
    base = dict(
        at=datetime(2026, 8, 24, 8, 30),
        house_key="c334dde679d1c02d",
        robot=RobotInScene(place="living-room", at="floor-0", facing="floor-1"),
        people={
            "emily": PersonInScene(
                avatar="Female_Adult_01",
                place="living-room",
                at="floor-1",
                posture="sitting",
                mood="neutral",
                occupation="home",
            )
        },
    )
    return Scene(**{**base, **over})


def test_weekday_comes_from_the_date() -> None:
    assert _scene().weekday == "mon"


def test_a_command_in_flight_does_not_change_the_picture() -> None:
    """Rendering costs 37 s, so the key must not notice what the renderer cannot see."""
    running = RunningCommand(
        command_id="c1",
        name="say",
        arguments={"text": "good morning"},
        started_at=datetime(2026, 8, 24, 8, 30),
        ends_at=datetime(2026, 8, 24, 8, 30, 2),
        resources=frozenset({"voice"}),
    )
    assert _scene().view().digest() == _scene(running=(running,)).view().digest()


def test_two_instants_in_one_hour_are_one_render() -> None:
    assert _scene().view().digest() == _scene(at=datetime(2026, 8, 24, 8, 59, 59)).view().digest()


def test_a_different_hour_is_a_different_picture() -> None:
    assert _scene().view().digest() != _scene(at=datetime(2026, 8, 24, 20, 30)).view().digest()


def test_a_different_mood_is_a_different_picture() -> None:
    other = _scene(
        people={
            "emily": PersonInScene(
                avatar="Female_Adult_01",
                place="living-room",
                at="floor-1",
                posture="sitting",
                mood="anger",
                occupation="home",
            )
        }
    )
    assert _scene().view().digest() != other.view().digest()


def test_a_name_not_shaped_like_an_anchor_is_refused() -> None:
    """`at` and `facing` are anchor names, `<kind>-<n>`, checked at construction.

    Otherwise a malformed one survives until `Room.anchor` raises a KeyError
    at render time, the most expensive possible place to learn about a typo made
    when the scene was built.
    """
    with pytest.raises(ValidationError):
        RobotInScene(place="living-room", at="the sofa", facing="floor-1")
    with pytest.raises(ValidationError):
        RobotInScene(place="living-room", at="floor-0", facing="Emily")
    with pytest.raises(ValidationError):
        PersonInScene(
            avatar="Female_Adult_01",
            place="living-room",
            at="FLOOR-1",
            posture="standing",
            mood="neutral",
            occupation="home",
        )


def test_a_spot_without_a_room_is_refused() -> None:
    """`at` and `place` are `None` together. Somebody out of the house is
    standing nowhere, and somebody in a room is standing somewhere."""
    with pytest.raises(ValidationError, match="a spot is somewhere in a room"):
        PersonInScene(
            avatar="Female_Adult_01",
            place="living-room",
            at=None,
            posture="standing",
            mood="neutral",
            occupation="home",
        )
    with pytest.raises(ValidationError, match="a spot is somewhere in a room"):
        PersonInScene(
            avatar="Female_Adult_01",
            place=None,
            at="floor-2",
            posture="standing",
            mood="neutral",
            occupation="work",
        )


def test_the_digest_does_not_depend_on_field_order() -> None:
    """It is sorted before hashing, so reordering the fields cannot churn a
    cache at 37 s a frame.

    Checked by hashing the same values in the opposite insertion order and
    demanding the same answer, then by proving the sort does work at all — the
    declaration-order hash has to differ, or this test would hold for a digest
    that never sorted anything.
    """
    import hashlib
    import json

    view = _scene().view()
    values = view.model_dump(mode="json")
    reversed_order = dict(reversed(list(values.items())))
    assert list(reversed_order) != list(values), "the fields must actually reorder"

    def digest_of(dumped: dict, sort: bool) -> str:
        canonical = json.dumps(dumped, sort_keys=sort)
        return hashlib.sha256(canonical.encode()).hexdigest()[:16]

    assert view.digest() == digest_of(reversed_order, sort=True)
    # Drop the sort and the answer moves, which is the whole reason it is there.
    assert view.digest() != digest_of(values, sort=False)


def test_somebody_out_of_the_house_is_not_in_the_picture() -> None:
    out = _scene(
        people={
            "emily": PersonInScene(
                avatar="Female_Adult_01",
                place=None,
                at=None,
                posture="standing",
                mood="neutral",
                occupation="work",
            )
        }
    )
    assert out.view().people == ()


def test_a_moved_joint_is_a_different_picture() -> None:
    """An arm that moved is a different frame, and a key that missed it would
    hand back the old one."""
    bent = _scene(
        robot=RobotInScene(
            place="living-room", at="floor-0", facing="floor-1", joints=(("left_elbow_joint", 0.4),)
        )
    )
    assert _scene().view().digest() != bent.view().digest()
    assert (
        bent.view().digest()
        != _scene(
            robot=RobotInScene(
                place="living-room",
                at="floor-0",
                facing="floor-1",
                joints=(("left_elbow_joint", 0.5),),
            )
        )
        .view()
        .digest()
    )


def test_the_order_the_joints_were_written_in_does_not_change_the_key() -> None:
    """Sorted by the view, the way its people are, so the key depends on the
    values and nothing else."""
    one = _scene(
        robot=RobotInScene(
            place="living-room",
            at="floor-0",
            facing="floor-1",
            joints=(("left_elbow_joint", 0.4), ("waist_yaw_joint", 0.1)),
        )
    )
    other = _scene(
        robot=RobotInScene(
            place="living-room",
            at="floor-0",
            facing="floor-1",
            joints=(("waist_yaw_joint", 0.1), ("left_elbow_joint", 0.4)),
        )
    )
    assert one.view().digest() == other.view().digest()


def test_one_joint_named_twice_is_refused_at_construction() -> None:
    """Sorting does not deduplicate and `dict()` keeps whichever sorts last, so a
    copy-paste in a pose file would quietly render a different arm than it names.
    Nothing downstream can notice, which is why this is refused here."""
    with pytest.raises(ValidationError, match="left_elbow_joint"):
        RobotInScene(
            place="living-room",
            at="floor-0",
            facing="floor-1",
            joints=(("left_elbow_joint", 0.4), ("left_elbow_joint", 0.9)),
        )


def test_one_joint_named_twice_with_the_same_value_is_still_refused() -> None:
    """A harmless duplicate is still a mistake, and accepting it would make the
    rule depend on the values rather than on the names."""
    with pytest.raises(ValidationError, match="left_elbow_joint"):
        RobotInScene(
            place="living-room",
            at="floor-0",
            facing="floor-1",
            joints=(("left_elbow_joint", 0.4), ("left_elbow_joint", 0.4)),
        )


def test_a_body_this_benchmark_does_not_have_is_refused_at_construction() -> None:
    """Which is why nothing downstream checks: the scene cannot express it."""
    with pytest.raises(ValidationError):
        RobotInScene(place="living-room", at="floor-0", facing="floor-1", body="atlas")


def test_there_is_one_body_so_nothing_has_to_choose_between_them() -> None:
    """A guard, not a fact worth knowing.

    The renderer loads the G1 unconditionally because the vocabulary permits
    nothing else. Adding a second body has to make that a choice, and this is
    what fails when somebody adds one without doing so.
    """
    assert get_args(Body) == ("unitree_g1_29dof",)


# -- where the eyes look -------------------------------------------------------------


def _person(**over) -> PersonInScene:
    base = dict(
        avatar="Female_Adult_01",
        place="living-room",
        at="floor-1",
        posture="standing",
        mood="neutral",
        occupation="home",
    )
    return PersonInScene(**{**base, **over})


def test_lookat_names_the_robot_a_person_or_a_thing() -> None:
    _scene(people={"emily": _person(lookat="robot")})
    _scene(
        people={"emily": _person(lookat="tom"), "tom": _person(at="floor-2")},
    )
    _scene(
        people={"emily": _person(lookat="cup-0")},
        things={"cup-0": ThingInScene(kind="cup", place="living-room", at="surface-0")},
    )


def test_nobody_is_named_robot() -> None:
    # `lookat: robot` reserves the word; a cast member with that name would
    # silently be looked past forever.
    with pytest.raises(ValidationError, match="reserves"):
        _scene(people={"robot": _person()})


def test_lookat_at_nothing_present_is_refused() -> None:
    with pytest.raises(ValidationError, match="ghost"):
        _scene(people={"emily": _person(lookat="ghost")})


def test_looking_at_yourself_is_refused() -> None:
    with pytest.raises(ValidationError, match="emily"):
        _scene(people={"emily": _person(lookat="emily")})


def test_the_gaze_is_in_the_picture_key() -> None:
    at_robot = _scene(people={"emily": _person(lookat="robot")})
    resting = _scene(people={"emily": _person()})
    assert at_robot.view().digest() != resting.view().digest()
