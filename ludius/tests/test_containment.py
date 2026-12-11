"""Real command transitions and pure scoring for measured single-slot cavities."""

from datetime import timedelta

import pytest
from pydantic import ValidationError
from test_place import HELD, sim
from test_walk import START, world

from ludius.episodes.evaluation import ObjectInContainer, ObjectInRoom
from ludius.scene import Scene, ThingInScene
from ludius.scoring.checks import evaluate_check
from ludius.things import ThingKind
from ludius.things.kinds import ContainerInterior
from ludius.things.looks import KindLook


def setup(tmp_path, *, interior=True, width=0.3, full=False):
    w = world(tmp_path, ["bin"])
    cavity = (
        ContainerInterior(lower=(-width / 2, -width / 2, 0.02), upper=(width / 2, width / 2, 0.4))
        if interior
        else None
    )
    w = w.model_copy(
        update={
            "thing_kinds": {
                **w.thing_kinds,
                "bin": ThingKind(footprint_m=(0.4, 0.4), height_m=0.5, container=cavity),
            },
            "kind_looks": {
                **w.kind_looks,
                "bin": KindLook(label="bin", looks="An open storage bin."),
            },
        }
    )
    things = {"cup-0": HELD, "bin-0": ThingInScene(kind="bin", place="hall", at="surface-0")}
    if full:
        things["cup-1"] = ThingInScene(kind="cup", place=None, at=None, inside="bin-0")
    return sim(tmp_path, w, things, {"right": "cup-0"})


def test_insertion_releases_only_on_completion_and_scores_membership(tmp_path):
    s = setup(tmp_path)
    key = s.scene.view().digest()
    s.issue("put_inside", {"target": "the bin"})
    s.advance(until=START + timedelta(seconds=1))
    assert s.scene.robot.holding == {"right": "cup-0"}
    assert s.scene.things["cup-0"].inside is None
    event = s.advance()
    assert event.output == "success"
    assert s.scene.robot.holding == {}
    assert s.scene.things["cup-0"].inside == "bin-0"
    assert s.scene.view().digest() != key
    assert s.scene.view().contained == (("cup-0", "cup", "bin-0"),)
    state = s.scene.model_dump(mode="json")
    assert evaluate_check(
        ObjectInContainer(kind="object_in_container", object_id="cup-0", container_id="bin-0"),
        state,
        [],
    )
    assert evaluate_check(
        ObjectInRoom(kind="object_in_room", object_id="cup-0", room_id="hall"), state, []
    )
    Scene.model_validate(state)


def test_stopping_insertion_retains_the_item(tmp_path):
    s = setup(tmp_path)
    command = s.issue("put_inside", {"target": "the bin"})
    s.advance(until=START + timedelta(seconds=1))
    s.issue("stop", {"command_id": command})
    assert s.scene.robot.holding == {"right": "cup-0"}
    assert s.scene.things["cup-0"].inside is None


@pytest.mark.parametrize(
    "kwargs,result,reason",
    [
        ({"interior": False}, "failed", "does not go in there"),
        ({"width": 0.05}, "failed", "does not go in there"),
        ({"full": True}, "no_room", "no room"),
    ],
)
def test_unusable_cavities_never_release_the_item(tmp_path, kwargs, result, reason):
    s = setup(tmp_path, **kwargs)
    s.issue("put_inside", {"target": "the bin"})
    event = s.advance()
    assert (event.output, event.reason) == (result, reason)
    assert s.scene.robot.holding == {"right": "cup-0"}
    assert s.scene.things["cup-0"].inside is None


def test_house_furniture_is_no_container_and_says_so(tmp_path):
    # #155: a kitchen sink is house furniture, not a measured cavity. The arm
    # tries, keeps the item, and the reason says it does not go in there.
    s = sim(tmp_path, world(tmp_path, ["sofa"]), {"cup-0": HELD}, {"right": "cup-0"}, "floor-7")
    s.issue("put_inside", {"target": "the sofa"})
    event = s.advance()
    assert (event.output, event.reason) == ("failed", "does not go in there")
    assert s.scene.robot.holding == {"right": "cup-0"}


@pytest.mark.parametrize("mode", ["unknown", "cycle", "held", "double"])
def test_invalid_container_ownership_is_rejected(tmp_path, mode):
    s = setup(tmp_path)
    data = s.scene.model_dump(mode="json")
    data["robot"]["holding"] = {}
    data["things"]["cup-0"]["inside"] = "bin-0"
    if mode == "unknown":
        data["things"]["cup-0"]["inside"] = "missing-0"
    elif mode == "cycle":
        data["things"]["bin-0"].update(place=None, at=None, inside="cup-0")
    elif mode == "held":
        data["robot"]["holding"] = {"right": "cup-0"}
    else:
        data["things"]["cup-1"] = {**data["things"]["cup-0"]}
    with pytest.raises(ValidationError):
        Scene.model_validate(data)


def test_contained_item_survives_catalogue_and_search_state_reads(tmp_path):
    from ludius.simulator.matcher import catalogue
    from ludius.simulator.search_route import object_state

    s = setup(tmp_path, full=True)
    assert any(
        e.id == "cup-1" and "Inside the bin (bin-0)" in e.words
        for e in catalogue(s.scene, s.world.objects, s.world.places, s.world.kind_looks)
    )
    assert object_state(s.scene, s.world, "hall")["cup-1"] == ("cup", "inside", "bin-0", "hall")


def test_pickup_clears_authored_world_orientation(tmp_path):
    from test_pickup import sim
    from test_walk import world

    from ludius.scene import ThingInScene

    w = world(tmp_path, ["cup"])
    s = sim(
        tmp_path,
        w,
        {"cup-0": ThingInScene(kind="cup", place="hall", at="surface-0", yaw=1.2)},
        robot_at="floor-4",
    )
    s.issue("pickup", {"target": "the cup"})
    assert s.advance().output == "success"
    assert s.scene.things["cup-0"].yaw is None
    Scene.model_validate(s.scene.model_dump())


def test_a_filled_container_cannot_be_lifted_with_an_unmeasured_loaded_grip(tmp_path):
    s = setup(tmp_path, full=True)
    s.issue("pickup", {"target": "the bin"})
    assert s.advance().output == "failed"
    assert s.scene.things["bin-0"].place == "hall"
    assert s.scene.things["cup-1"].inside == "bin-0"


def test_parent_surface_sight_does_not_reveal_a_contained_object(tmp_path):
    s = setup(tmp_path, full=True)
    here = s.scene.robot.place + "/" + s.scene.robot.at
    assert not s.world.topology(s.scene).in_view(here, ["cup-1"])
    assert not s.world.topology(s.scene).within_arms_reach(here, ["cup-1"])
