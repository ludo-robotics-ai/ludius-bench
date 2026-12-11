"""Shared distance boundaries for picking up and placing objects."""

import pytest
from test_walk import sim, world

from ludius.scene import ThingInScene


@pytest.mark.parametrize("command", ["pickup", "place"])
@pytest.mark.parametrize(
    "distance, outcome", [(1.1, "success"), (1.5, "success"), (1.5001, "out_of_reach")]
)
def test_object_manipulation_distance_boundary(tmp_path, command, distance, outcome):
    w = world(tmp_path, ["cup" if command == "pickup" else "desk"])
    room = w.places.rooms[0]
    anchors = tuple(
        a.model_copy(update={"at": (0.125 + distance, 0.125, a.at[2])})
        if a.name == "surface-0"
        else a
        for a in room.anchors
        if a.name not in {"surface-1", "surface-2"}
    )
    w = w.model_copy(
        update={
            "places": w.places.model_copy(
                update={"rooms": (room.model_copy(update={"anchors": anchors}),)}
            )
        }
    )
    held = command == "place"
    thing = ThingInScene(
        kind="cup", place=None if held else "hall", at=None if held else "surface-0"
    )
    s = sim(tmp_path, w, things={"cup-0": thing}, holding={"right": "cup-0"} if held else {})
    s.issue(command, {"target": "the desk" if held else "the cup"})
    assert s.advance().output == outcome
    if outcome == "success":
        if held:
            assert s.scene.things["cup-0"].at == "surface-0"
            assert s.scene.robot.holding == {}
        else:
            assert s.scene.robot.holding == {"right": "cup-0"}
    else:
        assert s.scene.things["cup-0"] == thing
