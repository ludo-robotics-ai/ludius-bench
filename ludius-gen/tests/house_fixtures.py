"""A door, a one-room house and a two-room doorway world the generator's
output is checked against."""

from ludius.house import doors
from ludius.house.doors import Doors
from ludius.house.nav import Edge
from ludius.house.places import Anchor, Places, Room
from reaction_fixtures import errand_world, scene_with


def leaf(**changes):
    return doors.Door.model_validate(
        dict(
            id="PanelDoorFactory.leaf",
            rooms=("hallway", "bedroom"),
            approaches={"hallway": "hallway/floor-0", "bedroom": "bedroom/floor-0"},
            reachable=("hallway/floor-0", "bedroom/floor-0"),
            center=(0.0, 0.0, 1.0),
            half=(0.05, 0.5, 1.0),
            yaw=0.0,
            open_z=0.0,
            closed_z=1.57079632679,
            **changes,
        )
    )


def places() -> Places:
    return Places(
        house_key="k",
        rooms=(
            Room(
                name="living-room",
                floor_area_m2=20.0,
                anchors=(
                    Anchor(name="floor-0", kind="floor", at=(1.0, 1.0, 0.14), clear_m=0.9),
                    Anchor(name="floor-1", kind="floor", at=(2.0, 1.0, 0.14), clear_m=0.5),
                    Anchor(
                        name="surface-0",
                        kind="surface",
                        at=(1.5, 2.0, 0.74),
                        clear_m=0.2,
                        source="SimpleDeskFactory(1).spawn_asset(1)",
                    ),
                    Anchor(
                        name="surface-1",
                        kind="surface",
                        at=(2.5, 2.0, 0.74),
                        clear_m=0.1,
                        source="SimpleDeskFactory(1).spawn_asset(1)",
                    ),
                ),
            ),
        ),
    )


def doorway_world(tmp_path):
    anchors = {
        "hallway": [(-1, 0, 0), (-1, 0.5, 0), (-1, 3, 0), (0, 0, 0), (-2, 0, 0)],
        "bedroom": [(1, 0, 0), (1, 0.5, 0), (1, 3, 0)],
    }
    places = Places(
        house_key="k",
        rooms=tuple(
            Room(
                name=r,
                floor_area_m2=10,
                anchors=tuple(
                    Anchor(name=f"floor-{i}", kind="floor", at=at, clear_m=1)
                    for i, at in enumerate(points)
                ),
            )
            for r, points in anchors.items()
        ),
    )
    pairs = [
        ("hallway/floor-0", "bedroom/floor-0"),
        ("hallway/floor-1", "bedroom/floor-1"),
        ("hallway/floor-0", "bedroom/floor-1"),
        ("hallway/floor-2", "bedroom/floor-2"),
        ("hallway/floor-4", "hallway/floor-0"),
    ]
    world = errand_world(tmp_path)
    nav = world.nav.model_copy(
        update={
            "edges": tuple(Edge(a=min(a, b), b=max(a, b), d_m=2) for a, b in pairs),
            "sight_targets": ("bedroom/floor-0",),
            "sights": {s: "1" for s in [a for a, b in pairs]},
            "card_sight_targets": (),
            "card_sight_samples": {},
        }
    )
    doors = Doors(
        house_key="k",
        leaves=(leaf(), leaf().model_copy(update={"id": "alternate", "center": (0, 3, 1)})),
    )
    world = world.model_copy(update={"places": places, "nav": nav, "doors": doors})
    scene = scene_with({})
    person = scene.people["emily"].model_copy(update={"place": "hallway", "at": "floor-3"})
    scene = scene.model_copy(update={"people": {"emily": person}})
    return world, scene
