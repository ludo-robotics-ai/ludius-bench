"""Partition the corridor at its first doorway for speech lifecycle tests."""

from ludius.house.places import Room


def separate_listener(world, scene):
    room = world.places.room("hall")
    moved = {"floor-0", "floor-1"}
    renames = {f"hall/{name}": f"bedroom/{name}" for name in moved}
    bedroom = Room(
        name="bedroom",
        floor_area_m2=4.0,
        anchors=tuple(a for a in room.anchors if a.name in moved),
    )
    hall = room.model_copy(
        update={"anchors": tuple(a for a in room.anchors if a.name not in moved)}
    )
    nav = world.nav.model_copy(
        update={
            "edges": tuple(
                e.model_copy(
                    update=dict(
                        zip(("a", "b"), sorted(renames.get(k, k) for k in (e.a, e.b)), strict=True)
                    )
                )
                for e in world.nav.edges
            ),
            "sights": {renames.get(k, k): v for k, v in world.nav.sights.items()},
            "sight_targets": tuple(renames.get(k, k) for k in world.nav.sight_targets),
        }
    )
    world = world.model_copy(
        update={"places": world.places.model_copy(update={"rooms": (hall, bedroom)}), "nav": nav}
    )
    scene = scene.model_copy(
        update={
            "people": {
                k: p.model_copy(update={"place": "bedroom"}) for k, p in scene.people.items()
            }
        }
    )
    return world, scene
