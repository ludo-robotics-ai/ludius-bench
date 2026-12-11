"""Explicit clear-room worlds for clock and speech tests."""

from reaction_fixtures import errand_world
from sights import open_sights

from ludius.house.doors import Doors
from ludius.house.places import Places


def simple_world(tmp_path):
    world = errand_world(tmp_path)
    base = world.places.rooms[0]
    rooms = tuple(
        base.model_copy(
            update={
                "name": name,
                "anchors": tuple(
                    a.model_copy(update={"at": (a.at[0] + offset, a.at[1], a.at[2])})
                    for a in base.anchors
                ),
            }
        )
        for name, offset in [("living-room", 0), ("kitchen", 10)]
    )
    places = Places(house_key=world.places.house_key, rooms=rooms)
    spots = {f"{r.name}/{a.name}": a.at for r in rooms for a in r.anchors if a.kind == "floor"}
    targets, sights = open_sights(spots, [f"{r.name}/{a.name}" for r in rooms for a in r.anchors])
    return world.model_copy(
        update={
            "places": places,
            "doors": Doors(house_key="k", leaves=()),
            "nav": world.nav.model_copy(
                update={
                    "edges": (),
                    "cover": ("living-room/floor-0",),
                    "sight_targets": targets,
                    "sights": sights,
                }
            ),
        }
    )
