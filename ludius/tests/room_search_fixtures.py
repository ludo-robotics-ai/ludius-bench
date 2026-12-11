"""Measured room-search geometry, including adjacent-room-only surface views."""

from itertools import pairwise

from sights import open_sights
from test_room_navigation import room_world

from ludius.house.doors import Doors
from ludius.house.nav import Edge, pack_sights
from ludius.house.objects import FurnitureCard, Objects
from ludius.house.places import Anchor, Places, Room


def search_world(tmp_path, alternate=False):
    w = room_world(tmp_path, alternate)
    used = {s for e in w.nav.edges for s in (e.a, e.b)}
    places = w.places.model_copy(
        update={
            "rooms": tuple(
                r.model_copy(
                    update={"anchors": tuple(a for a in r.anchors if f"{r.name}/{a.name}" in used)}
                )
                for r in w.places.rooms
            )
        }
    )
    targets, sights = open_sights(sorted(used), sorted(used))
    return w.model_copy(
        update={
            "places": places,
            # The desk the bedroom surface spots rest on, so a thing there is
            # listed on it the way a baked house lists it.
            "objects": Objects(
                house_key="k",
                looks_model="test",
                looks_prompt=1,
                cards=(
                    FurnitureCard(
                        id="desk",
                        kind="desk",
                        room="bedroom",
                        box_lo=(0.3, 0.6, 0.0),
                        box_hi=(1.2, 1.0, 0.75),
                        against_wall=True,
                        looks="A plain desk.",
                    ),
                ),
            ),
            "nav": w.nav.model_copy(update={"sight_targets": targets, "sights": sights}),
        }
    )


def adjacent_world(tmp_path):
    w = search_world(tmp_path)
    points = {"hall": [(0, 0, 0), (1, 0, 0)], "bedroom": [(2, 0, 0), (3, 0, 0)]}
    rooms = []
    for name, coords in points.items():
        anchors = [
            Anchor(name=f"floor-{i}", kind="floor", at=at, clear_m=1) for i, at in enumerate(coords)
        ]
        if name == "bedroom":
            anchors.append(
                Anchor(
                    name="surface-0", kind="surface", at=(1, 0.2, 0.8), clear_m=0.2, source="desk"
                )
            )
        rooms.append(Room(name=name, floor_area_m2=10, anchors=tuple(anchors)))
    places = Places(house_key="k", rooms=tuple(rooms))
    names = [f"{room}/floor-{i}" for room in points for i in range(2)]
    edges = tuple(Edge(a=min(a, b), b=max(a, b), d_m=1) for a, b in pairwise(names))
    targets = (*names, "bedroom/surface-0")
    sees = {name: {name} for name in names}
    sees["hall/floor-1"].add("bedroom/surface-0")
    return w.model_copy(
        update={
            "places": places,
            "doors": Doors(house_key="k", leaves=()),
            "nav": w.nav.model_copy(
                update={
                    "edges": edges,
                    "sight_targets": targets,
                    "sights": pack_sights(sees, targets),
                }
            ),
        }
    )


def sight_only_world(tmp_path):
    w = search_world(tmp_path, alternate=True)
    room = w.places.room("bedroom")
    room = room.model_copy(
        update={
            "anchors": (
                *room.anchors,
                Anchor(
                    name="surface-0", kind="surface", at=(0.5, 0.8, 0.8), clear_m=0.2, source="desk"
                ),
            )
        }
    )
    places = w.places.model_copy(
        update={"rooms": tuple(room if r.name == room.name else r for r in w.places.rooms)}
    )
    targets = (*w.nav.sight_targets, "bedroom/surface-0")
    sees = {s: {t for t in w.nav.sight_targets if w.nav.sees(s, t)} for s in w.spots()}
    sees["hall/floor-2"].add("bedroom/surface-0")
    door = w.doors.leaves[0].model_copy(update={"center": (0, 0.4, 1), "half": (0.1, 0.02, 1)})
    return w.model_copy(
        update={
            "places": places,
            "doors": Doors(house_key="k", leaves=(door,)),
            "nav": w.nav.model_copy(
                update={
                    "sight_m": 1.3,
                    "sight_targets": targets,
                    "sights": pack_sights(sees, targets),
                }
            ),
        }
    )
