"""One call answers where anything is and how big it is.

The catalogue is in two places — furniture keyed to the house, things in the
scene — and a person is a third shape again. Without this seam every command
would carry a three-way branch, and pick-and-place would have to find all
three. Nothing that calls `locate` knows which kind it got, and that is the
point.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from ludius.house import BODY_R_M, PERSON_HEIGHT_M, Objects, Places, spot_name
from ludius.house.occupancy import actor_geometry
from ludius.scene import Scene
from ludius.things import ThingKind

# What a person answers for size. The width is the body cylinder every anchor
# was measured for; the height is the measured figure places.py keeps beside
# its face-rise, imported rather than restated so the two cannot drift.
PERSON_WIDTH_M = 2 * BODY_R_M


class Located(BaseModel):
    """Where something is, how big it is, and the word for what it is.

    `key` is the name the sight table knows the location by — the
    room-qualified anchor a thing rests on or a person stands on, or the
    furniture card's own id. Everything the world tracks lives on one of
    those, which is what lets sight be a baked table at all.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: str
    key: str
    at: tuple[float, float, float]
    width_m: float = Field(gt=0)
    height_m: float = Field(gt=0)


def _holders_spot(name: str, scene: Scene, places: Places):
    """Wherever the hand that holds this thing stands: the robot's spot or the
    person's — a search for "the cup" finds whoever has it. A holder out of
    the house takes the thing out with them: no spot to answer, the same
    refusal their own name gets."""
    if name in scene.robot.holding.values():
        return scene.robot.place, places.room(scene.robot.place).anchor(scene.robot.at)
    for person, p in scene.people.items():
        if name in p.holding.values():
            if p.place is None or p.at is None:
                raise ValueError(
                    f"{name} is in {person}'s hand, and {person} is not in the house right now"
                )
            return p.place, places.room(p.place).anchor(p.at)
    raise ValueError(f"{name} has no spot and no hand — a scene this invalid cannot be located in")


def locate(
    name: str,
    scene: Scene,
    places: Places,
    objects: Objects,
    thing_sizes: dict[str, ThingKind],
    floor_placements=None,
) -> Located:
    """Answer for a person, a thing or a piece of furniture, in that order.

    People first because their names are the only free-text ones; a thing's id
    and a card's id cannot collide with a cast name that follows the person
    pattern, and the bake's ids cannot collide with `<kind>-<n>`.
    """
    person = scene.people.get(name)
    if person is not None:
        if person.place is None:
            raise ValueError(f"{name} is not in the house right now")
        if person.posture == "lying_on_floor":
            geometry = actor_geometry(name, scene, places, floor_placements)
            lo, hi = geometry.bounds_min, geometry.bounds_max
            return Located(
                kind="person",
                key=geometry.key,
                at=geometry.at,
                width_m=max(hi[0] - lo[0], hi[1] - lo[1]),
                height_m=hi[2] - lo[2],
            )
        spot = places.room(person.place).anchor(person.at)
        return Located(
            kind="person",
            key=spot_name(person.place, spot.name),
            at=spot.at,
            width_m=PERSON_WIDTH_M,
            height_m=PERSON_HEIGHT_M,
        )

    thing = scene.things.get(name)
    if thing is not None:
        if thing.kind not in thing_sizes:
            raise KeyError(
                f"{thing.kind!r} has no measured size — the object bake's published "
                "indexes do not cover this kind"
            )
        # The loader's own type, not a bare tuple: a pydantic model unpacks
        # into (field, value) pairs without raising, so a tuple parameter here
        # would take the loader's output and misbehave three frames later.
        size = thing_sizes[thing.kind]
        if thing.inside is not None:
            parent = locate(thing.inside, scene, places, objects, thing_sizes, floor_placements)
            return Located(
                kind=thing.kind,
                key=parent.key,
                at=parent.at,
                width_m=size.width_m,
                height_m=size.height_m,
            )
        if thing.place is None or thing.at is None:
            room_name, spot = _holders_spot(name, scene, places)
        else:
            room_name, spot = thing.place, places.room(thing.place).anchor(thing.at)
        return Located(
            kind=thing.kind,
            key=spot_name(room_name, spot.name),
            at=spot.at,
            width_m=size.width_m,
            height_m=size.height_m,
        )

    for card in objects.cards:
        if card.id == name:
            return Located(
                kind=card.kind,
                key=card.id,
                at=card.at,
                width_m=card.size_m[0],
                height_m=card.size_m[1],
            )

    raise KeyError(f"nothing in this world answers to {name!r}")


def object_room(name: str, scene: Scene, objects: Objects) -> str | None:
    """Room ownership without requiring an away holder to have a location."""
    if name in scene.things:
        thing = scene.things[name]
        if thing.inside is not None:
            return object_room(thing.inside, scene, objects)
        if thing.place is not None:
            return thing.place
        if name in scene.robot.holding.values():
            return scene.robot.place
        for person in scene.people.values():
            if name in person.holding.values():
                return person.place
        raise ValueError(f"{name} has no spot and no hand")
    for card in objects.cards:
        if card.id == name:
            return card.room
    raise KeyError(f"nothing in this world answers to {name!r}")
