"""The world's static context, handed to the commands that need more than a scene.

A walk plans against the nav graph, the furniture cards and the matcher; none
of that is scene state, and none of it belongs inside a command's arguments.
`World` is the one bundle the simulator holds and a command's `plan` reads —
the scene stays what is true right now, the world what is true all week.

`kind_looks` and `thing_kinds` are empty only for a scenario that puts out no
thing; one that does gets every kind it uses in both, checked at boot.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from pydantic import BaseModel, ConfigDict, PrivateAttr

from ludius import chat
from ludius.house import (
    BODY_R_M,
    CARD_SIGHT_SAMPLE_COUNT,
    SIGHT_AIM_RISE,
    Anchor,
    Doors,
    FloorPlacements,
    Nav,
    Objects,
    Places,
    card_sight_samples,
    spot_name,
)
from ludius.house.occupancy import robot_motion_blocked
from ludius.scene import Scene
from ludius.simulator.locate import Located, locate, object_room
from ludius.simulator.matcher import Resolution, Resolutions, catalogue, match
from ludius.simulator.topology import Floor, Topology, movement_key
from ludius.things import ThingKind
from ludius.things.looks import KindLook

RECENT = 32


def _keep_recent(cache: dict, key, value) -> None:
    """Insert, dropping the least recently used entry past `RECENT`: the scene
    states a week passes through are many, and the ones asked again are the
    ones asked lately. `_recall` is the read that keeps an entry recent."""
    cache[key] = value
    while len(cache) > RECENT:
        del cache[next(iter(cache))]


def _recall(cache: dict, key):
    """The cached value for `key`, moved to the recent end, or None."""
    found = cache.pop(key, None)
    if found is not None:
        cache[key] = found
    return found


def surface_spots(places: Places) -> dict[str, list[tuple[str, Anchor]]]:
    """Which furniture carries surface spots: the anchors say whose top they
    were measured on, in the bake's own openness order within each room."""
    spots_of: dict[str, list[tuple[str, Anchor]]] = {}
    for room in places.rooms:
        for anchor in room.anchors:
            if anchor.kind == "surface":
                spots_of.setdefault(anchor.source, []).append((room.name, anchor))
    return spots_of


class World(BaseModel):
    """Everything a walk plans against, none of it scene state."""

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    _navigation: dict[tuple[tuple[str, ...], tuple[str, ...]], Nav] = PrivateAttr(
        default_factory=dict
    )
    # The floor-placement projection of the navigation, and the topology, per
    # scene state (`movement_key`). Bounded: a week has more distinct states
    # than a run wants to keep, and the recent ones are the ones asked again.
    _floor_navigation: dict[tuple, Nav] = PrivateAttr(default_factory=dict)
    _floors: dict[tuple, Floor] = PrivateAttr(default_factory=dict)
    _spots: dict[str, tuple[float, float, float]] | None = PrivateAttr(default=None)

    places: Places
    floor_placements: FloorPlacements | None = None
    nav: Nav
    doors: Doors
    # Per leaf, the floor spots it stands over while open (`house/door_swing.py`).
    door_swings: dict[str, tuple[str, ...]]
    objects: Objects
    thing_kinds: dict[str, ThingKind]
    kind_looks: dict[str, KindLook]
    # What the household calls each room (the scenario's `room_labels`), for the matcher.
    room_names: dict[str, str] = {}
    resolutions_path: Path
    cache_dir: Path | None = None
    post: Callable[[dict], dict] = chat.post
    # The run's resolutions, read once on the first sentence.
    _resolutions: Resolutions | None = PrivateAttr(default=None)

    def model_copy(self, *, update=None, deep=False):
        copied = super().model_copy(update=update, deep=deep)
        # Geometry may change in a copy; cached projections belong to one world.
        copied._navigation = {}
        copied._resolutions = None
        copied._floor_navigation = {}
        copied._floors = {}
        copied._spots = None
        return copied

    def spots(self) -> dict[str, tuple[float, float, float]]:
        """Every floor spot, room-qualified, as the route functions take them.
        The places are frozen, so this is built once and handed out; a caller
        that changes it changes it for every later caller, so none does."""
        if self._spots is None:
            self._spots = {
                spot_name(room.name, a.name): a.at
                for room in self.places.rooms
                for a in room.of_kind("floor")
            }
        return self._spots

    def topology(self, scene: Scene) -> Topology:
        """Where a body can stand in this scene (`topology.py`). The floor under
        it is shared by every scene with the same `movement_key`; the topology
        itself is bound to this scene."""
        key = movement_key(scene)
        floor = _recall(self._floors, key)
        if floor is None:
            floor = Floor(scene, self)
            _keep_recent(self._floors, key, floor)
        return Topology(scene, self, floor)

    def navigation(self, scene: Scene) -> Nav:
        nav = self._door_navigation(scene)
        if not any(p.floor_placement for p in scene.people.values()):
            return nav
        key = movement_key(scene)
        found = _recall(self._floor_navigation, key)
        if found is not None:
            return found
        spots = self.spots()
        edges = tuple(
            e
            for e in nav.edges
            if not robot_motion_blocked(scene, spots[e.a], spots[e.b], self.floor_placements)
        )
        targets = tuple(
            sorted({p.floor_placement for p in scene.people.values() if p.floor_placement})
        )
        sights = {}
        for source, packed in nav.sights.items():
            bits = int(packed, 16)
            for index, target in enumerate(targets, start=len(nav.sight_targets)):
                if self.sees(scene, source, target, body=True):
                    bits |= 1 << index
            sights[source] = format(bits, "x")
        projected = nav.model_copy(
            update={
                "edges": edges,
                "sight_targets": (*nav.sight_targets, *targets),
                "sights": sights,
            }
        )
        _keep_recent(self._floor_navigation, key, projected)
        return projected

    def _door_navigation(self, scene: Scene) -> Nav:
        closed = self.doors.closed(scene.closed_doors)
        people = tuple(
            (person.place, self.places.room(person.place).anchor(person.at).at)
            for person in scene.people.values()
            if person.place is not None and person.floor_placement is None
        )
        blocked = tuple(
            door
            for door in self.doors.leaves
            if any(door.person_blocks(room, at) for room, at in people)
        )
        if not closed and not blocked:
            return self.nav
        key = (tuple(sorted(scene.closed_doors)), tuple(sorted(d.id for d in blocked)))
        if key in self._navigation:
            return self._navigation[key]
        spots = self.spots()

        def raised(at):
            return at[0], at[1], at[2] + self.nav.eye_m

        edges = tuple(
            e
            for e in self.nav.edges
            if not any(
                d.blocks(raised(spots[e.a]), raised(spots[e.b]), BODY_R_M)
                for d in (*closed, *blocked)
            )
        )
        aims = {
            spot_name(r.name, a.name): (
                a.at[0],
                a.at[1],
                a.at[2] + SIGHT_AIM_RISE[a.kind],
            )
            for r in self.places.rooms
            for a in r.anchors
        }
        cards = {card.id: card for card in self.objects.cards}
        sample_columns = {target: i for i, target in enumerate(self.nav.card_sight_targets)}
        sample_mask = (1 << CARD_SIGHT_SAMPLE_COUNT) - 1
        sights = {}
        card_samples = {}
        for spot, packed in self.nav.sights.items():
            bits = int(packed, 16)
            sample_bits = (
                int(self.nav.card_sight_samples[spot], 16) if self.nav.card_sight_targets else 0
            )
            for i, target in enumerate(self.nav.sight_targets):
                if not bits & (1 << i):
                    continue
                if target in cards:
                    original = self.nav.card_samples(spot, target)
                    remaining = sum(
                        1 << sample_index
                        for sample_index, sample in enumerate(card_sight_samples(cards[target]))
                        if original & (1 << sample_index)
                        and not any(
                            d.id != target and d.blocks(raised(spots[spot]), sample) for d in closed
                        )
                    )
                    shift = CARD_SIGHT_SAMPLE_COUNT * sample_columns[target]
                    sample_bits = (sample_bits & ~(sample_mask << shift)) | (remaining << shift)
                    if not remaining:
                        bits &= ~(1 << i)
                elif any(d.blocks(raised(spots[spot]), aims[target]) for d in closed):
                    bits &= ~(1 << i)
            sights[spot] = format(bits, "x")
            if self.nav.card_sight_targets:
                card_samples[spot] = format(sample_bits, "x")
        projected = self.nav.model_copy(
            update={"edges": edges, "sights": sights, "card_sight_samples": card_samples}
        )
        self._navigation[key] = projected
        return projected

    def sees(self, scene: Scene, spot: str, target: str, *, body=False) -> bool:
        if "/fall-" in spot or "/fall-" in target:
            catalog = self.floor_placements
            if catalog is None:
                raise ValueError("floor perception requires baked placements")
            if not catalog.visible(spot, target, body=body):
                return False
            origin = catalog.point(spot)
            endpoints = (
                tuple(
                    point
                    for i, point in enumerate(catalog.get(target).body_points)
                    if catalog.body_samples[spot + "|" + target] & (1 << i)
                )
                if body
                else (catalog.point(target),)
            )
            return any(
                not any(d.blocks(origin, end) for d in self.doors.closed(scene.closed_doors))
                for end in endpoints
            )
        return self.navigation(scene).sees(spot, target)

    def scope(
        self,
        scene: Scene,
        *,
        room: str | None = None,
        reach: str | None = None,
        everyone: bool = False,
    ) -> set[str] | None:
        """The ids `resolve` matches a sentence against, None for the whole house.

        ``room`` restricts matching to what is in that room now: its furniture,
        the things located there, and the people standing in it. A hand only
        reaches what is in the robot's own room, so the commands that reach
        match against that room — the same list a search of it matched against,
        not a house-wide list five times longer that loses the same sentence.
        ``reach``, the spot the hand works from, adds what an arm on it reaches
        across the room's edge: a room open to the next one with no wall between
        puts furniture of the next one within reach (from an entrance, a
        living-room side table).
        ``everyone`` keeps every person of the house in a room's scope, wherever
        they are: a name binds only to a person the catalogue lists, and without
        it a bathroom search for a person who is out could match a towel.
        """
        ids = None
        if room is not None:
            ids = {name for name in scene.things if object_room(name, scene, self.objects) == room}
            ids.update(card.id for card in self.objects.cards if card.room == room)
            ids.update(
                name for name, person in scene.people.items() if everyone or person.place == room
            )
        if reach is not None:
            near = [*scene.things, *(card.id for card in self.objects.cards)]
            ids = (ids or set()) | {
                n for _, n, _ in self.topology(scene).within_arms_reach(reach, near)
            }
        return ids

    def resolve(
        self,
        sentence: str,
        scene: Scene,
        *,
        category: str | None = None,
        room: str | None = None,
        reach: str | None = None,
        everyone: bool = False,
    ) -> Resolution:
        """One sentence against the catalogue as it stands, through the layers, in
        `scope`'s ids. ``category`` restricts the catalogue to people or objects
        before matching."""
        ids = self.scope(scene, room=room, reach=reach, everyone=everyone)
        entries = catalogue(
            scene, self.objects, self.places, self.kind_looks, ids=ids, room_names=self.room_names
        )
        if category is not None:
            entries = tuple(e for e in entries if (e.id in scene.people) == (category == "person"))
        if self._resolutions is None:
            self._resolutions = Resolutions(self.resolutions_path)
        return match(
            sentence,
            entries,
            kinds=frozenset(card.kind for card in self.objects.cards),
            resolutions=self._resolutions,
            cache_dir=self.cache_dir,
            post=self.post,
        )

    def names(self, scene: Scene) -> dict[str, dict[str, str]]:
        """What the ids in a run's records are, for a reader who sees only ids:
        each thing's label and looks, and the furniture under each room spot
        that rests on some. A judge shown `aria-room` `surface-0` alone passed
        a pencil put back on the desk as put on a bedside table, and one shown
        three towels labelled `towel` passed the robot taking the lavender one
        Aria had claimed as taking the white one."""
        cards = {card.id: card.kind for card in self.objects.cards}
        looks = {kind: self.kind_looks[kind] for kind in {t.kind for t in scene.things.values()}}
        return {
            "things": {
                name: f"{looks[thing.kind].label}: {looks[thing.kind].looks}"
                for name, thing in sorted(scene.things.items())
            },
            "spots": {
                spot_name(room.name, anchor.name): cards[anchor.source]
                for room in self.places.rooms
                for anchor in room.anchors
                if anchor.source is not None
            },
        }

    def room_of(self, name: str, scene: Scene) -> str | None:
        """The one room `name` is in: a person's place, a thing's or a card's
        room. None for a closed door, which stands between two."""
        if name in scene.people:
            return scene.people[name].place
        if name in scene.closed_doors:
            return None
        return object_room(name, scene, self.objects)

    def whereabouts(self, name: str, scene: Scene) -> Located:
        # Furniture cards describe the baked open leaf. A closed door's
        # physical centre moves; turning toward the old card can miss a knock.
        if name in scene.closed_doors:
            door = next((d for d in self.doors.leaves if d.id == name), None)
            if door is None:
                raise KeyError(f"{name}: closed door has no matching leaf in this house")
            return Located(
                kind="door",
                key=name,
                at=door.center,
                width_m=2 * max(door.half[:2]),
                height_m=2 * door.half[2],
            )
        return locate(
            name, scene, self.places, self.objects, self.thing_kinds, self.floor_placements
        )
