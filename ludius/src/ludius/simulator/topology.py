"""Where a body can stand, what it can reach and what it can see, given one scene.

This is the one answer to the first question: the walk graph, room routes
and a character's free floor all read it, so they agree on which spots people
occupy and whether a body on the floor blocks a spot.

Two layers, because two things change at different rates. The **floor** is
what depends only on who stands where, who lies where and which doors are
shut (`movement_key`): the occupied spots, the spots a fallen body blocks, and
the scene's navigation, which is the expensive part. `World.floor(scene)` keeps
one per distinct key, so a week of scenes that differ only in what a hand
holds or where a can rests shares one. The **topology** is that floor bound to
the scene actually being asked about, so every answer about a held thing, a
resting thing or the robot's own spot reads the present scene and never a
cached one. A topology costs nothing to make; make one per question.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable
from functools import cached_property
from typing import TYPE_CHECKING

from ludius.house import (
    MANIPULATION_REACH_M,
    Edge,
    Nav,
    split_spot,
    spot_name,
    walk_components,
)
from ludius.house.occupancy import robot_motion_blocked
from ludius.scene import Scene
from ludius.scene.model import FLOOR_ANCHOR_PATTERN
from ludius.simulator.locate import Located
from ludius.simulator.route import identify_within

if TYPE_CHECKING:
    from ludius.simulator.world import World

Point = tuple[float, float, float]


def floor_things(scene: Scene) -> frozenset[str]:
    """The floor spots a resting thing lies on. Only these change the floor:
    a can moved between shelves leaves every walk as it was."""
    return frozenset(
        spot_name(t.place, t.at)
        for t in scene.things.values()
        if t.place is not None and re.fullmatch(FLOOR_ANCHOR_PATTERN, t.at)
    )


def movement_key(scene: Scene) -> tuple:
    """What a floor depends on, as a hashable: who stands where, who lies
    where, what lies on the floor, which doors are shut. Two scenes with one
    key have one floor, so the engine compares keys to know whether a running
    walk must replan."""
    return (
        tuple(
            sorted(
                (name, p.place, p.at, p.floor_placement)
                for name, p in scene.people.items()
                if p.place is not None
            )
        ),
        tuple(sorted(floor_things(scene))),
        tuple(sorted(scene.closed_doors)),
    )


class Floor:
    """The part of a topology that `movement_key` decides. Built from the
    first scene seen with a key and shared by every later scene with it, which
    is why nothing here may read a field the key leaves out."""

    def __init__(self, scene: Scene, world: World) -> None:
        self._scene = scene
        self._world = world
        self.spots: dict[str, Point] = world.spots()
        # Spots a person stands on or a thing lies on; the robot's own is not
        # among them, because the questions below say whose spot to leave out
        # and the robot never blocks its own path. A box on a floor spot is in
        # the way the way a body is: nobody stands on it or walks through it.
        self.occupied: frozenset[str] = frozenset(
            spot_name(p.place, p.at) for p in scene.people.values() if p.place is not None
        ) | floor_things(scene)

    @cached_property
    def blocked(self) -> frozenset[str]:
        """Spots an open door leaf stands over, and spots a body lying on the
        floor blocks. The fallen body is measured once, on the first question
        about the floor, rather than once per spot per question; a question
        that never asks about the floor (a handover's middle reading a fallen
        receiver) never measures it, which is also what lets a scene say
        `lying_on_floor` in a world with no floor catalogue to measure against."""
        swung = frozenset(
            spot
            for door, spots in self._world.door_swings.items()
            if door not in self._scene.closed_doors
            for spot in spots
        )
        if not any(p.floor_placement for p in self._scene.people.values()):
            return swung
        return swung | frozenset(
            spot
            for spot, at in self.spots.items()
            if robot_motion_blocked(self._scene, at, at, self._world.floor_placements)
        )

    @cached_property
    def nav(self) -> Nav:
        """The scene's navigation: doors, doorways and floor bodies applied to
        the house's walk and sight graph. Built on first use; a floor asked
        only about spots never builds it."""
        return self._world.navigation(self._scene)


class Topology:
    def __init__(self, scene: Scene, world: World, floor: Floor) -> None:
        self.scene = scene
        self.world = world
        self.floor = floor

    @property
    def spots(self) -> dict[str, Point]:
        return self.floor.spots

    @property
    def nav(self) -> Nav:
        return self.floor.nav

    @property
    def occupied(self) -> frozenset[str]:
        return self.floor.occupied

    @property
    def blocked(self) -> frozenset[str]:
        return self.floor.blocked

    def free_floor(
        self, *, room: str | None = None, vacating: str | None = None
    ) -> dict[str, Point]:
        """Floor spots nobody stands on and no fallen body blocks, in one room
        or all. The robot's spot counts as taken: a character stepping onto it
        is the two-bodies-on-one-spot picture the renderer refuses. `vacating`
        is the actor whose own spot the action frees as it runs."""
        taken = set(self.occupied) | {spot_name(self.scene.robot.place, self.scene.robot.at)}
        if vacating is not None:
            actor = self.scene.people[vacating]
            if actor.place is not None:
                taken.discard(spot_name(actor.place, actor.at))
        return {
            spot: at
            for spot, at in self.spots.items()
            if spot not in taken
            and spot not in self.blocked
            and (room is None or split_spot(spot)[0] == room)
        }

    def movement_edges(self, here: str) -> tuple[Edge, ...]:
        """The walk graph a robot standing on `here` may use: no edge ends on a
        spot somebody stands on or a fallen body blocks. `here` itself stays,
        whoever the scene says is on it."""
        out = (self.occupied | self.blocked) - {here}
        return tuple(e for e in self.nav.edges if e.a not in out and e.b not in out)

    def standable(self, here: str) -> tuple[dict[str, Point], tuple[Edge, ...]]:
        """`movement_edges` narrowed to the piece `here` belongs to, with the
        spots of that piece: what a walk may plan over and end on. Whatever a
        removed spot walls off goes with it."""
        edges = self.movement_edges(here)
        keep = {
            name: at
            for name, at in self.spots.items()
            if name == here or (name not in self.occupied and name not in self.blocked)
        }
        piece = next(c for c in walk_components(keep, edges) if here in c)
        return {name: at for name, at in keep.items() if name in piece}, tuple(
            e for e in edges if e.a in piece
        )

    def sees(self, spot: str, key: str) -> bool:
        """Line of sight from `spot` to the catalogue key, in this scene."""
        return self.nav.sees(spot, key)

    def reaches(self, spot: str, target_at: Point, key: str) -> bool:
        """Whether an arm on `spot` reaches `key` at `target_at`: flat distance
        against the arm's promise, plus line of sight.

        Reach is measured at the spots, not at the furniture: a long shelf's
        centre can stand within arm's promise while the spot the thing would
        land on does not, and the promise is about where the hand goes. A
        spot a metre away through a wall is not one the arm can promise
        either. The robot's `place` and a character's `put_down` and `pick_up`
        share this one rule."""
        own = self.spots[spot]
        flat = math.hypot(target_at[0] - own[0], target_at[1] - own[1])
        return flat <= MANIPULATION_REACH_M and self.nav.sees(spot, key)

    def reaching(
        self, target_at: Point, key: str, candidates: dict[str, Point]
    ) -> dict[str, Point]:
        """Of `candidates`, the spots an arm reaches `key` from."""
        return {spot: at for spot, at in candidates.items() if self.reaches(spot, target_at, key)}

    def in_sight(self, here: str, located: Located) -> bool:
        """Whether a robot on `here` can tell `located` apart from there: within
        the identifying distance for its size, and in the sight table."""
        own = self.spots[here]
        flat = math.hypot(located.at[0] - own[0], located.at[1] - own[1])
        return flat <= identify_within(located.width_m) and self.nav.sees(here, located.key)

    def out_of_house(self, name: str) -> bool:
        """Whether `name` is somebody out of the house, or a thing in such a
        person's hand: a thing goes wherever the hand that holds it went.
        Neither has whereabouts the platform could know."""
        body = self.scene.people.get(name) or next(
            (p for p in self.scene.people.values() if name in p.holding.values()), None
        )
        return body is not None and body.place is None

    def in_view(self, here: str, names: Iterable[str]) -> list[tuple[float, str, Located]]:
        """Of `names`, those the robot can tell apart from `here`, nearest first,
        ties on the name — one scene gives one order on every machine.

        Passes over whoever is out of the house while anything else matched.
        The matcher lists absent people, so "the man on the sofa" can name
        every man, and asking where an absent one is refused the walk to the
        man in view (128 of 264 people were described rather than named in
        one audit of runs). With only absent names left it asks
        anyway, so the refusal still says who is out."""
        own = self.spots[here]
        names = sorted(names)
        seen: list[tuple[float, str, Located]] = []
        for name in [n for n in names if not self.out_of_house(n)] or names:
            if name in self.scene.things and self.scene.things[name].inside is not None:
                continue  # Cavity visibility has no measured sight rays yet.
            located = self.world.whereabouts(name, self.scene)
            if self.in_sight(here, located):
                flat = math.hypot(located.at[0] - own[0], located.at[1] - own[1])
                seen.append((round(flat, 6), name, located))
        return sorted(seen, key=lambda s: (s[0], s[1]))

    def within_arms_reach(self, here: str, names: Iterable[str]) -> list[tuple[float, str, Point]]:
        """Which of `names` the arm on `here` could reach for right now, nearest
        first, ties on the name. Skips what has no spot to aim at: a thing in
        the robot's own hand rests nowhere, and `out_of_house` has no
        whereabouts at all."""
        own = self.spots[here]
        held = set(self.scene.robot.holding.values())
        found: list[tuple[float, str, Point]] = []
        for name in sorted(names):
            if (
                name in held
                or (name in self.scene.things and self.scene.things[name].inside is not None)
                or self.out_of_house(name)
            ):
                continue
            located = self.world.whereabouts(name, self.scene)
            if self.reaches(here, located.at, located.key):
                flat = math.hypot(located.at[0] - own[0], located.at[1] - own[1])
                found.append((round(flat, 6), name, located.at))
        return sorted(found)
