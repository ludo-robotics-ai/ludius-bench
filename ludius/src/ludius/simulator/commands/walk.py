"""The walks: to a room or a body, the search over a room, and the turn on the
spot; the hops a walk is made of and the pace they are priced at."""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterable, Sequence
from datetime import datetime
from typing import ClassVar

from pydantic import Field, model_validator

from ludius.house import Places, split_spot, spot_name
from ludius.scene import (
    RunningCommand,
    Scene,
)
from ludius.simulator.commands.base import Command, CommandPlan
from ludius.simulator.locate import PERSON_WIDTH_M, Located
from ludius.simulator.room_route import doorstep_route, doorsteps, room_route
from ludius.simulator.route import identify_within, shortest_path
from ludius.simulator.search_route import search_route
from ludius.simulator.topology import Point, Topology
from ludius.simulator.world import World, surface_spots

# How fast the robot walks between spots. A chosen number like the speech pair
# below, and part of the run's identity for the same reason.
SPEED_M_S = 1.0

# A turn on the spot: one full revolution in five seconds, so a swing is
# priced by its angle and a quarter turn takes 1.25 s.
TURN_FULL_S = 5.0


def facing_toward(places: Places, spot: str, toward: tuple[float, float]) -> str:
    """The anchor a body standing on `spot` turns to, to put `toward` dead ahead.

    Facing is an anchor name in the body's own room, so the turn is quantised
    to the room's anchors — and the render centres the frame on the bearing
    from the spot to that anchor, which is why the choice is by bearing and
    not by distance to the point: the nearest anchor to a sofa the robot just
    reached can stand dead behind it. Ties break on the name, so one scene
    gives one facing on every machine.
    """
    room_name, anchor_name = split_spot(spot)
    room = places.room(room_name)
    own = room.anchor(anchor_name).at
    aim = math.atan2(toward[1] - own[1], toward[0] - own[0])
    bearings: list[tuple[float, str]] = []
    for a in room.anchors:
        dx, dy = a.at[0] - own[0], a.at[1] - own[1]
        # The spot's own anchor, and anything standing exactly on it, has no
        # bearing to turn to — and the render refuses a facing with no length.
        if a.name == anchor_name or math.hypot(dx, dy) < 1e-6:
            continue
        off = abs(math.remainder(math.atan2(dy, dx) - aim, math.tau))
        bearings.append((round(off, 6), a.name))
    if not bearings:
        raise ValueError(f"{room_name!r} has no anchor to face besides {anchor_name!r}")
    return min(bearings)[1]


def _hops(
    chain: Sequence[str],
    spots: dict[str, tuple[float, float, float]],
    places: Places,
    scene: Scene,
    target_xy: tuple[float, float] | None,
) -> tuple[tuple[str, float, str], ...]:
    """The chain with its clock and its facings: what `partway` reads back.

    While walking the robot faces its next spot; at the end a search faces
    what it found and a `moveto` to a doorstep the door, and every other
    walk — a search that found nothing, any other `moveto` — the way it was
    already going: approaching somebody is not turning to them, which is
    `turnto`'s job. A walk that never moves keeps the facing it had, unless
    it has something to face.
    """
    times = [0.0]
    for a, b in itertools.pairwise(chain):
        times.append(times[-1] + math.dist(spots[a][:2], spots[b][:2]) / SPEED_M_S)
    last = len(chain) - 1
    hops = []
    for i, spot in enumerate(chain):
        if i < last:
            toward = spots[chain[i + 1]][:2]
        elif target_xy is not None:
            toward = target_xy
        elif last == 0:
            hops.append((spot, 0.0, scene.robot.facing))
            continue
        else:
            (x0, y0), (x1, y1) = spots[chain[-2]][:2], spots[chain[-1]][:2]
            toward = (2 * x1 - x0, 2 * y1 - y0)
        hops.append((spot, round(times[i], 4), facing_toward(places, spot, toward)))
    return tuple(hops)


class Walk(Command):
    """Shared legs, recorded timed hops, partial poses and completion."""

    RESOURCES: ClassVar[frozenset[str]] = frozenset({"legs"})

    def plan(self, scene: Scene, world: World | None) -> CommandPlan:
        if world is None:
            raise RuntimeError(
                f"{type(self).__name__} plans against the nav graph and the catalogue, "
                "and this simulator was built without a world"
            )
        return self._route(scene, world)

    def _route(self, scene: Scene, world: World) -> CommandPlan:
        raise NotImplementedError

    def _toward(
        self, scene: Scene, world: World, here: str, name: str, located: Located
    ) -> CommandPlan:
        """What this command does about `name`, standing on `here` and finding
        it at `located`. The half of `_route` that survives the world moving."""
        raise NotImplementedError

    def replan(self, scene: Scene, world: World, running: RunningCommand) -> CommandPlan:
        """What is left of this command, from where the robot now stands.

        The engine asks this when a character action moved the world under a
        running walk. A walk planned against no body plans again from scratch:
        a room is where it was, and a search re-derives its own coverage. A
        walk planned against one re-measures that body — never the sentence,
        which would let a nearer match quietly become the destination — and
        answers `failed` when the platform can no longer see it at all.

        `tracks` is not on the answer. It is the sentence's one match, decided
        at issue and never re-decided here, so the running command already
        carries it and `_refresh_walks` has nothing to copy across.
        """
        if running.tracks is None:
            return self.plan(scene, world)
        here = spot_name(scene.robot.place, scene.robot.at)
        located = still_in_view(scene, world, here, running.tracks)
        if located is None:
            # Gone: out of the house, carried out in somebody's hand, or simply
            # no longer identifiable from here. There is no destination left to
            # adapt to, so the body stops where it is and the command comes
            # back `failed` — the word a walk already answers with when it gets
            # as far as it usefully can and no further. Not a raise: a
            # character walking off is ordinary authored behaviour, and a raise
            # from inside the engine's reading leaves the episode with a
            # command that can never come back.
            return CommandPlan(
                hops=((here, 0.0, scene.robot.facing),),
                outcome="failed",
                resolution=None,
                seconds=0.0,
            )
        return self._toward(scene, world, here, running.tracks, located)

    def partway(self, topology: Topology, running: RunningCommand, at: datetime) -> Scene:
        scene = topology.scene
        # The robot's position is the last named spot it reached — half-a-hop
        # granularity, accepted when the design made a position a name.
        elapsed = (at - running.started_at).total_seconds()
        spot, _, facing = next(h for h in reversed(running.hops) if h[1] <= elapsed + 1e-9)
        room, anchor = split_spot(spot)
        robot = scene.robot
        if (robot.place, robot.at, robot.facing) == (room, anchor, facing):
            return scene
        return scene.model_copy(
            update={
                "robot": robot.model_copy(update={"place": room, "at": anchor, "facing": facing})
            }
        )

    def finish(self, scene: Scene, running: RunningCommand) -> tuple[Scene, str]:
        # The reading at this instant already stood the robot on the last hop,
        # facing what the plan chose; all that is left is the word.
        return scene, running.outcome


class Search(Walk):
    """Enter a named room and identify an object or complete its measured coverage."""

    # Both of its `failed` are a way it could not walk: into the room, or to
    # the rest of its coverage while a match there stays unseen. Given no
    # reason, a robot makes one up ("the door is closed") and acts on it.
    REASONS: ClassVar[dict[str, str]] = {"failed": "the way is blocked"}

    object: str = Field(min_length=1, pattern=r"\S")
    room: str = Field(min_length=1, pattern=r"\S")

    def _route(self, scene: Scene, world: World) -> CommandPlan:
        return self.remaining(scene, world)

    def remaining(
        self,
        scene: Scene,
        world: World,
        *,
        entered: bool = False,
        covered: frozenset[str] = frozenset(),
    ) -> CommandPlan:
        route = search_route(scene, world, self.room, self.object, entered=entered, covered=covered)
        hops = _hops(route.chain, world.spots(), world.places, scene, route.toward)
        return CommandPlan(
            hops=hops,
            outcome=route.outcome,
            resolution=route.resolution,
            seconds=hops[-1][1],
            search_entered=None if route.entered is None else hops[route.entered][1],
            search_coverage=tuple((hops[index][1], ids) for index, ids in route.coverage),
        )


class Moveto(Walk):
    """Approach a visible object/person, or enter a named room without sight.

    A room's doorstep (`<room>-doorstep`) is a measured door approach on the
    robot's side of that room's door: inside from inside, outside from
    anywhere else, never through a door of that room, and the walk ends
    facing the door.
    Room entries use shortest usable walking paths to existing floor anchors
    nearest a measured half-metre interior point. A blocked room walk reaches
    the usable side of the obstruction before returning failed.

    `cannot_find` comes back, without moving, when the sentence matches
    nothing in the house. Refused when what it matched is not identifiable
    from where the robot stands — going to a thing it cannot see is a
    `search`. Of what it sees it goes to the nearest, and walks to the
    closest standable spot *that sights it* — never one a person occupies —
    which is success: as close as the floor goes is as close as legs get.
    Any other moveto stops facing the way it walked in, not the target;
    `turnto` turns.
    Whether the arm reaches from there is not the walk's to answer — a
    manipulation measures against the arm's reach at its own instant and says
    `out_of_reach` — but when it refuses, it refuses on distance, never on a
    wall the walk could have gone around (#145).

    A character action can take the spot it is walking to, or move the body it
    is walking at, before it arrives. Both are replans, the answer a room walk
    already gets: the destination is chosen again from where the robot now
    stands, against the same match — never the sentence again, which would let
    a nearer one quietly become the destination. What cannot be replanned is a
    target the platform can no longer see at all: out of the house, or carried
    out in somebody's hand. Then the walk stops where the body is and comes
    back `failed`, the word it already answers with when it gets as far as it
    usefully can. Reporting `success` for standing beside a spot somebody has
    left is the one answer that is not on offer.
    """

    # Its one planned `failed` is a room walk that could not get in: a closed
    # door, or somebody standing in the doorway. Given no reason, a robot
    # gives up on a door a person has just opened.
    REASONS: ClassVar[dict[str, str]] = {"failed": "the way is blocked"}

    object: str | None = Field(default=None, min_length=1, pattern=r"\S")
    person: str | None = Field(default=None, min_length=1, pattern=r"\S")
    room: str | None = Field(default=None, min_length=1, pattern=r"\S")

    @model_validator(mode="after")
    def _exclusive_selector(self):
        if sum(value is not None for value in (self.object, self.person, self.room)) != 1:
            raise ValueError("moveto requires exactly one of object, person, room")
        return self

    def _route(self, scene: Scene, world: World) -> CommandPlan:
        if self.room is not None:
            here = spot_name(scene.robot.place, scene.robot.at)
            steps = doorsteps(world)
            # At a doorstep it arrives facing the door, which is what `knock`
            # needs: facing the way it walked in, its last hop can point away
            # from the door, and it knocked on nothing.
            route = (
                doorstep_route(scene, world, steps[self.room], here)
                if self.room in steps
                else room_route(scene, world, self.room, here)
            )
            hops = _hops(route.chain, world.spots(), world.places, scene, route.toward)
            return CommandPlan(
                hops=hops, outcome=route.outcome, resolution=None, seconds=hops[-1][1]
            )
        sentence = self.object if self.object is not None else self.person
        category = "object" if self.object is not None else "person"
        resolution = world.resolve(sentence, scene, category=category)
        here = spot_name(scene.robot.place, scene.robot.at)
        if not resolution.ids:
            return CommandPlan(
                hops=((here, 0.0, scene.robot.facing),),
                outcome="cannot_find",
                resolution=resolution,
                seconds=0.0,
            )
        name, nearest_match = _nearest_in_view(
            scene, world, here, sentence, resolution.ids, category
        )
        return self._toward(scene, world, here, name, nearest_match).model_copy(
            update={"resolution": resolution}
        )

    def _toward(
        self, scene: Scene, world: World, here: str, name: str, located: Located
    ) -> CommandPlan:
        topology = world.topology(scene)
        spots, edges = topology.standable(here)
        dest = walk_end(topology, spots, located, world.room_of(name, scene))
        chain, _ = shortest_path(spots, edges, here, dest)
        hops = _hops(chain, spots, world.places, scene, None)
        return CommandPlan(
            hops=hops,
            outcome="success",
            resolution=None,
            seconds=hops[-1][1],
            tracks=name,
        )


def walk_end(
    topology: Topology, spots: dict[str, Point], located: Located, room: str | None
) -> str:
    """Where a walk over `spots` (the standable ones, `Topology.standable`) to
    what is at `located`, in `room`, stops: of the spots that sight it, first
    those an arm reaches it from (a spot on its top, for furniture that has
    one), then those in its own room, then the nearest.

    Only spots that sight the target are destinations: distance alone can
    end a walk against the blind side of a wall, where every manipulation
    refuses on sight. A walk is issued from a spot that sights the
    target (and a reading re-measures it), so the candidates are never empty.
    Nobody's spot is among them, so a character who took the destination
    moves the walk to another one rather than sharing it.

    A piece can be in sight where no spot on its top is: the spot nearest one
    side table sees the table and not its one surface spot, and a walk that
    stopped there ended where every `place` on it refused. And a doorway is
    no wall to sight: the spot nearest a person standing by that table was in
    the bedroom behind it, and a walk to her ended inside a room the robot had
    not been let into. `room` is None for what stands between two rooms, a
    closed door."""
    tx, ty = located.at[:2]
    tops = surface_spots(topology.world.places).get(located.key)
    aims = (
        [(a.at, spot_name(name, a.name)) for name, a in tops]
        if tops
        else [(located.at, located.key)]
    )

    def rank(s: str) -> tuple[bool, bool, float, str]:
        reached = any(topology.reaches(s, at, key) for at, key in aims)
        elsewhere = room is not None and split_spot(s)[0] != room
        return (not reached, elsewhere, round(math.hypot(spots[s][0] - tx, spots[s][1] - ty), 6), s)

    return min((s for s in spots if topology.sees(s, located.key)), key=rank)


def _nearest_in_view(
    scene: Scene, world: World, here: str, sentence: str, names: Iterable[str], category: str
) -> tuple[str, Located]:
    """The nearest of `names` the robot can identify from `here`, and its id.
    Raises, in the platform's own words, when none is — a thing it cannot see
    is found by a `search`, and a person by walking to where they are, since
    `search` takes objects only."""
    seen = world.topology(scene).in_view(here, names)
    if not seen:
        # A person is told apart only within identify_within(PERSON_WIDTH_M) and in clear sight. "Go to
        # their room" alone sent robots standing in that room off looking elsewhere (15 runs), so the
        # rule is said, not where the person is.
        hint = (
            "search for it first"
            if category == "object"
            else f"a person is recognised only within {identify_within(PERSON_WIDTH_M):.1f} m and in clear "
            "sight; go closer, or to their room"
        )
        raise KeyError(f"{sentence!r} is not in view from here; {hint}")
    _flat, name, located = seen[0]
    return name, located


def still_in_view(scene: Scene, world: World, here: str, name: str) -> Located | None:
    """Where the one thing or person a running walk was planned against is
    now, or None when the robot can no longer tell it apart from `here`.

    A reading of a running command, so it answers where `_nearest_in_view`
    raises: a target the platform cannot place at all — somebody who left the
    house, or a thing carried out in their hand — is a target that is gone,
    not a broken world.

    Public because the engine decides whether a replan is due by asking this
    same question before and after a character action. The replan reads this,
    so the trigger has to read this: a second rule for "did the target move"
    would be a rule that can disagree with the one that acts on it.
    """
    topology = world.topology(scene)
    if topology.out_of_house(name):
        return None
    located = world.whereabouts(name, scene)
    return located if topology.in_sight(here, located) else None


def _turn_seconds(places: Places, spot: str, current: str, facing: str) -> float:
    """How long turning on `spot` from one facing anchor to another takes:
    the smaller swing between their bearings, at TURN_FULL_S per revolution."""
    room_name, anchor_name = split_spot(spot)
    room = places.room(room_name)
    own = room.anchor(anchor_name).at

    def bearing(name: str) -> float:
        at = room.anchor(name).at
        return math.atan2(at[1] - own[1], at[0] - own[0])

    swing = abs(math.remainder(bearing(facing) - bearing(current), math.tau))
    return round(swing / math.tau * TURN_FULL_S, 4)


class Turnto(Walk):
    """Turn on the spot to put a visible object or person dead ahead.

    `moveto`'s selectors without the room, and `moveto`'s answers about the
    sentence: `cannot_find`, without moving, when it matches nothing in the
    house; refused when what it matched is not in view from here. Of what is
    in view it turns to the nearest. The body does not move, so no spot is
    routed or occupied — only the facing changes, at the end of a span priced
    by the angle: TURN_FULL_S per revolution, and nothing at all when the
    robot already faces that way. Holds the legs, so it neither overlaps a
    walk nor is overlapped by one; the voice stays free.

    Facing is an anchor of the room, so "dead ahead" is as exact as the
    room's anchors are dense: the robot faces the anchor whose bearing from
    where it stands is closest to the target's.

    A character action can move the body mid-swing, so the swing follows it:
    `moveto`'s rule on the same seam, re-aimed at the match the plan chose and
    re-priced from the facing the robot still holds. Out of the house or out
    of sight there is nothing left to aim at, and the swing stops where it had
    got to and comes back `failed` — facing the seat somebody stood up from
    and calling it `success` is the one answer not on offer.
    """

    object: str | None = Field(default=None, min_length=1, pattern=r"\S")
    person: str | None = Field(default=None, min_length=1, pattern=r"\S")

    @model_validator(mode="after")
    def _exclusive_selector(self):
        if sum(value is not None for value in (self.object, self.person)) != 1:
            raise ValueError("turnto requires exactly one of object, person")
        return self

    def _route(self, scene: Scene, world: World) -> CommandPlan:
        sentence = self.object if self.object is not None else self.person
        category = "object" if self.object is not None else "person"
        resolution = world.resolve(sentence, scene, category=category)
        here = spot_name(scene.robot.place, scene.robot.at)
        if not resolution.ids:
            return CommandPlan(
                hops=((here, 0.0, scene.robot.facing),),
                outcome="cannot_find",
                resolution=resolution,
                seconds=0.0,
            )
        name, nearest_match = _nearest_in_view(
            scene, world, here, sentence, resolution.ids, category
        )
        return self._toward(scene, world, here, name, nearest_match).model_copy(
            update={"resolution": resolution}
        )

    def _toward(
        self, scene: Scene, world: World, here: str, name: str, located: Located
    ) -> CommandPlan:
        facing = facing_toward(world.places, here, located.at[:2])
        seconds = _turn_seconds(world.places, here, scene.robot.facing, facing)
        hops = (
            ((here, 0.0, scene.robot.facing), (here, seconds, facing))
            if seconds
            else ((here, 0.0, facing),)
        )
        return CommandPlan(
            hops=hops, outcome="success", resolution=None, seconds=seconds, tracks=name
        )


COMMANDS: dict[str, type[Command]] = {"search": Search, "moveto": Moveto, "turnto": Turnto}
