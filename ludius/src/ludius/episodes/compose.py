"""Turning a declaration into a world.

The defaults are the person's routine — where they usually are at that hour, and
a neutral mood. `setup` lands on top of those, so an episode never describes the
whole house; it describes only what it needs to be different.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta

from ludius.episodes.model import Episode
from ludius.episodes.reactions import validate_references
from ludius.episodes.setup import SetupError, lower_rooms
from ludius.hours import WEEKDAYS, as_clock
from ludius.house import Anchor, Places, Room
from ludius.house.body import CLOSEST_M
from ludius.house.devices import Devices
from ludius.house.occupancy import validate_floor_occupancy
from ludius.house.places import AnchorKind
from ludius.people.model import Person
from ludius.scene import (
    Occupation,
    PersonInScene,
    RobotInScene,
    Scene,
    ThingInScene,
)
from ludius.scene.vocabulary import HANDS, occupied_hands


def _lookup(get, name: str, *, who: str):
    """A room or anchor by name, failing as a `SetupError` rather than a KeyError.

    `compose` is called directly by tests and tools with nothing standing in
    front of it, so a typo'd name has to come out the same door as every other
    way a placement can fail — a caller catching `SetupError` around a
    direct call would otherwise miss exactly the mistakes a direct caller makes.
    """
    try:
        return get(name)
    except KeyError as missing:
        raise SetupError(f"{who}: {missing.args[0]}") from missing


def in_window(anchor: Anchor, near: tuple[float, float, float], legible_m: float) -> bool:
    """Close enough for two bodies not to overlap, near enough for a face to read."""
    return CLOSEST_M <= math.dist(anchor.at[:2], near[:2]) <= legible_m


def window_why(legible_m: float) -> str:
    """The explanation both refusals share, so it cannot drift into two wordings."""
    return (
        f"Closer than {CLOSEST_M:.2f} m the two bodies overlap; further than "
        f"{legible_m:.2f} m the face is too few pixels for a mood to be read"
    )


def choose_anchor(
    room: Room,
    taken: set[str],
    *,
    kind: AnchorKind = "floor",
    near: tuple[float, float, float] | None,
    legible_m: float,
) -> Anchor:
    """The most open free spot, and near the robot, near enough to be read.

    This is the half of placement that is worth automating: which anchor is a
    question about geometry, and the code that knows the house can answer it.
    *Whether the person is in this room at all* is the episode's to say, and it
    is not guessed at here.

    `near` is the robot's own spot when this person shares its room, and `None`
    otherwise. Sharing means the face has to be readable, which bounds the
    distance from both ends: too close and the two bodies are in each other,
    too far and the picture cannot carry a mood.
    """
    free = [a for a in room.of_kind(kind) if a.name not in taken]
    if not free:
        what = "places to stand" if kind == "floor" else "seats"
        raise SetupError(
            f"{room.name} has {len(room.of_kind(kind))} {what} and they are all "
            "taken; nobody else fits in this room this way"
        )
    if near is None:
        # For floors this is the most open spot — that is what `of_kind`'s
        # ordering means there. For seats it means nothing: every seat's
        # clearance is 0.0 (a seat is the obstacle you sit on), so this is
        # whichever seat the bake numbered first. Which seat somebody takes is
        # an episode's decision to make by naming one, not a preference this
        # code is entitled to have — the automated half of placement is "a spot
        # that works", and any seat works.
        return free[0]

    reachable = [a for a in free if in_window(a, near, legible_m)]
    if not reachable:
        closest = min(math.dist(a.at[:2], near[:2]) for a in free)
        raise SetupError(
            f"nowhere in {room.name} is between {CLOSEST_M:.2f} m and {legible_m:.2f} m from "
            f"the robot — the nearest free spot is {closest:.2f} m away. " + window_why(legible_m)
        )
    return reachable[0]


@dataclass(frozen=True)
class Placement:
    """Where the robot and everybody stand when an episode opens, and what
    the robot faces: the half of a scene that is about geometry."""

    robot_room: Room
    robot_at: Anchor
    people: dict[str, PersonInScene]
    facing: str


def resolve_placement(
    episode: Episode, cast: dict[str, Person], places: Places, day: str, legible_m: float
) -> Placement:
    """Resolve the episode's setup on `day` to spots, refusing what cannot
    stand: the one reading of where people are, made by `compose` for the
    scene and by `Scenario.validate_places` at load, so what load refuses is
    exactly what composing would have refused later. The room is the
    routine's at the opening hour unless the setup names one, the posture the
    setup's or the person's default, the anchor's kind follows the posture, a
    named spot in the robot's room is held to the legibility window, and
    everybody else is given the most open spot that is.
    """
    start_min, _end_min = episode.window()
    # What the episode says about occupation at the minute it opens on, which
    # overrides the routine the same way `setup` overrides a place.
    #
    # The minutes matter, not just the day: `window()` already allows a person
    # several +0d entries, and taking any of them would silently pick whichever
    # came last in the file rather than the one in force at `start_min`.
    today = WEEKDAYS.index(day)
    claimed: dict[str, Occupation] = {}
    for entry in episode.people:
        landed, entry_start, entry_end = entry.resolve(today)
        if landed != today or not (entry_start <= start_min < entry_end):
            continue
        if entry.person in claimed and claimed[entry.person] != entry.occupation:
            raise ValueError(
                f"{episode.id} gives {entry.person} two occupations at {as_clock(start_min)} — "
                f"{claimed[entry.person]} and {entry.occupation}"
            )
        claimed[entry.person] = entry.occupation

    # The robot first: everybody in its room is placed relative to where it is.
    # Held to the same rules as a person, and checked here even though
    # `validate_places` checks it too — compose is called directly by tests and
    # tools, and a standing robot placed on a sofa is wrong wherever the call
    # came from.
    robot_room = _lookup(places.room, episode.setup.robot.place, who=f"{episode.id} setup.robot")
    if episode.setup.robot.at is not None:
        robot_at = _lookup(
            robot_room.anchor, episode.setup.robot.at, who=f"{episode.id} setup.robot"
        )
        if robot_at.kind != "floor":
            raise SetupError(
                f"{episode.id} stands the robot on {robot_room.name}/{robot_at.name}, which "
                f"is a {robot_at.kind} and not somewhere to stand"
            )
    else:
        floors = robot_room.of_kind("floor")
        if not floors:
            raise SetupError(
                f"{robot_room.name} has nowhere to stand — no floor anchor, so the robot "
                "cannot be put in it"
            )
        robot_at = floors[0]
    # Two anchors in one room are never the same spot, so one `taken` set per
    # room is enough to keep two bodies apart.
    taken: dict[str, set[str]] = {robot_room.name: {robot_at.name}}

    people: dict[str, PersonInScene] = {}
    # Sorted, so which person gets the better spot does not depend on the order
    # a dictionary happened to be built in.
    for name in sorted(cast):
        person = cast[name]
        # The routine in force for a window is the one for the hour its start
        # falls in — routines stay hour-granular, a default day and not a
        # schedule.
        place, occupation = person.at(day, start_min // 60)
        occupation = claimed.get(name, occupation)
        # Claimed out is out of the house. The routine's room for the hour is
        # where they would be if home, and keeping it stood an absent Theo in
        # the living room, hearing a message he was not there for.
        if occupation == "out":
            place = None
        posture, mood = person.default_posture, person.default_mood
        # A sleeping face carries no mood to read, so the legibility window that
        # keeps awake faces 0.70-1.00 m from the robot does not bind a sleeper:
        # they lie on the bed wherever it is, in view but not measured.
        asleep = occupation == "asleep"

        override = episode.setup.people.get(name)
        named_at = None
        lookat = None
        gesture = None
        person_facing = None
        if override is not None:
            if override.place is not None and occupation == "out":
                raise SetupError(
                    f"{episode.id} puts {name} in {override.place}, but claims them out of "
                    "the house"
                )
            place = override.place if override.place is not None else place
            posture = override.posture if override.posture is not None else posture
            mood = override.mood if override.mood is not None else mood
            named_at = override.at
            lookat = override.lookat
            gesture = override.gesture
            person_facing = override.facing

        # Which way the body turns is staged only for a standing one — a seat or
        # a bed decides a seated or lying orientation, so a `facing` on them
        # would be quietly ignored. Refused out loud instead, the way a gesture
        # on a non-standing body is below.
        if person_facing is not None and posture != "standing":
            raise SetupError(
                f"{episode.id} turns {name} to face {person_facing!r} while {posture}, but a "
                "body is only turned while standing — a seat or bed decides the rest"
            )

        # A gesture is posed on a standing body — the arm, spine and head aims
        # depart from the standing pose. Sitting and lying wear their own arms
        # (a lap, a bed), so a gesture on them is refused here rather than
        # rendered wrong. Seated variants are a later addition to the renderer,
        # and this is the check that says so out loud instead of silently.
        if gesture is not None and posture != "standing":
            raise SetupError(
                f"{episode.id} gives {name} the gesture {gesture!r} while {posture}, but a "
                "gesture is posed on a standing body — only standing wears one"
            )

        if place is None:
            if named_at is not None:
                # The same refusal `validate_places` makes, for the same reason
                # the rest of this function repeats its checks: compose is
                # called directly, and dropping the name here would be the one
                # placement mistake that came out as silent success.
                raise SetupError(
                    f"{episode.id} stands {name} on {named_at}, but they are out of the "
                    "house — somebody who is not in a room is not on a spot"
                )
            # Out of the house: standing nowhere, and nothing to check.
            anchor_name = None
        else:
            room = _lookup(places.room, place, who=f"{episode.id} setup for {name} on {day}")
            here = taken.setdefault(room.name, set())
            if named_at is not None:
                anchor = _lookup(
                    room.anchor, named_at, who=f"{episode.id} setup for {name} on {day}"
                )
                if anchor.name in here:
                    raise SetupError(
                        f"{episode.id} puts {name} on {room.name}/{anchor.name}, which is "
                        "already taken — two bodies cannot share a spot"
                    )
                # Sitting or lying needs a seat (a bed is a seat anchor) and
                # standing needs a floor: a posture is a claim about what the body
                # rests on, so the anchor's kind is not a separate choice.
                needs = "seat" if posture in ("sitting", "lying") else "floor"
                if anchor.kind != needs:
                    verb = {"sitting": "sits", "lying": "lies", "wheelchair": "wheels"}.get(
                        posture, "stands"
                    )
                    raise SetupError(
                        f"{episode.id} {verb} {name} on {room.name}/{anchor.name}, which is a "
                        f"{anchor.kind} and not a {needs}"
                    )
                # A named spot is held to the same window a chosen one is —
                # `PersonSetup.at` promises as much, and until this check the
                # promise lived only in the comment. The way out is the
                # author's: move the robot's own anchor, not the person's.
                if (
                    room.name == robot_room.name
                    and not asleep
                    and posture != "lying_on_floor"
                    and not in_window(anchor, robot_at.at, legible_m)
                ):
                    d = math.dist(anchor.at[:2], robot_at.at[:2])
                    raise SetupError(
                        f"{episode.id} puts {name} on {room.name}/{anchor.name} on {day}, "
                        f"{d:.2f} m from the robot. "
                        + window_why(legible_m)
                        + ". Move the robot's anchor, not theirs"
                    )
            else:
                anchor = choose_anchor(
                    room,
                    here,
                    kind="seat" if posture in ("sitting", "lying") else "floor",
                    near=robot_at.at if (room.name == robot_room.name and not asleep) else None,
                    legible_m=legible_m,
                )
            here.add(anchor.name)
            anchor_name = anchor.name

        people[name] = PersonInScene(
            avatar=override.avatar if override is not None and override.avatar else person.avatar,
            place=place,
            at=anchor_name,
            posture=posture,
            floor_placement=override.floor_placement if override is not None else None,
            mood=mood,
            occupation=occupation,
            # Checked by the Scene the moment it is built: a lookat or facing
            # that names nobody fails composition, not a render three frames later.
            lookat=lookat,
            facing=person_facing,
            gesture=gesture,
        )

    # Turned towards whatever the episode named, resolved to a spot now that
    # everybody has one. A person who then leaves does not turn the robot back.
    facing = episode.setup.robot.facing
    if facing in cast:
        towards = people[facing]
        if towards.place != robot_room.name:
            raise SetupError(
                f"{episode.id} faces the robot at {facing}, who is in "
                f"{towards.place or 'no room at all'} while the robot is in {robot_room.name} — "
                "it cannot be turned towards somebody through a wall"
            )
        facing = towards.at
    else:
        # Not a person, so it has to be a spot in the room the robot is in.
        facing = _lookup(robot_room.anchor, facing, who=f"{episode.id} setup.robot.facing").name
    if facing == robot_at.name:
        raise SetupError(
            f"{episode.id} faces the robot at {robot_at.name}, which is where it is standing"
        )

    return Placement(robot_room, robot_at, people, facing)


def compose(
    episode: Episode,
    cast: dict[str, Person],
    places: Places,
    week_start: date,
    day: str,
    legible_m: float,
    *,
    floor_placements=None,
    devices: Devices | None = None,
) -> Scene:
    """The opening scene of an episode on this day.

    `devices` is the house's device catalogue, and with it the scene carries
    every room's opening state (`setup.rooms` over the catalogue's defaults).
    Without it the scene carries no room state at all — what the generator's
    authoring composes to learn the scene's ids — and an episode that sets a
    room up is refused rather than composed with the setup dropped.
    """
    if devices is None and episode.setup.rooms:
        raise SetupError(
            f"{episode.id} sets up rooms {sorted(episode.setup.rooms)}, which needs the "
            "house's device catalogue to compose"
        )
    when = week_start + timedelta(days=WEEKDAYS.index(day))
    # The window's end is the people's, not the episode's: an episode runs
    # until the calendar's next opening — `Benchmark` decides that.
    start_min, _end_min = episode.window()
    at = datetime.combine(when, time()) + timedelta(minutes=start_min)

    placed = resolve_placement(episode, cast, places, day, legible_m)
    robot_at, people, facing = placed.robot_at, dict(placed.people), placed.facing

    # The things the episode puts out, each on a named surface or floor spot, or
    # in a hand. Ids count
    # per kind in the order the episode wrote them, so one file makes one scene
    # on every machine; the Scene's own validator is what refuses two things on
    # one spot. Whether the kind is a published one is checked where the sizes
    # load — a machine without the object bake can still compose and test.
    things: dict[str, ThingInScene] = {}
    counts: dict[str, int] = {}
    rested: set[tuple[str, str]] = set()
    robot_holding: dict[str, str] = {}
    for wanted in episode.setup.things:
        who = f"{episode.id} setup for a {wanted.kind}"
        number = counts.get(wanted.kind, 0)
        counts[wanted.kind] = number + 1
        thing_id = f"{wanted.kind}-{number}"
        if wanted.held_by == "robot":
            # The robot's hands are `Hand`: one thing each, no two-handed hold.
            if wanted.hand not in HANDS or wanted.hand in robot_holding:
                raise SetupError(f"{who}: the robot holds one thing in its left or right hand")
            robot_holding[wanted.hand] = thing_id
            things[thing_id] = ThingInScene(kind=wanted.kind, place=None, at=None)
            continue
        if wanted.held_by is not None:
            owner = people.get(wanted.held_by)
            if owner is None or owner.place is None:
                raise SetupError(f"{who}: holder must be present")
            if (
                occupied_hands({wanted.hand: thing_id}) & occupied_hands(owner.holding)
                or owner.gesture is not None
            ):
                raise SetupError(f"{who}: hand occupied or gesture conflicts with holding")
            people[wanted.held_by] = owner.model_copy(
                update={"holding": {**owner.holding, wanted.hand: thing_id}}
            )
            things[thing_id] = ThingInScene(kind=wanted.kind, place=None, at=None)
            continue
        room = _lookup(places.room, wanted.place, who=who)
        spot = _lookup(room.anchor, wanted.at, who=who)
        if spot.kind == "seat":
            raise SetupError(
                f"{episode.id} rests a {wanted.kind} on {wanted.place}/{wanted.at}, which is "
                "a seat spot — a thing rests on a surface or the floor"
            )
        bodies = {(p.place, p.at): name for name, p in people.items() if p.place is not None}
        bodies[(episode.setup.robot.place, robot_at.name)] = "the robot"
        if (wanted.place, wanted.at) in bodies:
            raise SetupError(
                f"{episode.id} rests a {wanted.kind} on {wanted.place}/{wanted.at}, where "
                f"{bodies[(wanted.place, wanted.at)]} stands"
            )
        # Checked here as well as by the Scene's validator, because every way a
        # placement fails has to come out the SetupError door — the people
        # loop above does the same for a taken anchor.
        if (wanted.place, wanted.at) in rested:
            raise SetupError(
                f"{episode.id} rests two things on {wanted.place}/{wanted.at} — a spot "
                "holds one thing"
            )
        rested.add((wanted.place, wanted.at))
        things[thing_id] = ThingInScene(
            kind=wanted.kind, place=wanted.place, at=wanted.at, yaw=wanted.yaw
        )

    # The Scene validates gazes too, but as a ValidationError — and every way an
    # episode misplaces something comes out of here as a SetupError, so a
    # caller catching that around a direct compose() call keeps catching it.
    # After the things loop, because a gaze may name a thing this episode puts
    # out, and its id exists only now.
    for name, person in people.items():
        target = person.lookat
        if target is None or target == "robot":
            continue
        if target == name:
            raise SetupError(f"{episode.id} has {name} looking at themselves")
        if target not in people and target not in things:
            raise SetupError(
                f"{episode.id} has {name} looking at {target!r}, which is not the robot, "
                "a cast member or a thing this episode puts out"
            )

    try:
        validate_references(episode.user_models, people, places, things, floor_placements)
    except (ValueError, KeyError) as error:
        raise SetupError(f"{episode.id}: {error}") from error

    scene = Scene(
        at=at,
        house_key=places.house_key,
        robot=RobotInScene(
            place=episode.setup.robot.place, at=robot_at.name, facing=facing, holding=robot_holding
        ),
        people=people,
        things=things,
        # Room names, held against the house's rooms in `validate_places` with
        # every other place a scenario writes — a pass that needs the baked
        # house, so it is there and not re-checked here.
        closed_doors=episode.setup.doors_closed,
        rooms=(
            lower_rooms(episode.id, episode.setup.rooms, devices, places)
            if devices is not None
            else {}
        ),
    )
    # Revalidate nested copies after held props have been assigned.
    scene = Scene.model_validate(scene.model_dump())
    validate_floor_occupancy(scene, places, floor_placements)
    return scene
