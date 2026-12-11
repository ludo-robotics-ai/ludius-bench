"""World state, as one JSON document.

This is the seam. It knows no `bpy` and nothing that draws it, and the renderer
and the scorer both read it rather than each other. The log keeps one of these
at every event, unmasked — a mood is in here even though the robot only ever
sees a face, because the scorer has to know what the robot had to infer.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from datetime import datetime

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_serializer,
    field_validator,
    model_validator,
)

from ludius.hours import WEEKDAYS
from ludius.scene.vocabulary import (
    FLOOR_PLACEMENT_PATTERN,
    Body,
    Climate,
    CurtainState,
    Gesture,
    Hand,
    Liquid,
    Mood,
    Occupation,
    Offer,
    PersonHand,
    Posture,
    Power,
    RobotGesture,
    validate_floor_pose,
)
from ludius.spots import ANCHOR_NAME

# What a thing's kind looks like, shared with the episode setup so the two
# cannot drift, and what its id looks like. A person may not be named like an
# id — `locate` answers people first, and the shadowing would be silent and
# permanent.
THING_KIND = re.compile(r"^[a-z][a-z_]*$")
THING_ID = re.compile(r"^[a-z][a-z_]*-\d+$")


class PersonInScene(BaseModel):
    """One person, right now — plus the one fixed thing a picture cannot be drawn
    without.

    `avatar` does not change through the week. It is here anyway, because the
    render is a pure function of the scene and a body has to come from somewhere,
    and because it makes a log line say who was in the room rather than only what
    they were called.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    avatar: str  # a name from people.avatars, e.g. Female_Adult_01
    place: str | None  # a room name, or None when they are not in the house
    # Which named spot in that room, e.g. `floor-3`. A name and not a
    # coordinate: the coordinate is the house's to know, the name is what the
    # episode wrote and what the log can be read back from. `None` exactly when
    # `place` is, because somebody out of the house is standing nowhere.
    # Shaped like an anchor, checked here: a malformed one would otherwise
    # surface as a KeyError out of `Room.anchor` at render time.
    at: str | None = Field(pattern=ANCHOR_NAME.pattern)
    posture: Posture
    floor_placement: str | None = Field(default=None, pattern=FLOOR_PLACEMENT_PATTERN)
    mood: Mood
    occupation: Occupation
    # Set while a line of theirs is still being said, so that "the robot started
    # talking while she was still talking" is a fact in the log rather than
    # something a scorer has to reconstruct.
    speaking_until: datetime | None = None
    # Where the eyes point: "robot", another person's name, or a thing's id —
    # checked against the scene by a validator on `Scene`, since one person
    # cannot know who else is in it. None is the resting gaze. The body is not
    # turned by this; which way a body faces is the renderer's staging, and the
    # eyes are what a mood cannot say.
    lookat: str | None = None
    # Which way the BODY is turned — where `lookat` is only the eyes. "robot"
    # faces the machine, "away" turns the back to it (someone leaving), another
    # person's name turns toward them (two people in one room). None lets the
    # renderer stage it: face the robot when in its room, else keep the imported
    # orientation. Only a standing body is turned by this — a seat or a bed
    # decides a seated or lying one — and only inside the robot's room does it
    # show, so a person elsewhere carries it for the log, not the picture.
    # Checked against the scene by a validator on `Scene`, like `lookat`.
    facing: str | None = None
    # A body-language pose over the posture — arms crossed, a slump, a head
    # tilt. `None` is a body that just wears its posture. Like `lookat` it is
    # momentary and carries no person default; unlike a mood it can be masked
    # by nothing, so it is in the scene at full truth. The renderer refuses an
    # arm gesture on a hand that is `holding`.
    gesture: Gesture | None = None
    # Hand to thing id — the robot's field, repeated where it already worked,
    # for the handover's receiving side. Which names may appear here is the
    # scene's cross-check: a spotless thing is in exactly one hand anywhere.
    holding: dict[PersonHand, str] = Field(default_factory=dict)

    @field_validator("holding")
    @classmethod
    def _both_reserves_two_hands(cls, holding):
        if "both" in holding and len(holding) != 1:
            raise ValueError("both-hand holding cannot coexist with another held object")
        return holding

    @model_validator(mode="after")
    def _a_spot_is_in_a_room(self) -> PersonInScene:
        """`at` and `place` are `None` together, which the comment above claimed
        and nothing checked. `RobotInScene` backs its own invariant with a
        validator two classes down; this one was on trust."""
        validate_floor_pose(
            self.posture,
            self.floor_placement,
            self.place,
            self.at,
            holding=self.holding,
            gesture=self.gesture,
            facing=self.facing,
            lookat=self.lookat,
        )
        if (self.at is None) != (self.place is None):
            raise ValueError(
                f"place={self.place!r} and at={self.at!r} — a spot is somewhere in a room, "
                "so either both are set or neither is"
            )
        return self


def spot_yaw(place: str, at: str) -> float:
    """How a resting thing without a yaw of its own is turned: by the spot alone.

    Deterministic because two renders of one scene must be one picture, and
    hashed rather than constant so a row of things on neighbouring spots does
    not stand like a shop display, every label facing out.
    """
    digest = hashlib.sha256(f"{place}/{at}".encode()).digest()
    return int.from_bytes(digest[:4], "big") / 2**32 * math.tau


class ThingInScene(BaseModel):
    """One pickable thing: resting on a named surface spot, or in a hand.

    Scene state and not house state, because pick-and-place moves things and
    the house is frozen. `at` is a spot's name for the reason the robot's is:
    one language for where anything is, a finite set of values, and a log a
    person can read.

    `place` and `at` go `None` **together** when the thing is held — the same
    move `PersonInScene` makes for somebody out of the house — and a thing
    with no spot must appear in `holding`, which `Scene` checks both ways.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: str = Field(min_length=1, pattern=THING_KIND.pattern)
    place: str | None
    at: str | None = Field(pattern=ANCHOR_NAME.pattern)

    yaw: float | None = Field(default=None, allow_inf_nan=False)
    inside: str | None = None

    @model_validator(mode="after")
    def _a_spot_is_in_a_room(self) -> ThingInScene:
        """`PersonInScene`'s invariant, for the same reason."""
        if (self.at is None) != (self.place is None):
            raise ValueError(
                f"place={self.place!r} and at={self.at!r} — a resting thing has both, "
                "a held thing has neither"
            )
        if self.yaw is not None and self.place is None:
            raise ValueError("only a resting thing has a world yaw")
        if self.inside is not None and self.place is not None:
            raise ValueError("a contained thing cannot also occupy a surface")
        return self


class RobotInScene(BaseModel):
    """The robot's own body — what it reads off itself rather than off a picture.

    `body` and `joints` are the two things a picture cannot be drawn without,
    and they are here for the reason `PersonInScene.avatar` is: the render is a
    pure function of the scene, so a body has to come from somewhere, and a log
    line should say which robot was in the room and how it was held.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    place: str
    # The named spot it stands on, and the one it is turned towards. Both
    # anchors in its own room.
    #
    # `facing` is an anchor and not a person, even though an episode writes a
    # person's name, because a body does not spin when somebody leaves the
    # house. The episode's name is resolved once, when the scene is composed and
    # everyone is where the episode put them; after that the robot is simply
    # turned that way. Resolving it at draw time instead means a scene that
    # cannot be drawn the moment a routine takes the person to work.
    at: str = Field(pattern=ANCHOR_NAME.pattern)
    facing: str = Field(pattern=ANCHOR_NAME.pattern)
    # Hand to thing id. A dict and not a tuple because the render has to know
    # which palm the can rides, and capacity falls out of the shape: a mapping
    # keyed by a two-value vocabulary cannot hold a third thing. Which names
    # may appear here is the scene's cross-check, not this model's — the
    # things live beside it, not under it.
    holding: dict[Hand, str] = Field(default_factory=dict)
    # Defaulted because the vocabulary has one value. The default goes the
    # moment it has two — a scene picking a body is not a thing to guess at.
    body: Body = "unitree_g1_29dof"
    # (joint name, radians). Names are the robot's URDF joints, and this schema
    # cannot check them without learning what draws it, so the renderer refuses
    # one it does not have. Whatever is not named is drawn in the everyday
    # stance — arms at the sides, `render.robot_poses.REST` — and beneath that at the
    # URDF's own value, which still makes a partial pose a complete description.
    joints: tuple[tuple[str, float], ...] = ()

    @field_validator("joints")
    @classmethod
    def _one_value_per_joint(
        cls, joints: tuple[tuple[str, float], ...]
    ) -> tuple[tuple[str, float], ...]:
        """A name twice is a mistake, and the only place that can see it.

        Nothing downstream can: `view()` sorts without deduplicating and the
        renderer's `dict()` keeps whichever entry sorted last, so a copy-paste in
        a hand-written pose would draw an arm nobody asked for and raise nothing.
        """
        seen = Counter(name for name, _ in joints)
        twice = sorted(name for name, count in seen.items() if count > 1)
        if twice:
            raise ValueError(f"named more than once: {twice}")
        return joints


# A floor anchor's name, the one kind of spot a spill lies on. One pattern for
# the scene's `Spill` and the episode's `SpillSetup`, so the two cannot drift.
FLOOR_ANCHOR_PATTERN = r"^floor-\d+$"


class Spill(BaseModel):
    """Something on the floor that a vacuum would take up: which liquid, and
    which floor anchor of the room it lies on."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    liquid: Liquid
    at: str = Field(pattern=FLOOR_ANCHOR_PATTERN)


# What a refusal calls the devices a room can lack — the words an episode
# author and the robot both use, not the field names. Read by the commands and
# by the evaluation's reference check, which is why it lives with the state.
DEVICE_WORDS = {"curtains": "curtains", "tv": "television"}


class RoomState(BaseModel):
    """What a room's switchable pieces are set to, right now.

    `curtains` and `tv` are `None` exactly where the house has none — the
    device catalogue's fact, copied in at composition so a command can refuse
    without the catalogue in hand — and never `None` where it has them.
    `lights`, `speaker` and `climate` exist in every room. `speaker` is the
    room's sound: anything played aloud there plays through it, the
    television's included, so `tv` on with `speaker` off is picture only,
    silent with captions. `speaker` and `climate` have no picture: they are in
    the scene for the log and the scorer, and the robot learns them from
    people. An episode sets the opening values; commands change them.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    curtains: CurtainState | None = None
    lights: Power = "on"
    tv: Power | None = None
    speaker: Power = "off"
    climate: Climate = "off"
    spills: tuple[Spill, ...] = ()

    @model_validator(mode="after")
    def _one_spill_per_anchor(self) -> RoomState:
        anchors = [spill.at for spill in self.spills]
        twice = sorted({a for a in anchors if anchors.count(a) > 1})
        if twice:
            raise ValueError(f"two spills on one anchor: {twice}")
        return self


# Where in a handover's span the thing changes hands. On the scene side rather
# than beside the command, because the view derives the offered arm from it and
# `commands` importing `scene` is the one direction that does not cycle.
HANDOVER_GIVE_AT = 0.5

# The vacuum's timeline, in seconds after issue. Here for the reason above:
# the view derives the machine's place from `running` and the clock, and the
# engine queues a checkpoint at each instant something in the picture changes.
# The machine leaves its dock unseen, appears on the room's most open floor
# spot, drives one leg every VACUUM_LEG_S, and the room's spills are gone at
# VACUUM_CLEANS_AT_S whatever it reached; it vanishes at VACUUM_LEAVES_AT_S and
# the command comes back at VACUUM_SECONDS.
VACUUM_APPEARS_AT_S = 30.0
VACUUM_LEG_S = 15.0
VACUUM_CLEANS_AT_S = 240.0
VACUUM_LEAVES_AT_S = 270.0
VACUUM_SECONDS = 300.0


class RunningCommand(BaseModel):
    """A command the robot has issued and that has not come back yet."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    command_id: str
    name: str
    arguments: dict[str, str | int | float | bool]
    started_at: datetime
    ends_at: datetime
    resources: frozenset[str]
    # A walk's recorded plan. Room walks and searches replace future hops at
    # committed state transitions while preserving started_at and elapsed hops.
    # Replay reads these stored hops rather than deriving another route. Each entry is a
    # room-qualified spot, the seconds after `started_at` the robot reaches it,
    # and the anchor it faces while standing there. Carried on the running
    # command, which the scene records, so replay and the finish read the plan
    # the duration was priced on instead of deriving it again. `outcome` is the
    # word the walk will come back with, known at issue for the same reason. None on
    # commands that do not move.
    hops: tuple[tuple[str, float, str], ...] | None = None
    outcome: str | None = None
    # The catalogue id a walk was planned against — the one match of its
    # sentence it chose, carried the way `gives` carries the person a handover
    # chose. A character action can move that body, and the engine re-measures
    # this one rather than resolving the sentence again and quietly walking at
    # another. None on a walk planned against no body: a room walk, a search,
    # and a sentence that matched nothing.
    tracks: str | None = None
    door_id: str | None = None
    search_entered: float | None = None
    search_coverage: tuple[tuple[float, tuple[str, ...]], ...] = ()
    # (hand, thing id, room, anchor) a successful pickup applies at finish —
    # decided at issue and carried here for the reason `hops` is. The spot is
    # the plan's premise, and `Command.collision` re-reads it: a character
    # action can take the thing or move it while the arm is on its way, and
    # the pickup ends `failed` at that instant rather than lifting what is no
    # longer there. None on commands that take nothing.
    takes: tuple[Hand, str, str, str] | None = None
    # (hand, thing id, room, anchor, yaw) a successful place applies at finish —
    # `takes` run backwards, turned the way the plan found room for it.
    rests: tuple[Hand, str, str, str, float] | None = None
    inserts: tuple[Hand, str, str, str, str] | None = None
    # The hand a running handover holds out, or `both` when the free one is
    # held out beside it. Read back by `RenderView`: the offered arm is
    # derived from a running offers, never written into the scene, so a
    # handover stopped mid-offer cannot leave an arm extended with nothing
    # left running to lower it. Set whether or not anything will change
    # hands — a receiver whose hands turn out to be full is offered the thing
    # all the same.
    offers: Offer | None = None
    # (giving hand, thing id, person, receiving hand) a handover applies at the
    # middle of its span — `HANDOVER_GIVE_AT` — not at finish. Carried here for
    # the reason the others are. The middle measures her reach again where she
    # then stands, so no spot rides along. None on a handover nobody takes:
    # there is no exchange to apply, and no give moment to lower the arm at.
    # A receiver gone, out of reach, fallen or with that hand filled ends the
    # command at that instant, through `Command.collision`, so no reading
    # after it can hand the thing over.
    gives: tuple[Hand, str, str, Hand] | None = None
    # The hand a running receive reaches out, or `both`, read back by
    # `RenderView` the way `offers` is.
    receives: Offer | None = None
    # (person, her hand, thing id, the robot's hand) a receive applies at the
    # middle of its span, `gives` run backwards. None on a receive that takes
    # nothing; a giver gone, fallen or no longer holding it ends the command
    # first, through `Command.collision`.
    takes_from: tuple[str, PersonHand, str, Hand] | None = None
    # (floor anchor, seconds after `started_at`) the vacuum stands on from that
    # instant, decided at issue like `hops` and never written into the scene:
    # the view derives the machine's place from this and the clock, so a
    # vacuum stopped mid-room leaves the picture by leaving `running`. None on
    # every other command.
    vacuum: tuple[tuple[str, float], ...] | None = None
    # The gesture a running gesture command holds — one of
    # `render.robot_poses.GESTURES` — read back by `RenderView` the way `offers` is: the arms are
    # posed while the command runs and never written into the scene, so a
    # gesture stopped early lowers them by leaving `running`. None on every
    # other command.
    gesture: RobotGesture | None = None

    @field_serializer("resources", when_used="json")
    def _resources_in_one_order(self, resources: frozenset[str]) -> list[str]:
        """A set has no order and a log line has one. Dumped as it iterates,
        the field followed the process's hash seed, so two runs of one script
        in two processes wrote two logs; sorted, they write one."""
        return sorted(resources)

    def checkpoints(self) -> tuple[float, ...]:
        """Seconds after `started_at` at which the picture changes without an
        event: each of the robot's hops, and each of the vacuum's legs plus
        the instants it cleans and leaves. The engine queues one per entry."""
        seconds = [at for _spot, at, _facing in self.hops or ()]
        if self.vacuum is not None:
            seconds += [at for _anchor, at in self.vacuum]
            seconds += [VACUUM_CLEANS_AT_S, VACUUM_LEAVES_AT_S]
        return tuple(seconds)

    def vacuum_at(self, at: datetime) -> str | None:
        """The floor anchor the vacuum stands on at this instant, or None while
        it is docked — before it appears and once it has left."""
        if self.vacuum is None:
            return None
        elapsed = (at - self.started_at).total_seconds()
        if not VACUUM_APPEARS_AT_S <= elapsed < VACUUM_LEAVES_AT_S:
            return None
        return [anchor for anchor, since in self.vacuum if since <= elapsed][-1]


class RenderView(BaseModel):
    """The scene as the renderer sees it — and nothing else it does not read.

    The render cache is keyed on this rather than on the whole scene, so two
    instants that differ only in which command is in flight are one render.
    The sun is chosen by the hour and the lamps by each room's state, which is
    what makes "while nothing moves, two different instants produce one
    render" true rather than aspirational.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    house_key: str
    hour: int = Field(ge=0, le=23)
    robot_place: str
    robot_at: str
    robot_facing: str
    robot_body: Body
    # Sorted for the same reason `people` is: the key depends on the values and
    # not on the order somebody happened to write them in.
    robot_joints: tuple[tuple[str, float], ...]
    # (name, avatar, place, at, posture, mood, lookat, gesture, facing), sorted,
    # so the key does not depend on dictionary order. `facing` is in the key
    # like `lookat`: a body turned a different way is a different picture.
    people: tuple[
        tuple[str, str, str, str, Posture, Mood, str | None, Gesture | None, str | None], ...
    ]
    # (id, kind, place, at), sorted for the same reason. In the view — and so
    # in the cache key — from the day things exist, even before the renderer
    # draws them: a frame rendered without the mug and one with it must never
    # share a cache entry. Resting things only; a held one has no spot.
    things: tuple[tuple[str, str, str, str], ...] = ()
    thing_yaws: tuple[tuple[str, float], ...] = ()
    contained: tuple[tuple[str, str, str], ...] = ()
    # (hand, id, kind), sorted — where the held things went. In the key for
    # the reason `things` is: a frame with the can in the right hand and one
    # with it on the desk must never share a cache entry.
    holding: tuple[tuple[str, str, str], ...] = ()
    # (person, hand, id, kind), sorted — what the people carry, out of the
    # house excluded like the people themselves. In the key for the reason
    # `holding` is: a frame with the can in Emily's hand and one with it in
    # the robot's must never share a cache entry.
    held_by_people: tuple[tuple[str, str, str, str], ...] = ()
    # The hand a running handover holds out, or `both`, before its give
    # moment — derived from `running`, so a cut handover lowers the arm by
    # ceasing to run. In the key because the offered carry and the resting one
    # are two pictures, and one arm out and two are two more.
    offering: str | None = None
    # The hand a running receive reaches out empty, or `both`, before its take
    # moment, derived from `running` the way `offering` is.
    receiving: str | None = None
    # The gesture the arms hold, from the running gesture command — in the key
    # because a body waving and a body at rest are two pictures.
    robot_gesture: str | None = None
    # Physical leaf IDs, shared with navigation and the renderer.
    floor_placements: tuple[tuple[str, str], ...] = ()
    closed_doors: tuple[str, ...] = ()
    # (room, curtains, lights, tv, ((liquid, anchor), ...)), sorted — every
    # room state a picture can show. The speaker and climate are left out:
    # nothing draws them, so two instants that differ only in them are one
    # render. In the key from the day the state exists, before the renderer
    # draws any of it, for the reason `things` were: a frame with the curtains
    # shut and one with them open must never share a cache entry.
    rooms: tuple[tuple[str, str | None, str, str | None, tuple[tuple[str, str], ...]], ...] = ()
    # (room, floor anchor) the vacuum is drawn on, derived from `running` the
    # way `offering` is, so a cut vacuum leaves the picture by leaving
    # `running`. None while no machine is out.
    vacuum: tuple[str, str] | None = None

    def digest(self) -> str:
        """Sorted before hashing, the same way `HouseSpec.key` is.

        `model_dump_json()` follows field-declaration order, so reordering the
        fields above would churn every key in the cache and quietly re-render
        the lot at 37 s a frame. Sorting means the key depends on the values and
        nothing else.
        """
        canonical = json.dumps(self.model_dump(mode="json"), sort_keys=True)
        return hashlib.sha256(canonical.encode()).hexdigest()[:16]


class Scene(BaseModel):
    """Everything true about the world at one instant.

    Treated as a snapshot: nothing mutates a scene, it is replaced. `frozen`
    stops a field being reassigned but cannot stop `people[...] = ...`, so that
    rule is a convention here rather than a guarantee — `people` stays a mapping
    because looking a person up by name is the most common thing anybody does
    with a scene, and a tuple of pairs would tax every one of those to close a
    hole nothing has walked through.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    at: datetime
    house_key: str
    robot: RobotInScene
    people: dict[str, PersonInScene]
    things: dict[str, ThingInScene] = Field(default_factory=dict)
    running: tuple[RunningCommand, ...] = ()
    # Physical leaf IDs whose closed geometry is active.
    closed_doors: tuple[str, ...] = ()
    # Room name to what its switchable pieces are set to. Filled from the
    # episode's `setup.rooms` over the house's device catalogue at
    # composition; a room absent here is a room whose state nothing asked
    # about, and it is drawn as the house was baked.
    rooms: dict[str, RoomState] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _a_person_is_not_named_like_a_thing(self) -> Scene:
        """`locate` answers people first, so a cast member called `cup-0` would
        silently shadow the thing forever. Convention is not a guard."""
        shaped = [name for name in self.people if THING_ID.match(name)]
        if shaped:
            raise ValueError(
                f"people named like thing ids: {shaped} — a person's name may not be <kind>-<n>"
            )
        return self

    @model_validator(mode="after")
    def _robot_is_not_a_person(self) -> Scene:
        """`lookat: robot` is the reserved word for the machine; a cast member
        with that name would silently be looked past forever."""
        if "robot" in self.people:
            raise ValueError("a person may not be named 'robot' — lookat reserves it")
        return self

    @model_validator(mode="after")
    def _a_gaze_lands_on_something_present(self) -> Scene:
        """`lookat` names the robot, another person or a thing in this scene.

        Checked here and not on the person, because one person cannot know who
        else is in the scene. A name that resolves to nothing would otherwise
        surface at render time, three frames from the episode that wrote it.
        """
        for name, person in self.people.items():
            target = person.lookat
            if target is None or target == "robot":
                continue
            if target == name:
                raise ValueError(f"{name} cannot lookat themselves")
            if target not in self.people and target not in self.things:
                raise ValueError(
                    f"{name} looks at {target!r}, which is not the robot, a person or "
                    "a thing in this scene"
                )
        return self

    @model_validator(mode="after")
    def _a_body_faces_something_present(self) -> Scene:
        """`facing` names the robot, `away`, or another person in this scene.

        The two reserved words are the machine and the back-to-it turn; anything
        else is a cast member who has to actually be here, checked for the same
        reason `lookat` is — a name that resolves to nobody would otherwise
        surface as a wrong body angle at render time, not at composition.
        """
        for name, person in self.people.items():
            target = person.facing
            if target is None or target in ("robot", "away"):
                continue
            if target == name:
                raise ValueError(f"{name} cannot face themselves")
            if target not in self.people:
                raise ValueError(
                    f"{name} faces {target!r}, which is not the robot, 'away', or "
                    "another person in this scene"
                )
        return self

    @model_validator(mode="after")
    def _things_are_named_by_their_kind_and_stand_apart(self) -> Scene:
        """A thing's id is `<kind>-<n>` — the id is how a log line reads — and
        two things cannot rest on one spot: the spots were spaced for one. A
        thing on a floor spot keeps the bodies off it the same way."""
        bodies = {(p.place, p.at): n for n, p in self.people.items() if p.place is not None}
        bodies[(self.robot.place, self.robot.at)] = "the robot"
        taken: dict[tuple[str, str], str] = {}
        for name, thing in self.things.items():
            if not re.fullmatch(rf"{re.escape(thing.kind)}-\d+", name):
                raise ValueError(f"{name!r} is a {thing.kind}, and an id is <kind>-<n>")
            if thing.place is None or thing.at is None:
                continue  # held: its whereabouts are the hand's, checked below
            spot = (thing.place, thing.at)
            if spot in bodies:
                raise ValueError(
                    f"{name} rests on {thing.place}/{thing.at}, where {bodies[spot]} stands"
                )
            if spot in taken:
                raise ValueError(
                    f"{name} and {taken[spot]} both rest on {thing.place}/{thing.at} — "
                    "a spot holds one thing"
                )
            taken[spot] = name
        return self

    @model_validator(mode="after")
    def _a_spotless_thing_is_held_and_a_held_thing_is_spotless(self) -> Scene:
        """One cross-check, both directions, over every hand in the scene —
        the robot's and the people's: each value in a `holding` is a thing
        with no spot, each thing with no spot is in exactly one hand anywhere.
        A name in two hands, whoever owns them, is refused by the same pass."""
        held = sorted(
            name
            for holding in (self.robot.holding, *(p.holding for p in self.people.values()))
            for name in holding.values()
        )
        twice = sorted({n for n in held if held.count(n) > 1})
        if twice:
            raise ValueError(f"in two hands at once: {twice}")
        ghosts = sorted(n for n in held if n not in self.things)
        if ghosts:
            raise ValueError(f"holding names things the scene does not have: {ghosts}")
        seated = sorted(n for n in held if self.things[n].place is not None)
        if seated:
            raise ValueError(f"held and standing on a spot at once: {seated}")
        containers = [t.inside for t in self.things.values() if t.inside is not None]
        if len(set(containers)) != len(containers):
            raise ValueError("a container cavity has only one placement slot")
        for name, thing in self.things.items():
            if thing.inside is None:
                continue
            if name in held:
                raise ValueError(f"{name}: held and contained at once")
            chain = {name}
            parent = thing.inside
            while parent is not None:
                if parent not in self.things:
                    raise ValueError(f"{name}: unknown container {parent}")
                if parent in chain:
                    raise ValueError(f"{name}: cyclic containment")
                chain.add(parent)
                parent = self.things[parent].inside
        loose = sorted(
            n
            for n, t in self.things.items()
            if t.place is None and t.inside is None and n not in held
        )
        if loose:
            raise ValueError(f"things with no spot and no hand: {loose}")
        return self

    @property
    def weekday(self) -> str:
        return WEEKDAYS[self.at.weekday()]

    def view(self) -> RenderView:
        """The projection the renderer reads. Adding a field the renderer uses
        means adding it here, or the cache will hand back a stale picture."""
        return RenderView(
            house_key=self.house_key,
            floor_placements=tuple(
                sorted(
                    (name, p.floor_placement)
                    for name, p in self.people.items()
                    if p.floor_placement is not None
                )
            ),
            hour=self.at.hour,
            robot_place=self.robot.place,
            robot_at=self.robot.at,
            robot_facing=self.robot.facing,
            robot_body=self.robot.body,
            robot_joints=tuple(sorted(self.robot.joints)),
            people=tuple(
                sorted(
                    (
                        name,
                        p.avatar,
                        p.place,
                        p.at,
                        p.posture,
                        p.mood,
                        p.lookat,
                        p.gesture,
                        p.facing,
                    )
                    for name, p in self.people.items()
                    if p.place is not None
                )
            ),
            things=tuple(
                sorted(
                    (name, t.kind, t.place, t.at)
                    for name, t in self.things.items()
                    if t.place is not None and t.at is not None
                )
            ),
            thing_yaws=tuple(
                sorted((n, t.yaw) for n, t in self.things.items() if t.yaw is not None)
            ),
            contained=tuple(
                sorted(
                    (name, t.kind, t.inside)
                    for name, t in self.things.items()
                    if t.inside is not None
                )
            ),
            holding=tuple(
                sorted(
                    (hand, name, self.things[name].kind)
                    for hand, name in self.robot.holding.items()
                )
            ),
            # Offered until the give moment; a handover with no give moment —
            # nobody takes it — offers until it finishes and leaves `running`.
            offering=next(
                (
                    running.offers
                    for running in self.running
                    if running.offers is not None
                    and (
                        running.gives is None
                        or self.at
                        < running.started_at
                        + (running.ends_at - running.started_at) * HANDOVER_GIVE_AT
                    )
                ),
                None,
            ),
            receiving=next(
                (
                    running.receives
                    for running in self.running
                    if running.receives is not None
                    and (
                        running.takes_from is None
                        or self.at
                        < running.started_at
                        + (running.ends_at - running.started_at) * HANDOVER_GIVE_AT
                    )
                ),
                None,
            ),
            robot_gesture=next(
                (running.gesture for running in self.running if running.gesture is not None),
                None,
            ),
            held_by_people=tuple(
                sorted(
                    (person, hand, name, self.things[name].kind)
                    for person, p in self.people.items()
                    if p.place is not None
                    for hand, name in p.holding.items()
                )
            ),
            closed_doors=tuple(sorted(self.closed_doors)),
            rooms=tuple(
                sorted(
                    (
                        name,
                        state.curtains,
                        state.lights,
                        state.tv,
                        tuple(sorted((s.liquid, s.at) for s in state.spills)),
                    )
                    for name, state in self.rooms.items()
                )
            ),
            vacuum=next(
                (
                    (running.arguments["room"], anchor)
                    for running in self.running
                    if (anchor := running.vacuum_at(self.at)) is not None
                ),
                None,
            ),
        )
