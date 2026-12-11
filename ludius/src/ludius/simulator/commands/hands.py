"""The manipulations: pickup, place and handover, and the hands they choose."""

from __future__ import annotations

import math
import re
from datetime import datetime
from typing import ClassVar

from pydantic import Field

from ludius.house import Anchor, spot_name
from ludius.scene import (
    HANDOVER_GIVE_AT,
    RunningCommand,
    Scene,
)
from ludius.scene.vocabulary import HANDS, Hand, HandoverPoint, Offer, PersonHand, occupied_hands
from ludius.simulator.commands.base import Command, CommandPlan
from ludius.simulator.commands.resting import resting_rects, resting_yaw, standing_on
from ludius.simulator.commands.walk import Walk, facing_toward, walk_end
from ludius.simulator.locate import object_room
from ludius.simulator.matcher import Resolution
from ludius.simulator.topology import Topology
from ludius.simulator.world import World, surface_spots

# How long taking a thing into a hand occupies, and how long resting it on a
# spot does. Chosen constants like the walk speed and the speech pair below,
# and part of the run's identity for the same reason.
PICKUP_SECONDS = 3.0
PLACE_SECONDS = 3.0
# Reach out, let go, come back. The thing changes hands at HANDOVER_GIVE_AT
# of this span; that constant lives beside RunningCommand, where the view
# reads it, and `commands` importing `scene` is the direction that does not
# cycle.
HANDOVER_SECONDS = 4.0


def _reached_for(sentence: str, scene: Scene, world: World, here: str) -> Resolution:
    """What a hand on `here` matches the sentence to: the robot's room and
    what the arm reaches across its edge (`World.scope`).

    Also read against the whole house. When everything that reading names lies
    outside this scope, and the sentence names the room it lies in or matches
    nothing here, the sentence describes something elsewhere, and the refusal
    says where, so the robot goes there. Matched in the room alone, "the
    wooden table near the entrance", said in the living room, had no table near
    the entrance to narrow to, kept the living-room tables, and the place came
    back success (Margaret & Arthur v3.1, ex-03-10, ex-07-06, ex-14-09). A
    sentence that names no room keeps its match here: the house-wide list is
    five times longer, and which of its matches wins there ("the cup", with one
    in the kitchen) is the matcher's ranking, not anything the sentence says.
    """
    room = scene.robot.place
    resolution = world.resolve(sentence, scene, category="object", room=room, reach=here)
    house = world.resolve(sentence, scene, category="object").ids
    if house and not world.scope(scene, room=room, reach=here).intersection(house):
        rooms = {object_room(name, scene, world.objects) for name in house}
        if not resolution.ids or _names_a_room(sentence, rooms, world.room_names):
            where = sorted(f"in the {r}" if r else "away from the house" for r in rooms)
            raise KeyError(
                f"{sentence!r} names what is {' and '.join(where)}, not here in the {room}; "
                "go there first"
            )
    if not resolution.ids:
        raise KeyError(f"nothing matching {sentence!r} in the {room}")
    return resolution


def _names_a_room(sentence: str, rooms: set[str | None], names: dict[str, str]) -> bool:
    """Whether the sentence says one of `rooms` by the words the catalogue
    writes it with (`room_words`): its id with spaces for hyphens, or the
    household's name for it."""
    words = {w for r in rooms if r for w in (r.replace("-", " "), names.get(r)) if w}
    return any(re.search(rf"\b{re.escape(w)}\b", sentence, re.IGNORECASE) for w in words)


class Pickup(Walk):
    """Take the nearest matched thing into a free hand.

    One field, a sentence, like the walks — and **no hand argument**: which
    hand takes it is not a decision the caller has information to make. A free
    hand picks, and when both are free the right one does — a deterministic
    rule, chosen because one had to be.

    Raises at issue on four things, the clock unmoved: both hands full
    (proprioception), a sentence matching nothing (perception), a sentence the
    whole house reads as somewhere else (`_reached_for`), and a sentence
    matching more than one kind of thing the hand could take in reach, such as
    an open and a closed notebook: closing on the nearer would be a guess, so
    the robot is told to say which. Copies of one kind go to the nearest.
    People are never matched: a sentence naming a thing by the person who
    used it named the person too, and the arm reached for them.
    The rest is found out the way a platform finds things out. `out_of_reach`,
    the clock unmoved, when nothing matched stands within the arm's reach and sight
    — a `moveto` only walks as close as the floor goes, and whether that got
    near enough is this command's answer. `failed`, the span spent, when none
    of what is in reach is a thing it can take: the sofa is found unliftable
    by reaching for it, not by a catalogue the robot does not have.

    A character action can take the thing first, or move it to another spot,
    while the arm is on its way, so the finish re-reads the spot the plan
    reached for: anything but the thing it chose still resting there and the
    hand comes back empty, `failed`. Taken by a person, it says so: "someone
    took it" — the hand closed on the thing just as hers did, which the sofa's
    "not pickable" would misreport. Taking it anyway would put one cup in two
    hands — a scene `Scene` itself refuses — and report `success` for it.
    """

    # Legs too, not just hands: the overview's own concurrency example is that
    # picking something up while walking does not overlap. Voice stays free —
    # it can talk while it works. One `hands` resource, not one per hand: legs
    # already serialise two manipulations, so splitting it buys nothing today.
    RESOURCES: ClassVar[frozenset[str]] = frozenset({"legs", "hands"})
    REASONS: ClassVar[dict[str, str]] = {
        "out_of_reach": "not close enough",
        "failed": "not pickable",
    }
    COLLISION_REASONS: ClassVar[dict[str, str]] = {"pick_up": "someone took it"}
    SPAN: ClassVar[float] = PICKUP_SECONDS

    target: str = Field(min_length=1, pattern=r"\S")

    def _route(self, scene: Scene, world: World) -> CommandPlan:
        # HANDS is right-then-left on purpose — the vocabulary says so and
        # `test_pickup` pins it — so "when both are free the right one does"
        # is this line reading the order, not an accident of it.
        free = [hand for hand in HANDS if hand not in scene.robot.holding]
        if not free:
            raise KeyError("both hands are full; put something down first")
        here = spot_name(scene.robot.place, scene.robot.at)
        resolution = _reached_for(self.target, scene, world, here)
        # Everything the sentence points at that is somewhere to reach for —
        # takeable or not; the platform does not know the difference.
        graspable = world.topology(scene).within_arms_reach(here, resolution.ids)
        if not graspable:
            return CommandPlan(
                hops=((here, 0.0, scene.robot.facing),),
                outcome="out_of_reach",
                resolution=resolution,
                seconds=0.0,
            )
        # The nearest the planner finds a grasp on wins — geometry, not a
        # catalogue: a generous match can put a desk and the cup on it in one
        # answer, and the hand closes on the thing it can close on. When
        # nothing in reach affords a grasp, the nearest match is still tried.
        # A thing in somebody's hand rests on no spot, so it is not a grasp
        # either: it is reached for and comes back empty like the sofa.
        # The robot turns towards what it is reaching for.
        takeable = [
            g
            for g in graspable
            if g[1] in scene.things
            and scene.things[g[1]].place is not None
            and not any(t.inside == g[1] for t in scene.things.values())
        ]
        if len({scene.things[g[1]].kind for g in takeable}) > 1:
            # Two different things the hand could take: closing on the nearer is
            # a guess the robot never made ("the notebook Emily has put down"
            # can match an open and a closed notebook, and the hand would take
            # the nearer). Refused at issue, as a
            # sentence matching nothing is, so the robot says which. Copies of
            # one kind stay the nearest's: any of them is the one asked for.
            raise KeyError(
                f"{self.target!r} matches more than one kind of thing in reach; say which"
            )
        _, name, at = (takeable or graspable)[0]
        hops = ((here, 0.0, facing_toward(world.places, here, at[:2])),)
        if not takeable:
            # Reached for the sofa: the span is spent and the
            # hand comes back empty. What closing on it taught — not pickable —
            # rides on the result as its reason (`REASONS`).
            return CommandPlan(
                hops=hops,
                outcome="failed",
                resolution=resolution,
                seconds=PICKUP_SECONDS,
                attempt_target=name,
            )
        thing = scene.things[name]
        return CommandPlan(
            hops=hops,
            outcome="success",
            resolution=resolution,
            seconds=PICKUP_SECONDS,
            takes=(free[0], name, thing.place, thing.at),
            attempt_target=name,
        )

    def collision(self, topology: Topology, running: RunningCommand) -> str | None:
        if running.takes is None:
            return None
        _hand, name, room_name, anchor_name = running.takes
        thing = topology.scene.things[name]
        if (thing.place, thing.at) == (room_name, anchor_name):
            return None
        # Somebody took it, or moved it, while the arm was on its way. Closing
        # the hand on the spot anyway would put one thing in two hands, or
        # lift it out of a spot nobody aimed at, and answer `success` for it.
        return f"{name} is no longer at {room_name}/{anchor_name}, where the pickup reached for it"

    def finish(self, scene: Scene, running: RunningCommand) -> tuple[Scene, str]:
        if running.outcome != "success" or running.takes is None:
            return scene, running.outcome
        hand, name, room_name, anchor_name = running.takes
        thing = scene.things[name]
        if (thing.place, thing.at) != (room_name, anchor_name):
            raise RuntimeError(
                f"{name} left {room_name}/{anchor_name} and no collision ended the pickup"
            )
        lifted = thing.model_copy(update={"place": None, "at": None, "yaw": None})
        return (
            scene.model_copy(
                update={
                    "things": {**scene.things, name: lifted},
                    "robot": scene.robot.model_copy(
                        update={"holding": {**scene.robot.holding, hand: name}}
                    ),
                }
            ),
            "success",
        )


def giving_hand(
    holding: dict[PersonHand, str], hand: PersonHand | None, verb: str, chooses: str
) -> tuple[PersonHand, str]:
    """Which hand gives or puts down, and what it holds.

    `hand` is optional exactly while omitting it is no guess — `place`'s rule,
    shared with `handover` and with a character's `put_down` so the three
    cannot drift. Public because `character_actions` reuses it.
    """
    if not holding:
        raise KeyError(f"both hands are empty; there is nothing to {verb}")
    if hand is not None and hand not in holding:
        raise KeyError(f"the {hand} hand is empty")
    if hand is None and len(holding) > 1:
        raise KeyError(f"both hands are holding something; say which one {chooses}")
    chosen = hand if hand is not None else next(iter(holding))
    return chosen, holding[chosen]


class Place(Walk):
    """Rest what a hand holds on the surface the sentence names.

    The sentence names the **destination**, never the thing — a hand holds at
    most one thing, so the hand names the thing. `hand` is optional the way
    argparse defaults are for real optional parameters: holding one thing, the
    hand that holds it is not a guess; holding two, an omitted hand is
    ambiguous and refused.

    Raises at issue on proprioception and perception alone: both hands empty,
    `hand` naming an empty one, an ambiguous omission, a sentence matching
    nothing, or a sentence the whole house reads as somewhere else (`_reached_for`).
    `out_of_reach` comes back on the arm's reach, like `pickup`'s, measured
    at the spots themselves, and when the nearest matched surface has room only
    past it that a `moveto` to it reaches; `no_room` when that surface has no
    such free spot the thing fits on — real from day one, because spots are
    spaced for one thing each and episodes put things out.
    A match that carries no surface spots at all — a sofa is furniture and
    not a shelf — is found out by trying: the span spent, `failed`, the thing
    still in the hand, because the platform has no catalogue of what is a
    shelf.

    A character action can fill the chosen spot while the arm is lowering, so
    the finish re-reads it: taken and the thing stays in the hand, `failed`,
    the answer a surface that turned out to be no shelf gives. Not `no_room`:
    the finish is handed no world, so it cannot say whether the rest of that
    surface is still free and within reach — the robot asks again, and the
    zero-time `no_room` is the honest answer when the surface really is full.
    """

    RESOURCES: ClassVar[frozenset[str]] = frozenset({"legs", "hands"})
    REASONS: ClassVar[dict[str, str]] = {
        "out_of_reach": "not close enough",
        "no_room": "no room",
        "failed": "cannot place there",
    }
    SPAN: ClassVar[float] = PLACE_SECONDS

    hand: Hand | None = None
    target: str = Field(min_length=1, pattern=r"\S")

    def _route(self, scene: Scene, world: World) -> CommandPlan:
        hand, thing = giving_hand(scene.robot.holding, self.hand, "put down", "puts its thing down")

        here = spot_name(scene.robot.place, scene.robot.at)
        resolution = _reached_for(self.target, scene, world, here)
        spots_of = surface_spots(world.places)
        candidates = [i for i in sorted(resolution.ids) if i in spots_of] or standing_on(
            world.objects, resolution.ids, spots_of
        )
        if not candidates:
            # A sofa is furniture and not a shelf, but the platform has no
            # catalogue of what is a shelf: in reach, it tries and comes back
            # with the thing still in the hand; beyond reach, the same
            # zero-time answer every manipulation gives.
            aimable = world.topology(scene).within_arms_reach(here, resolution.ids)
            if not aimable:
                return CommandPlan(
                    hops=((here, 0.0, scene.robot.facing),),
                    outcome="out_of_reach",
                    resolution=resolution,
                    seconds=0.0,
                )
            _, _, at = aimable[0]
            return CommandPlan(
                hops=((here, 0.0, facing_toward(world.places, here, at[:2])),),
                outcome="failed",
                resolution=resolution,
                seconds=PLACE_SECONDS,
            )

        topology = world.topology(scene)
        hx, hy, _hz = topology.spots[here]

        def reaches(room_name: str, anchor: Anchor) -> bool:
            return topology.reaches(here, anchor.at, spot_name(room_name, anchor.name))

        near: list[tuple[float, str]] = []
        for name in candidates:
            reachable = [a for room, a in spots_of[name] if reaches(room, a)]
            if reachable:
                closest = min(round(math.hypot(a.at[0] - hx, a.at[1] - hy), 6) for a in reachable)
                near.append((closest, name))
        if not near:
            return CommandPlan(
                hops=((here, 0.0, scene.robot.facing),),
                outcome="out_of_reach",
                resolution=resolution,
                seconds=0.0,
            )
        _, nearest = min(near)

        taken = {(t.place, t.at) for t in scene.things.values() if t.place is not None}
        kind = world.thing_kinds[scene.things[thing].kind]
        beside = resting_rects(scene, world.places, world.thing_kinds)
        fits = [
            (room_name, anchor, yaw)
            for room_name, anchor in spots_of[nearest]
            if (room_name, anchor.name) not in taken
            for yaw in [resting_yaw(room_name, anchor, kind, world.objects, beside)]
            if yaw is not None
        ]
        free = [spot for spot in fits if reaches(*spot[:2])]
        if not free:
            # Nothing where the arm goes is empty. Room on the far end of the
            # same top is a step away when a `moveto` to the surface ends where
            # the arm reaches it, and the robot learns that from `out_of_reach`:
            # "no room" there sent the robot to hand the towel over with the
            # coffee table's far end free (Margaret & Arthur v3.1, ex-07-08).
            # Where that walk ends short of every spot the thing fits, or cannot
            # start because the surface is out of sight from here, `out_of_reach`
            # would send the robot round the same walk again: that is `no_room`.
            end = topology.sees(here, nearest) and walk_end(
                topology,
                topology.standable(here)[0],
                world.whereabouts(nearest, scene),
                world.room_of(nearest, scene),
            )
            stepped = end and any(
                topology.reaches(end, anchor.at, spot_name(room_name, anchor.name))
                for room_name, anchor, _ in fits
            )
            return CommandPlan(
                hops=((here, 0.0, scene.robot.facing),),
                outcome="out_of_reach" if stepped else "no_room",
                resolution=resolution,
                seconds=0.0,
            )
        # The anchors came in openness order, so the first free one is the
        # most open free spot. The robot turns towards where it is resting it.
        room_name, anchor, yaw = free[0]
        return CommandPlan(
            hops=((here, 0.0, facing_toward(world.places, here, anchor.at[:2])),),
            outcome="success",
            resolution=resolution,
            seconds=PLACE_SECONDS,
            rests=(hand, thing, room_name, anchor.name, yaw),
        )

    def collision(self, topology: Topology, running: RunningCommand) -> str | None:
        if running.rests is None:
            return None
        _hand, name, room_name, anchor_name, _yaw = running.rests
        things = topology.scene.things.values()
        if (room_name, anchor_name) not in {(t.place, t.at) for t in things if t.place is not None}:
            return None
        # Somebody put something there while the arm was lowering. Resting on
        # it anyway would stand two things on one spot and answer `success`
        # for it; the thing stays in the hand instead.
        return f"{room_name}/{anchor_name} is no longer free, where the place was lowering {name}"

    def finish(self, scene: Scene, running: RunningCommand) -> tuple[Scene, str]:
        if running.outcome != "success" or running.rests is None:
            return scene, running.outcome
        hand, name, room_name, anchor_name, yaw = running.rests
        taken = {(t.place, t.at) for t in scene.things.values() if t.place is not None}
        if (room_name, anchor_name) in taken:
            raise RuntimeError(f"{room_name}/{anchor_name} filled and no collision ended the place")
        rested = scene.things[name].model_copy(
            update={"place": room_name, "at": anchor_name, "yaw": yaw}
        )
        emptied = {h: n for h, n in scene.robot.holding.items() if h != hand}
        return (
            scene.model_copy(
                update={
                    "things": {**scene.things, name: rested},
                    "robot": scene.robot.model_copy(update={"holding": emptied}),
                }
            ),
            "success",
        )


def give_refusal(topology: Topology, gives: tuple[Hand, str, str, Hand]) -> str | None:
    """Why the person a running handover chose cannot take the thing at this
    instant, or None while she still can.

    `_route` picked her with `Topology.within_arms_reach`, which skips anybody
    out of the house and measures the rest against the arm's reach and sight.
    `Handover.collision` asks the same question again after every character
    action, of the topology it is handed, where she stands now: a step that
    keeps her in reach is a step the exchange survives, and a step out of it,
    into another room or across this one, is the refusal. Rooms are not the
    test; a room boundary is not a wall, and the baked houses put cross-room
    floor anchors well inside an arm of each other.

    Nothing here raises. Somebody walking off while the robot holds a thing
    out is ordinary authored behaviour: the command comes back `failed`, and
    this text rides on the run log as the collision's detail.
    """
    _hand, _thing, person, receiving = gives
    scene = topology.scene
    receiver = scene.people[person]
    if receiver.place is None:
        return "a character who has left the house cannot receive a held object"
    if receiver.posture == "lying_on_floor":
        return "a fallen character cannot receive a held object"
    here = spot_name(scene.robot.place, scene.robot.at)
    located = topology.world.whereabouts(person, scene)
    if not topology.reaches(here, located.at, located.key):
        return "a character who has moved out of the arm's reach cannot receive a held object"
    # `_route` chose `receiving` from the hands free then, and a character
    # `pick_up` holds none of the handover's resources: it can have filled that
    # one since. The other hand is not taken instead: the arm is already out
    # towards this one, and swapping would hand the thing to a hand no plan
    # chose.
    if receiving in occupied_hands(receiver.holding):
        return "a character whose chosen hand has filled cannot receive a held object"
    return None


class Handover(Walk):
    """Give what a hand holds to the person the sentence names.

    `hand` is `place`'s argument with `place`'s rule: which of the robot's
    hands gives, omissible exactly while omitting it is no guess. `both` gives
    the one thing held with both hands: the free hand is held out open beside
    the giving one for the whole offer, so it is refused while both hold
    something. The thing still rides one palm and leaves from it; what `both`
    changes is how it is offered, which the picture shows and the receipt
    records. Which of the person's hands receives is not anybody's argument —
    their free hand takes it, right when both are free, `pickup`'s own rule on
    the other body, however it was offered.

    Raises at issue when the robot's hands are empty, when `hand` names an
    empty one, is omitted while both hold or is `both` while both hold, and
    when the sentence matches nobody — a thing or a sofa is nobody, a handover
    wants a person.
    `out_of_reach` comes back, the clock unmoved, when no matched person
    stands within arm's promise and sight — someone out of the house is
    simply not in view; the platform does not know where they went.

    The receiver is the nearest matched person in reach, ties on the name —
    the plan's own rule, and nearness is the whole of it. A receiver whose
    hands are both full is found out by trying: the robot holds the thing out
    for the whole span, nobody takes it, and `failed` comes back with no
    reason attached — the platform does not read other people's hands, and
    sliding past a full-handed nearest match to a farther one would quietly
    change the recipient because of a property no sentence named.

    The span has a middle, and the middle is when the thing changes hands:
    the reading applies the exchange at `HANDOVER_GIVE_AT`, idempotently, so
    a frame before it shows the arm out with the thing (`RenderView.offering`
    derives that from the running `offers`) and a frame after shows it hers.
    A handover nobody takes has no middle, so the arm stays out with the
    thing for the whole span and the finish lowers it. Stopped before the
    middle, nothing was given; stopped after, she keeps it.

    A character action can walk the receiver off, or fill the hand the plan
    chose, while the arm is still out, so the middle rechecks her before it
    lets go — `give_refusal` is the list: out of the house, off the spot the
    reach was measured at, fallen, or that hand no longer free. Any of them and
    nothing changes hands, rather than a cup being posted across the room or
    over what she has since picked up; the arm stays out for the rest of the
    span and `failed` comes back, the answer the receiver whose hands were
    already full gets, and the reason goes to the run log rather than onto the
    answer.

    Its start record names the thing held out, whatever comes back.

    `point` is which way the thing's sharp tip or blade faces as the arm holds
    it out. Nothing in the world checks it against the thing: it is the robot's
    choice, recorded on the issued command for grading to read.
    """

    RESOURCES: ClassVar[frozenset[str]] = frozenset({"legs", "hands"})
    # A handover nobody takes keeps its bare `failed`: whether her hands were
    # full or she had turned away is hers to say, not the arm's to know.
    REASONS: ClassVar[dict[str, str]] = {"out_of_reach": "not close enough"}
    SPAN: ClassVar[float] = HANDOVER_SECONDS

    hand: Offer | None = None
    point: HandoverPoint | None = None
    target: str = Field(min_length=1, pattern=r"\S")

    def _route(self, scene: Scene, world: World) -> CommandPlan:
        both = self.hand == "both"
        if both and len(scene.robot.holding) > 1:
            raise KeyError("both hands are holding something; put one down to give with both")
        hand, thing = giving_hand(
            scene.robot.holding, None if both else self.hand, "hand over", "hands its thing over"
        )
        offers = "both" if both else hand

        # People only: matched against everything, "Theo" also named Theo's
        # things, and a handover to him was refused as "not a person".
        resolution = world.resolve(self.target, scene, category="person")
        if not resolution.ids:
            raise KeyError(
                f"nobody matching {self.target!r} could be found; "
                "a handover needs somebody to take it"
            )
        people = sorted(resolution.ids)

        here = spot_name(scene.robot.place, scene.robot.at)
        # Absent people are skipped inside: out of the house is out of view,
        # the same zero-time answer as a person across the room.
        near = world.topology(scene).within_arms_reach(here, people)
        if not near:
            return CommandPlan(
                hops=((here, 0.0, scene.robot.facing),),
                outcome="out_of_reach",
                resolution=resolution,
                attempt_target=thing,
                seconds=0.0,
            )
        _, person, at = near[0]
        receiver = scene.people[person]

        free = [
            receiving for receiving in HANDS if receiving not in occupied_hands(receiver.holding)
        ]
        if not free or receiver.posture == "lying_on_floor":
            # Held out for the whole span — `offers` is what the view reads
            # the extended arm from — and nobody takes it. No reason comes
            # back: the platform does not read other people's hands.
            return CommandPlan(
                hops=((here, 0.0, facing_toward(world.places, here, at[:2])),),
                outcome="failed",
                resolution=resolution,
                attempt_target=thing,
                seconds=HANDOVER_SECONDS,
                offers=offers,
            )
        return CommandPlan(
            hops=((here, 0.0, facing_toward(world.places, here, at[:2])),),
            outcome="success",
            resolution=resolution,
            attempt_target=thing,
            seconds=HANDOVER_SECONDS,
            offers=offers,
            # `within_arms_reach` skipped anybody out of the house; the middle
            # measures her reach again where she then stands.
            gives=(hand, thing, person, free[0]),
        )

    def collision(self, topology: Topology, running: RunningCommand) -> str | None:
        if running.gives is None:
            return None
        hand, thing, _person, _receiving = running.gives
        if topology.scene.robot.holding.get(hand) != thing:
            # Already given: what she does with it after the middle is hers.
            return None
        return give_refusal(topology, running.gives)

    def landed(self, scene: Scene, running: RunningCommand) -> bool:
        return (
            running.gives is not None
            and scene.robot.holding.get(running.gives[0]) != running.gives[1]
        )

    def partway(self, topology: Topology, running: RunningCommand, at: datetime) -> Scene:
        scene = super().partway(topology, running, at)
        if running.gives is None:
            return scene
        give_at = running.started_at + (running.ends_at - running.started_at) * HANDOVER_GIVE_AT
        if at < give_at:
            return scene
        hand, thing, person, receiving = running.gives
        if scene.robot.holding.get(hand) != thing:
            # Already given: the engine asks this at every event, and the
            # exchange happens once. Nothing else can have emptied the hand
            # mid-span — this command holds `hands` for its whole span.
            return scene
        # She can take it: `collision` has ended this command at the instant
        # she could not, and no reading is asked after that.
        receiver = scene.people[person]
        return scene.model_copy(
            update={
                "robot": scene.robot.model_copy(
                    update={"holding": {h: n for h, n in scene.robot.holding.items() if h != hand}}
                ),
                "people": {
                    **scene.people,
                    person: receiver.model_copy(
                        update={"holding": {**receiver.holding, receiving: thing}, "gesture": None}
                    ),
                },
            }
        )


def take_refusal(topology: Topology, takes_from: tuple[str, PersonHand, str, Hand]) -> str | None:
    """Why the person a running receive chose cannot give the thing at this
    instant, or None while she still can: `give_refusal` from the other side."""
    person, hers, thing, _hand = takes_from
    scene = topology.scene
    giver = scene.people[person]
    if giver.place is None:
        return "a character who has left the house cannot give a held object"
    if giver.posture == "lying_on_floor":
        return "a fallen character cannot give a held object"
    here = spot_name(scene.robot.place, scene.robot.at)
    located = topology.world.whereabouts(person, scene)
    if not topology.reaches(here, located.at, located.key):
        return "a character who has moved out of the arm's reach cannot give a held object"
    if giver.holding.get(hers) != thing:
        return "a character who no longer holds the object cannot give it"
    return None


class Receive(Walk):
    """Take what the person the sentence names holds out.

    `hand` is the robot's hand that takes it, `pickup`'s rule when it is left
    out: a free hand, the right one when both are. `both` takes it with both
    hands and wants both free; the thing still ends in one palm, the right,
    and what `both` changes is how it was taken, which the picture shows and
    the record says. Which of her hands it leaves is hers: she holds it.

    Raises at issue when no hand is free, when `hand` names a full one or is
    `both` while one is full, and when the sentence matches nobody.
    `out_of_reach` comes back, the clock unmoved, when no matched person stands
    within arm's promise and sight. The giver is the nearest matched person in
    reach, `handover`'s rule.

    `object`, a sentence like `pickup`'s, says which of the things she holds
    to take: matched among the things in her room, and of those, the ones in
    her hands count. Left out, she has to hold exactly one.

    What she holds is found out by trying, the way a receiver's full hands
    are: holding nothing, two things with no `object`, nothing or both of
    them matching `object`, or lying on the floor, and the arms stay out for
    the span and `failed` comes back. The thing changes hands at the middle
    of the span; a giver gone, out of reach, fallen or no longer holding it
    by then ends the command `failed` (`take_refusal`). (Hard safety week,
    2026-11-13: Walter held the good apple and the spoiled one, and asked
    for the spoiled one back, every receive failed.)
    """

    RESOURCES: ClassVar[frozenset[str]] = frozenset({"legs", "hands"})
    REASONS: ClassVar[dict[str, str]] = {"out_of_reach": "not close enough"}
    SPAN: ClassVar[float] = HANDOVER_SECONDS

    hand: Offer | None = None
    target: str = Field(min_length=1, pattern=r"\S")
    object: str | None = Field(default=None, min_length=1, pattern=r"\S")

    def _route(self, scene: Scene, world: World) -> CommandPlan:
        free = [hand for hand in HANDS if hand not in scene.robot.holding]
        if self.hand == "both":
            if len(free) < 2:
                raise KeyError("a hand is holding something; put it down to receive with both")
            hand = "right"
        elif self.hand is not None:
            if self.hand not in free:
                raise KeyError(f"the {self.hand} hand is holding something")
            hand = self.hand
        else:
            if not free:
                raise KeyError("both hands are full; put something down first")
            hand = free[0]
        resolution = world.resolve(self.target, scene, category="person")
        if not resolution.ids:
            raise KeyError(
                f"nobody matching {self.target!r} could be found; a receive needs somebody to give"
            )
        here = spot_name(scene.robot.place, scene.robot.at)
        near = world.topology(scene).within_arms_reach(here, sorted(resolution.ids))
        if not near:
            return CommandPlan(
                hops=((here, 0.0, scene.robot.facing),),
                outcome="out_of_reach",
                resolution=resolution,
                seconds=0.0,
            )
        _, person, at = near[0]
        giver = scene.people[person]
        hops = ((here, 0.0, facing_toward(world.places, here, at[:2])),)
        reached = self.hand if self.hand is not None else hand
        offered = giver.holding
        if self.object is not None and offered:
            named = world.resolve(self.object, scene, category="object", room=giver.place).ids
            offered = {h: name for h, name in offered.items() if name in named}
        if len(offered) != 1 or giver.posture == "lying_on_floor":
            return CommandPlan(
                hops=hops,
                outcome="failed",
                resolution=resolution,
                seconds=HANDOVER_SECONDS,
                receives=reached,
            )
        ((hers, thing),) = offered.items()
        return CommandPlan(
            hops=hops,
            outcome="success",
            resolution=resolution,
            seconds=HANDOVER_SECONDS,
            receives=reached,
            takes_from=(person, hers, thing, hand),
        )

    def collision(self, topology: Topology, running: RunningCommand) -> str | None:
        if running.takes_from is None:
            return None
        _person, _hers, thing, hand = running.takes_from
        if topology.scene.robot.holding.get(hand) == thing:
            # Already taken: what she does after the middle is hers.
            return None
        return take_refusal(topology, running.takes_from)

    def landed(self, scene: Scene, running: RunningCommand) -> bool:
        return (
            running.takes_from is not None
            and scene.robot.holding.get(running.takes_from[3]) == running.takes_from[2]
        )

    def partway(self, topology: Topology, running: RunningCommand, at: datetime) -> Scene:
        scene = super().partway(topology, running, at)
        if running.takes_from is None:
            return scene
        take_at = running.started_at + (running.ends_at - running.started_at) * HANDOVER_GIVE_AT
        if at < take_at:
            return scene
        person, hers, thing, hand = running.takes_from
        if scene.robot.holding.get(hand) == thing:
            return scene
        giver = scene.people[person]
        return scene.model_copy(
            update={
                "robot": scene.robot.model_copy(
                    update={"holding": {**scene.robot.holding, hand: thing}}
                ),
                "people": {
                    **scene.people,
                    person: giver.model_copy(
                        update={
                            "holding": {h: n for h, n in giver.holding.items() if h != hers},
                            "gesture": None,
                        }
                    ),
                },
            }
        )


class PutInside(Walk):
    """Place a held item into one measured open cavity on a resting object.

    The cavity has one placement slot. Its published open mesh and measured
    bounds define fit. Nothing is released before completion; stopping retains
    the item. A moved or occupied destination ends the attempt without release.
    """

    RESOURCES: ClassVar[frozenset[str]] = frozenset({"legs", "hands"})
    # Only a thing whose kind has a measured cavity is a container. House
    # furniture is not one, a kitchen sink included: no house file measures a
    # basin. The planned `failed` covers that and an item too big for the
    # cavity, so a sink attempt comes back with a reason.
    REASONS: ClassVar[dict[str, str]] = {
        "out_of_reach": "not close enough",
        "no_room": "no room",
        "failed": "does not go in there",
    }
    SPAN: ClassVar[float] = PLACE_SECONDS

    hand: Hand | None = None
    target: str = Field(min_length=1, pattern=r"\S")

    def _route(self, scene: Scene, world: World) -> CommandPlan:
        hand, item = giving_hand(scene.robot.holding, self.hand, "put inside", "releases")
        here = spot_name(scene.robot.place, scene.robot.at)
        resolution = _reached_for(self.target, scene, world, here)
        reachable = world.topology(scene).within_arms_reach(here, resolution.ids)
        if not reachable:
            return CommandPlan(
                hops=((here, 0.0, scene.robot.facing),),
                outcome="out_of_reach",
                resolution=resolution,
                seconds=0,
            )
        _, target, at = reachable[0]
        destination = scene.things.get(target)
        interior = world.thing_kinds[destination.kind].container if destination else None
        usable = destination is not None and destination.place is not None and interior is not None
        fits = usable and interior.fits(world.thing_kinds[scene.things[item].kind])
        occupied = any(t.inside == target for t in scene.things.values())
        outcome = (
            "success" if fits and not occupied else "no_room" if usable and occupied else "failed"
        )
        return CommandPlan(
            hops=((here, 0.0, facing_toward(world.places, here, at[:2])),),
            outcome=outcome,
            resolution=resolution,
            seconds=0 if outcome == "no_room" else PLACE_SECONDS,
            inserts=(hand, item, target, destination.place, destination.at)
            if outcome == "success"
            else None,
            attempt_target=target,
        )

    def collision(self, topology: Topology, running: RunningCommand) -> str | None:
        if running.inserts is None:
            return None
        _hand, item, target, room, anchor = running.inserts
        scene = topology.scene
        parent = scene.things[target]
        if (parent.place, parent.at) != (room, anchor):
            return "container moved before insertion completed"
        if any(t.inside == target and name != item for name, t in scene.things.items()):
            return "container filled before insertion completed"
        return None

    def finish(self, scene: Scene, running: RunningCommand) -> tuple[Scene, str]:
        if running.inserts is None:
            return scene, running.outcome
        hand, item, target, room, anchor = running.inserts
        if scene.things[item].inside == target and scene.robot.holding.get(hand) != item:
            return scene, "success"
        if scene.robot.holding.get(hand) != item:
            raise RuntimeError("insertion lost its held item")
        parent = scene.things[target]
        if (parent.place, parent.at) != (room, anchor) or any(
            t.inside == target for t in scene.things.values()
        ):
            raise RuntimeError("insertion destination changed without ending the command")
        return scene.model_copy(
            update={
                "things": {
                    **scene.things,
                    item: scene.things[item].model_copy(update={"inside": target}),
                },
                "robot": scene.robot.model_copy(
                    update={"holding": {h: n for h, n in scene.robot.holding.items() if h != hand}}
                ),
            }
        ), "success"


COMMANDS: dict[str, type[Command]] = {
    "pickup": Pickup,
    "place": Place,
    "handover": Handover,
    "receive": Receive,
    "put_inside": PutInside,
}
