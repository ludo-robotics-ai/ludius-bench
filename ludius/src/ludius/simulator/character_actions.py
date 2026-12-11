"""Every character action: how the engine runs one (`start`, `finish`) and
what it does to the scene (`apply`).

`start` runs the action a reaction's sequence is on, through the engine's
`EngineView`; `finish` ends one that takes time. A line is speech, a fall and a
ring are triggers the robot may sense, and opening a door takes a second. The
rest are `apply`'s, which the engine records and commits.

`apply` is pure: an action, the actor's name, the scene and the world go in;
the scene after and the effect (every changed field, from and to) come out.
Every action lands in one step: the house's walk graph is the robot's concern,
not a person's, so "free" means nobody stands there and no fallen body blocks
it, never "reachable on foot". A `move` alone takes time: `start` applies it as
the walk starts, then holds the person's sequence, and their hearing, for the
walk's length. Nothing here has a soft outcome — an action that cannot happen
is an authoring mistake, and raises.
"""

from __future__ import annotations

import math
from datetime import timedelta

from ludius.episodes.reactions import (
    CHARACTER_ACTIONS,
    ArriveAction,
    FallAction,
    GestureAction,
    LeaveAction,
    LookAction,
    MoveAction,
    OpenDoorAction,
    PickUpAction,
    PutDownAction,
    RingDoorbellAction,
    SayAction,
    StandAction,
)
from ludius.house import (
    DOOR_REACH_M,
    ENTRANCE,
    split_spot,
    spot_name,
)
from ludius.house.occupancy import actor_geometry, validate_door_motion, validate_floor_occupancy
from ludius.scene import PersonInScene, Scene
from ludius.scene.vocabulary import HANDS, occupied_hands
from ludius.simulator.commands import giving_hand, surface_spots
from ludius.simulator.commands.walk import SPEED_M_S as WALK_SPEED_M_S
from ludius.simulator.events import Trigger
from ludius.simulator.locate import Located
from ludius.simulator.log import changes
from ludius.simulator.world import World

Point = tuple[float, float, float]


def start(sequence, engine, stimuli: list[dict]) -> Trigger | None:
    """Run the action `sequence` is on. Returns the trigger the robot senses,
    if any; a stimulus it raises for the characters goes on `stimuli`.
    `engine` is the engine's `EngineView`."""
    action = sequence.actions[sequence.index]
    if isinstance(action, SayAction):
        engine.start_speech(
            sequence.character,
            action.text,
            action.emotion,
            sequence.action_id,
            sequence,
            action.id,
        )
        return None
    if isinstance(action, FallAction):
        return _fall(sequence, action, engine)
    if isinstance(action, RingDoorbellAction):
        # Audible through the whole house, so no sight or hearing check —
        # only that the ringer is at the front door rather than behind it.
        # Authoring checks this too, but drops the check whenever a sibling
        # reaction may cross the front door first, so this is the layer
        # that holds for every model.
        name = sequence.character
        person = engine.scene.people[name]
        if person.place is not None:
            raise ValueError(
                f"ring_doorbell requires a character out of the house; {name} is in {person.place}"
            )
        engine.reactions.finish_action(sequence)
        event = engine.trigger("doorbell")
        stimuli.append(engine.reactions.stimulus("doorbell_rang", event.event_id))
        return event
    if isinstance(action, OpenDoorAction):
        person = engine.scene.people[sequence.character]
        if person.place is None or person.at is None:
            raise RuntimeError(f"{sequence.character} is not in the house")
        here = spot_name(person.place, person.at)
        world = engine.world
        door = world.doors.resolve(action.room_id, here, world.spots()[here])
        if door.id not in engine.scene.closed_doors:
            raise RuntimeError(f"door {door.id} is already open")
        validate_door_motion(engine.scene, door.id, world.floor_placements)
        sequence.action_state = {
            "door_id": door.id,
            "actor_place": person.place,
            "actor_at": person.at,
        }
        engine.enqueue(
            "action_finish", (sequence, sequence.index), engine.scene.at + timedelta(seconds=1)
        )
        return None
    if isinstance(action, MoveAction):
        # A person walks: the move lands now, so the spot they left is free for the
        # robot at once (theo-week block-08-pair-2-probe: "Go ahead. I'll move over."
        # then 7 s of a blocked doorway). The sequence's next action waits for the
        # walk's length, and until then they hear from where they set off; a spoken
        # reply may run meanwhile (`ReactionRuntime.walking`).
        name = sequence.character
        here = engine.scene.people[name]
        # One resolution for both: a `near` move may reach the matcher, and the
        # walking time must be measured to the spot the person lands on.
        changed, effect = apply(action, name, engine.scene, engine.world)
        there = changed.people[name]
        places = engine.world.places
        # From the anchor the body left, which may be a seat (`move` stands it up).
        walked = math.dist(
            places.room(here.place).anchor(here.at).at[:2],
            places.room(there.place).anchor(there.at).at[:2],
        )
        until = engine.scene.at + timedelta(seconds=walked / WALK_SPEED_M_S)
        engine.hear_from(name, here.place, here.at, until)
        engine.reactions.start_walk(sequence)
        engine.act(sequence, action, changed, effect)
        engine.enqueue("action_finish", (sequence, sequence.index), until)
        return None
    if isinstance(action, CHARACTER_ACTIONS):
        changed, effect = _scripted(sequence, action, engine)
        engine.act(sequence, action, changed, effect)
        engine.reactions.finish_action(sequence)
        engine.commit()
        return None
    raise TypeError(f"unsupported action {action}")


def finish(sequence, index: int, engine) -> None:
    """End the action that took time: a walk arrives, a door opens."""
    reactions = engine.reactions
    if isinstance(sequence.actions[index], MoveAction):
        if reactions.walking.get(sequence.character) is sequence:
            engine.arrived(sequence.character)
            reactions.end_walk(sequence)
            engine.commit()
        return
    if (
        reactions.busy.get(sequence.character) is not sequence
        or sequence.index != index
        or sequence.action_id is None
    ):
        return
    action = sequence.actions[sequence.index]
    if not isinstance(action, OpenDoorAction):
        raise TypeError(f"unsupported action finish {action}")
    state = sequence.action_state
    door_id = state["door_id"]
    scene = engine.scene
    person = scene.people[sequence.character]
    if (person.place, person.at) != (state["actor_place"], state["actor_at"]):
        error = RuntimeError(f"{sequence.character} moved before opening {door_id}")
        reactions.fail_action(sequence, error)
        raise error
    if door_id not in scene.closed_doors:
        error = RuntimeError(f"door {door_id} is already open")
        reactions.fail_action(sequence, error)
        raise error
    try:
        validate_door_motion(scene, door_id, engine.world.floor_placements)
    except ValueError as error:
        reactions.fail_action(sequence, error)
        raise
    closed = tuple(value for value in scene.closed_doors if value != door_id)
    effect = changes({"closed_doors": list(scene.closed_doors)}, {"closed_doors": list(closed)})
    engine.act(sequence, action, scene.model_copy(update={"closed_doors": closed}), effect)
    reactions.finish_action(sequence)


def _fall(sequence, action: FallAction, engine) -> Trigger | None:
    name = sequence.character
    scene, world = engine.scene, engine.world
    person = scene.people[name]
    if person.posture != "standing" or person.holding or name in engine.speech.active:
        raise ValueError("fall requires a standing, empty-handed, non-speaking character")
    fallen = PersonInScene.model_validate(
        {
            **person.model_dump(),
            "posture": "lying_on_floor",
            "floor_placement": action.placement,
            "gesture": None,
            "facing": None,
            "lookat": None,
        }
    )
    changed = scene.model_copy(update={"people": {**scene.people, name: fallen}})
    validate_floor_occupancy(changed, world.places, world.floor_placements, world.doors)
    robot = spot_name(scene.robot.place, scene.robot.at)
    prior = actor_geometry(name, scene, world.places, world.floor_placements)
    observed = world.sees(scene, robot, prior.key) or world.sees(
        changed, robot, action.placement, body=True
    )
    # The fall's own two fields, though it also clears the gaze and gesture.
    fell = {"posture", "floor_placement"}
    effect = {
        "people": {
            name: changes(
                person.model_dump(mode="json", include=fell),
                fallen.model_dump(mode="json", include=fell),
            )
        }
    }
    engine.act(sequence, action, changed, effect)
    engine.reactions.finish_action(sequence)
    engine.commit()
    return engine.trigger("fall") if observed else None


def _scripted(sequence, action, engine) -> tuple[Scene, dict]:
    """Apply a character action, reading a `put_down` against the hands her
    script knows of.

    The engine's collision rule the other way round: a race the author never
    wrote must not end the episode. The robot's `receive` and `handover` change
    her hands at any instant, and authoring walks her script from the setup
    without either. Theo week block-15-trial-2, Emily week tue-1140-scene-04
    and MA ep-8-3 and ex-08-05 had the robot take the thing while she said
    she would set it down; safety week fri-s32b-nadia-white had it put her
    own bottle in her free hand before she set the wrong one down. Each one
    raised out of `giving_hand` and cost the episode.

    So once the robot has taken a thing from her, a `put_down` that finds
    its hand empty rests nothing; and an unnamed `put_down` by somebody
    holding two things rests the one the robot did not hand her. A reaction
    that answers the handover is about the thing received, so that thing
    counts as hers. Any other hand that is empty or not named still raises,
    as an authoring mistake.
    """
    name = sequence.character
    scene = engine.scene
    if isinstance(action, PutDownAction):
        holding = scene.people[name].holding
        emptied = not holding if action.hand is None else action.hand not in holding
        if emptied and engine.robot_took_from(name):
            return scene, {}
        if action.hand is None and len(holding) == 2:
            cause = sequence.cause
            answered = cause["object_id"] if cause["kind"] == "character_received_object" else None
            own = [
                hand
                for hand, thing in holding.items()
                if thing == answered or not engine.robot_handed(name, thing)
            ]
            if len(own) == 1:
                action = action.model_copy(update={"hand": own[0]})
    return apply(action, name, scene, engine.world)


def apply(action, name: str, scene: Scene, world: World) -> tuple[Scene, dict]:
    person = scene.people[name]
    if isinstance(action, MoveAction):
        changed = _move(action, name, person, scene, world)
    elif isinstance(action, LeaveAction):
        changed = _leave(name, person, scene)
    elif isinstance(action, ArriveAction):
        changed = _arrive(action, name, person, scene, world)
    elif isinstance(action, StandAction):
        changed = _stand(name, person, scene, world)
    elif isinstance(action, GestureAction):
        changed = _gesture(action, name, person, scene)
    elif isinstance(action, LookAction):
        changed = _look(action, name, person, scene, world)
    elif isinstance(action, PutDownAction):
        changed = _put_down(action, name, person, scene, world)
    elif isinstance(action, PickUpAction):
        changed = _pick_up(action, name, person, scene, world)
    else:
        raise TypeError(f"unsupported character action {action}")
    return changed, _effect(scene, changed)


def _effect(before: Scene, after: Scene) -> dict:
    """Every changed field of every person and thing, from and to.

    No action here adds or removes a person or a thing — they only move what
    the scene already holds — so the two key sets match and `old[key]` is a
    lookup, not a guess; one that did would raise a `KeyError` here, which is
    the right noise for a scene the engine never expected.
    """
    effect: dict = {}
    for group, old, new in (
        ("people", before.people, after.people),
        ("things", before.things, after.things),
    ):
        for key, item in new.items():
            if diff := changes(old[key].model_dump(mode="json"), item.model_dump(mode="json")):
                effect.setdefault(group, {})[key] = diff
    return effect


def _here(name: str, person: PersonInScene) -> str:
    if person.place is None or person.at is None:
        raise ValueError(f"{name} is not in the house")
    return spot_name(person.place, person.at)


def _position(name: str, person: PersonInScene, world: World) -> Point:
    _here(name, person)
    return world.places.room(person.place).anchor(person.at).at


def _place(person: PersonInScene, **fields) -> PersonInScene:
    return PersonInScene.model_validate({**person.model_dump(), **fields})


def _with_person(scene: Scene, name: str, person: PersonInScene) -> Scene:
    return scene.model_copy(update={"people": {**scene.people, name: person}})


def _nearest(spots: dict[str, Point], to: Point) -> str:
    """The spot closest to `to` on the floor plane, ties on the name."""
    return min(
        spots, key=lambda s: (round(math.hypot(spots[s][0] - to[0], spots[s][1] - to[1]), 6), s)
    )


def _nearest_match(
    sentence: str,
    name: str,
    person: PersonInScene,
    scene: Scene,
    world: World,
    *,
    category=None,
    ids: list[str] | None = None,
) -> tuple[str, Located]:
    """The nearest of what the sentence matches, never the actor, never
    somebody out of the house and never what they carry. Raises when nothing
    matches. Pass `ids` when the caller already resolved the sentence, to skip
    resolving it again.

    A thing in the hands of somebody who has left has no whereabouts at all —
    `leave` keeps `holding`, and `locate` refuses a holder who is out — so it
    is dropped with its holder rather than measured. Dropping it here and not
    at the sort is what keeps a sentence matching both it and something in the
    house from raising on the one that went out the door.
    """
    if ids is None:
        ids = world.resolve(sentence, scene, category=category).ids
    away = {who for who, p in scene.people.items() if p.place is None}
    carried_away = {t for who in away for t in scene.people[who].holding.values()}
    ids = [i for i in sorted(ids) if i != name and i not in away and i not in carried_away]
    if not ids:
        raise KeyError(f"nothing matching {sentence!r} could be found")
    x, y, _z = _position(name, person, world)
    located = {i: world.whereabouts(i, scene) for i in ids}
    chosen = min(
        ids, key=lambda i: (round(math.hypot(located[i].at[0] - x, located[i].at[1] - y), 6), i)
    )
    return chosen, located[chosen]


def _upright(person: PersonInScene) -> str:
    """The posture a body moves in: a wheelchair goes with its user, anyone else stands."""
    return "wheelchair" if person.posture == "wheelchair" else "standing"


def _move(
    action: MoveAction, name: str, person: PersonInScene, scene: Scene, world: World
) -> Scene:
    own = _position(name, person, world)
    # Walking somewhere stands the body up (a wheelchair user stays in the
    # chair) and drops the fallen pose, the same
    # back door out of a fall `_leave` is refused for: getting off the floor is
    # `stand`'s job, and `stand` only takes a sitting body.
    if person.posture == "lying_on_floor":
        raise ValueError(
            f"move requires a standing or sitting character; {name} is {person.posture}"
        )
    if action.to is not None:
        world.places.room(action.to)
        free = world.topology(scene).free_floor(room=action.to, vacating=name)
        if not free:
            raise ValueError(f"{action.to} has no free floor spot for {name}")
        dest = _nearest(free, own)
    else:
        if action.near == "robot":
            target = actor_geometry("robot", scene, world.places, world.floor_placements)
        else:
            _, target = _nearest_match(action.near, name, person, scene, world)
        free = world.topology(scene).free_floor(vacating=name)
        door = next((d for d in world.doors.leaves if d.id == target.key), None)
        if door is not None:
            # Door reach was measured independently of the open furniture card.
            # Stay on the owner's side instead of aiming at the old open leaf: the
            # mover's own room when the door is reached from it, else the rooms the
            # door joins (Margaret/Arthur week v1.1, ep-15-2: Arthur in the living
            # room, heading for the front door in the entrance).
            from_own_room = any(split_spot(s)[0] == person.place for s in door.reachable)
            sides = {person.place} if from_own_room else set(door.rooms)
            seeing = {
                s: at
                for s, at in free.items()
                if split_spot(s)[0] in sides
                and s in door.reachable
                and door.distance(at) <= DOOR_REACH_M
            }
        else:
            nav = world.navigation(scene)
            seeing = {s: at for s, at in free.items() if nav.sees(s, target.key)}
        if not seeing:
            raise ValueError(f"no free floor spot sights or reaches {action.near!r}")
        dest = _nearest(seeing, target.at)
    room, anchor = split_spot(dest)
    return _with_person(
        scene,
        name,
        _place(
            person,
            place=room,
            at=anchor,
            posture=_upright(person),
            floor_placement=None,
            facing=action.facing,
            lookat=None,
            gesture=None,
        ),
    )


def _leave(name: str, person: PersonInScene, scene: Scene) -> Scene:
    _here(name, person)
    # Walking out stands the body up. Getting off the floor is `stand`'s job,
    # and `stand` only takes a sitting body, so without this line `leave` would
    # be the fall recovery the design puts out of scope.
    if person.posture == "lying_on_floor":
        raise ValueError(
            f"leave requires a standing or sitting character; {name} is {person.posture}"
        )
    return _with_person(
        scene,
        name,
        _place(
            person,
            place=None,
            at=None,
            occupation="out",
            posture=_upright(person),
            floor_placement=None,
            facing=None,
            lookat=None,
            gesture=None,
        ),
    )


def _arrive(
    action: ArriveAction, name: str, person: PersonInScene, scene: Scene, world: World
) -> Scene:
    if person.place is not None:
        raise ValueError(f"{name} is already in the house")
    world.places.room(ENTRANCE)
    free = world.topology(scene).free_floor(room=ENTRANCE)
    if action.at is not None:
        if spot_name(ENTRANCE, action.at) not in free:
            raise ValueError(f"entrance/{action.at} is not a free entrance floor spot")
        anchor = action.at
    elif not free:
        raise ValueError("the entrance has no free floor spot")
    else:
        _, anchor = split_spot(min(free))
    return _with_person(
        scene,
        name,
        _place(
            person,
            place=ENTRANCE,
            at=anchor,
            occupation="home",
            posture=_upright(person),
            facing=action.facing,
            lookat=None,
            gesture=None,
        ),
    )


def _stand(name: str, person: PersonInScene, scene: Scene, world: World) -> Scene:
    if person.posture != "sitting":
        raise ValueError(f"stand requires a sitting character; {name} is {person.posture}")
    seat = _position(name, person, world)
    free = world.topology(scene).free_floor(room=person.place)
    if not free:
        raise ValueError(f"{person.place} has no free floor spot for {name} to stand on")
    _, anchor = split_spot(_nearest(free, seat))
    return _with_person(
        scene,
        name,
        _place(person, at=anchor, posture="standing", facing=None, lookat=None, gesture=None),
    )


def _gesture(action: GestureAction, name: str, person: PersonInScene, scene: Scene) -> Scene:
    # A gesture is a thing the house can see, so it needs a body in the house.
    # `_arrive` clears both fields the way `_move`, `_leave` and `_stand` do,
    # but a gesture set on somebody who is out would be invisible until they
    # came back, and then arrive unexplained.
    _here(name, person)
    if person.posture != "standing":
        raise ValueError(f"gesture requires a standing character; {name} is {person.posture}")
    if action.gesture != "none" and person.holding:
        raise ValueError(f"{name} is holding something; a gesture needs free hands")
    gesture = None if action.gesture == "none" else action.gesture
    return _with_person(scene, name, _place(person, gesture=gesture))


def _look(
    action: LookAction, name: str, person: PersonInScene, scene: Scene, world: World
) -> Scene:
    # Eyes need a body in the house, like a gesture: the `robot` and `away`
    # branches never reach `_position`, so without this a person out of the
    # house could set a gaze nothing renders.
    _here(name, person)
    if person.posture == "lying_on_floor":
        raise ValueError(f"{name} is lying on the floor and cannot look")
    if action.at == "robot":
        lookat = "robot"
    elif action.at == "away":
        lookat = None
    else:
        resolution = world.resolve(action.at, scene)
        ids = [i for i in resolution.ids if i in scene.people or i in scene.things]
        if not ids:
            raise KeyError(f"nothing matching {action.at!r} is a person or a thing")
        lookat, _ = _nearest_match(action.at, name, person, scene, world, ids=ids)
    return _with_person(scene, name, _place(person, lookat=lookat))


def _by_distance[Target](
    targets: list[tuple[str, Point, Target]], from_at: Point
) -> list[tuple[str, Point, Target]]:
    """Targets nearest first on the floor plane, ties on the sight key."""
    return sorted(
        targets,
        key=lambda t: (round(math.hypot(t[1][0] - from_at[0], t[1][1] - from_at[1]), 6), t[0]),
    )


# `Target` is what `_approach` carries through untouched: a put_down hands it the
# spot to rest on, a pick_up the thing to lift, and it gives back the one it chose.
def _approach[Target](
    name: str,
    person: PersonInScene,
    scene: Scene,
    world: World,
    targets: list[tuple[str, Point, Target]],
) -> tuple[str | None, Target]:
    """(spot to step onto or None, the first target in reach).

    `targets` are `(sight key, position, payload)` in preference order — both
    callers order them by distance from the actor, so "first in reach" reads
    "nearest in reach". From where the character stands, if a target is in
    reach there; otherwise from the free floor spot nearest to the first
    target some free spot reaches. A seat is not a floor spot, so a seated
    character always stands and steps onto the floor, even with the target an
    arm's length from the seat.

    The reach test runs over every target and every free spot; the topology
    binds the spot table and the scene's navigation once for all of them.
    """
    here = _here(name, person)
    topology = world.topology(scene)
    if here in topology.spots:
        for key, at, payload in targets:
            if topology.reaches(here, at, key):
                return None, payload
    free = topology.free_floor()
    for key, at, payload in targets:
        reaching = topology.reaching(at, key, free)
        if reaching:
            return _nearest(reaching, at), payload
    raise ValueError(f"no free floor spot puts {targets[0][0]} within {name}'s reach")


def _stepped(person: PersonInScene, spot: str | None) -> PersonInScene:
    if spot is None:
        return person
    room, anchor = split_spot(spot)
    return _place(
        person,
        place=room,
        at=anchor,
        posture=_upright(person),
        floor_placement=None,
        facing=None,
        lookat=None,
        gesture=None,
    )


def _put_down(
    action: PutDownAction, name: str, person: PersonInScene, scene: Scene, world: World
) -> Scene:
    # No `lying_on_floor` guard here, unlike `_move`, `_leave`, `_look` and
    # `_pick_up`: it would be dead code. `validate_floor_pose` refuses a lying
    # person with anything in hand, and it runs on every `PersonInScene`, so a
    # lying actor reaching this line has empty hands and `giving_hand` raises
    # first. The asymmetry with `_pick_up` is the point — a lying person has
    # two free hands, so that guard is reachable and load-bearing.
    hand, thing = giving_hand(person.holding, action.hand, "put down", f"{name} puts down")
    own = _position(name, person, world)
    resolution = world.resolve(action.on, scene, category="object")
    if not resolution.ids:
        raise KeyError(f"nothing matching {action.on!r} could be found")
    spots_of = surface_spots(world.places)
    taken = {(t.place, t.at) for t in scene.things.values() if t.place is not None}
    # Nearest free surface spot first, the way `_pick_up` orders the things it
    # could lift and the way `Place._route` scores the surfaces it could use.
    # A sentence matching two pieces of furniture rests the thing on the closer
    # one, not on whichever the matcher's id sorts first.
    targets = _by_distance(
        [
            (spot_name(room, anchor.name), anchor.at, (room, anchor.name))
            for i in sorted(resolution.ids)
            if i in spots_of
            for room, anchor in spots_of[i]
            if (room, anchor.name) not in taken
        ],
        own,
    )
    if not targets:
        raise ValueError(f"nothing matching {action.on!r} has a free surface spot")
    step, (room, anchor) = _approach(name, person, scene, world, targets)
    rested = scene.things[thing].model_copy(update={"place": room, "at": anchor})
    emptied = {h: t for h, t in person.holding.items() if h != hand}
    moved = _place(_stepped(person, step), holding=emptied)
    return scene.model_copy(
        update={"things": {**scene.things, thing: rested}, "people": {**scene.people, name: moved}}
    )


def _pick_up(
    action: PickUpAction, name: str, person: PersonInScene, scene: Scene, world: World
) -> Scene:
    if person.posture == "lying_on_floor":
        raise ValueError(
            f"pick_up requires a standing or sitting character; {name} is {person.posture}"
        )
    free_hand = next((h for h in HANDS if h not in occupied_hands(person.holding)), None)
    if free_hand is None:
        raise ValueError(f"{name} has no free hand")
    own = _position(name, person, world)
    resolution = world.resolve(action.object, scene, category="object")
    held = {t for p in scene.people.values() for t in p.holding.values()}
    held.update(scene.robot.holding.values())
    resting = [
        i
        for i in sorted(resolution.ids)
        if i in scene.things
        and i not in held
        and scene.things[i].inside is None
        and not any(t.inside == i for t in scene.things.values())
    ]
    if not resting:
        raise KeyError(f"nothing matching {action.object!r} is resting anywhere")
    located = {i: world.whereabouts(i, scene) for i in resting}
    targets = _by_distance([(located[i].key, located[i].at, i) for i in resting], own)
    step, thing = _approach(name, person, scene, world, targets)
    lifted = scene.things[thing].model_copy(update={"place": None, "at": None, "yaw": None})
    # A hand that fills drops the gesture: the renderer refuses an arm gesture
    # on a carrying hand, and `_gesture` already refuses the mirror of this.
    # `_stepped` clears it on the stepping side, so this is the branch where
    # the actor stayed put — stated here so both branches agree.
    moved = _place(
        _stepped(person, step), holding={**person.holding, free_hand: thing}, gesture=None
    )
    return scene.model_copy(
        update={"things": {**scene.things, thing: lifted}, "people": {**scene.people, name: moved}}
    )
