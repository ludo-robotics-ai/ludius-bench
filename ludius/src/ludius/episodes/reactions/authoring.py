"""The checks that refuse a reaction the simulator could not run in the scene
it is written for: the people, places, things and floor placements it
names, and the posture, hands and whereabouts each action in a sequence
needs, read off the actions before it."""

from __future__ import annotations

from ludius.episodes.reactions.model import (
    LYING_REFUSED,
    OUTSIDE_REFUSED,
    ArriveAction,
    DisplacedCount,
    FallAction,
    GestureAction,
    Holding,
    KnockFinished,
    LeaveAction,
    LookAction,
    MoveAction,
    Moved,
    OpenDoorAction,
    PickUpAction,
    PutDownAction,
    Reaction,
    ReceivedObject,
    RestsOn,
    RingDoorbellAction,
    RobotInRoomCondition,
    SpeechFinished,
    SpeechProgress,
    SpeechStarted,
    StandAction,
    UserModel,
    action_groups,
    named_characters,
)
from ludius.scene.vocabulary import occupied_hands
from ludius.spots import ENTRANCE


def _check_facing(rule_id: str, facing: str | None, owner: str, people) -> None:
    if facing is None or facing in ("robot", "away"):
        return
    if facing == owner or facing not in people:
        raise ValueError(
            f"{rule_id}: facing {facing!r} is not the robot, 'away', or another person in the scene"
        )


_UNREAD = object()
# A value no authoring fact pins down: the run time picks it from the scene, or
# a sibling reaction may already have moved it. Either way nothing is checked
# against it.
_UNKNOWN = object()

# What moves each tracked state, and what reads it. The readers are every
# action whose authoring check looks at the value, which is what makes the read
# lazy. A gesture reads both and writes neither: it needs a standing body and
# two free hands. A fall reads both and writes posture: the run time takes one
# only from a standing body with empty hands.
_POSTURE_WRITERS = MoveAction | StandAction | ArriveAction | LeaveAction | FallAction
_POSTURE_READERS = (
    StandAction
    | GestureAction
    | PutDownAction
    | PickUpAction
    | LookAction
    | LeaveAction
    | MoveAction
    | FallAction
)
_HAND_WRITERS = PickUpAction | PutDownAction
_HAND_READERS = PickUpAction | PutDownAction | GestureAction | FallAction
# Where the owner stands, in three nested widths. Only `arrive` and `leave`
# cross the front door. A stepping `put_down` or `pick_up` lands on the nearest
# free floor anchor that reaches the target, in whatever room that is, so both
# move the room as well as the anchor; `stand` takes a new anchor in the room
# it already occupies. A `fall` keeps place and anchor and so writes none of
# the three.
_IN_HOUSE_WRITERS = ArriveAction | LeaveAction
_ROOM_WRITERS = _IN_HOUSE_WRITERS | MoveAction | PickUpAction | PutDownAction
_ANCHOR_WRITERS = _ROOM_WRITERS | StandAction


def _action_sequence_states(actions, person, seeds, received=False):
    """Yield (action, state) for a sequence, where posture, hand count and
    place reflect earlier actions in the same sequence, not just the composed
    setup. `seeds` says, per state, whether the setup still describes it or
    whether a sibling reaction of the same owner may have moved it first.
    `received` is a sequence that answers `character_received_object`: it
    starts with one hand more full than the setup, the one the robot filled.

    `posture_changed` and `hands_changed` carry the posture and hand seeds out
    to the caller, because `put_down` has to tell a hand this sequence filled
    from one the setup did. In-house, room and anchor have no such reader, so
    an unusable seed is folded straight into `_UNKNOWN`: every write to them
    either names the value or says the run time picks it.

    Posture and hand count are read from `person` lazily, on the first action
    that needs them, so a sequence with no posture/hand action never touches
    those fields on a caller's stand-in that does not carry them. Place is read
    up front instead, because folding the seed in is what removes its second
    unknown, and every person the scene composes carries a place."""
    posture = hands = _UNREAD
    posture_changed = hands_changed = False
    both = False
    in_house = person.place is not None if seeds["in_house"] else _UNKNOWN
    room = person.place if seeds["room"] else _UNKNOWN
    anchor = person.at if seeds["anchor"] else _UNKNOWN
    for action in actions:
        if isinstance(action, _POSTURE_READERS) and posture is _UNREAD:
            posture = person.posture
        if isinstance(action, _HAND_READERS) and hands is _UNREAD:
            hands = len(occupied_hands(person.holding)) + received
            both = "both" in person.holding
        yield (
            action,
            {
                "posture": posture,
                "posture_changed": posture_changed,
                "hands": hands,
                "hands_changed": hands_changed,
                "both": both,
                "in_house": in_house,
                "room": room,
                "anchor": anchor,
            },
        )
        # `fall` first, so the branch below reads as every other posture
        # writer: a writer added to `_POSTURE_WRITERS` later lands there
        # without the two lists having to be kept in step by hand.
        if isinstance(action, FallAction):
            posture = "lying_on_floor"
            posture_changed = True
        elif isinstance(action, _POSTURE_WRITERS):
            # A wheelchair goes with its user; everyone else is on their feet.
            posture = "wheelchair" if person.posture == "wheelchair" else "standing"
            posture_changed = True
        if isinstance(action, PickUpAction):
            hands += 1
            hands_changed = True
        elif isinstance(action, PutDownAction):
            hands -= 2 if both else 1
            both = False
            hands_changed = True
        if isinstance(action, ArriveAction):
            in_house, room, anchor = True, ENTRANCE, _UNKNOWN
        elif isinstance(action, LeaveAction):
            in_house, room, anchor = False, None, None
        elif isinstance(action, MoveAction):
            room = action.to if action.to is not None else _UNKNOWN
            anchor = _UNKNOWN
        elif isinstance(action, PickUpAction | PutDownAction):
            room = anchor = _UNKNOWN
        elif isinstance(action, StandAction):
            anchor = _UNKNOWN


def _moved_by_another_reaction(model: UserModel, rule: Reaction, writers) -> bool:
    """Whether any reaction of this owner other than `rule` runs an action of
    `writers`.

    Reactions fire on events in an order authoring cannot know, so a check
    seeded from the composed setup is only sound when nothing else moves that
    state. When something does, the seed is dropped and only the within-
    sequence facts are checked: inside one response the order IS known.
    """
    for other in model.reactions:
        if other.id == rule.id:
            continue
        for response in action_groups(other.response):
            if any(isinstance(action, writers) for action in response.actions):
                return True
    return False


def _check_fall_placement(rule_id, action, state, avatar, floor_placements) -> None:
    """Check a fall's measured key against where the sequence puts the owner.

    The key is bound to one avatar, room and start anchor. The avatar never
    moves, so it is always checked. The room and the anchor are checked only
    where the sequence still knows them: `move near:`, `arrive` and a stepping
    `pick_up` all choose their anchor from the scene when the action fires, so
    authoring cannot resolve it, and refusing on that ground would refuse falls
    that land exactly where the catalogue measured them.
    """
    placement = floor_placements.get(action.placement)
    if placement.avatar != avatar:
        raise ValueError(
            f"{rule_id}: fall placement {action.placement!r} was measured for "
            f"{placement.avatar!r}, not {avatar!r}"
        )
    if state["in_house"] is False:
        raise ValueError(f"{rule_id}: fall requires an owner in the house")
    room, anchor = state["room"], state["anchor"]
    if room is not _UNKNOWN and placement.room != room:
        raise ValueError(f"{rule_id}: fall placement {action.placement!r} is not in {room!r}")
    if anchor is not _UNKNOWN and placement.start_anchor != anchor:
        raise ValueError(
            f"{rule_id}: fall placement {action.placement!r} needs start anchor "
            f"{placement.start_anchor!r}, not {anchor!r}"
        )


def validate_references(models, people, places, things, floor_placements=None) -> None:
    if set(models) - set(people):
        raise ValueError("user model owner must be a character in the scene")
    missing = named_characters(models) - set(people)
    if missing:
        raise ValueError(f"reactions name characters not in scene: {sorted(missing)}")
    kinds = {thing.kind for thing in things.values()}
    for owner, model in models.items():
        for rule in model.reactions:
            if isinstance(rule.on, KnockFinished):
                places.room(rule.on.room_id)
            if (
                isinstance(rule.on, SpeechFinished | SpeechStarted | SpeechProgress)
                and rule.on.speaker == rule.on.heard_by
            ):
                raise ValueError(f"{rule.id}: speaker and listener must differ")
            if (
                isinstance(rule.on, SpeechFinished | SpeechStarted | SpeechProgress)
                and rule.on.heard_by != owner
            ):
                raise ValueError(f"{rule.id}: heard_by must be owning character {owner}")
            if isinstance(rule.on, ReceivedObject) and rule.on.character != owner:
                raise ValueError(f"{rule.id}: receipt must name owning character {owner}")
            for piece in (rule.on, *rule.conditions):
                if isinstance(piece, RobotInRoomCondition):
                    places.room(piece.room_id)
                if isinstance(piece, RestsOn):
                    for at in piece.at:
                        places.room(piece.place).anchor(at)
                if (
                    isinstance(piece, ReceivedObject | Moved | Holding | DisplacedCount | RestsOn)
                    and piece.thing_kind not in kinds
                ):
                    raise ValueError(f"{rule.id}: {piece.thing_kind!r} has no thing put out")
                if (
                    isinstance(piece, Holding)
                    and piece.actor != "robot"
                    and piece.actor not in people
                ):
                    raise ValueError(f"{rule.id}: unknown holding actor {piece.actor!r}")
            # Whether each tracked state is still worth reading from the setup
            # for this reaction, or whether a sibling reaction may have moved
            # it before this one fires.
            posture_seeded = not _moved_by_another_reaction(model, rule, _POSTURE_WRITERS)
            hands_seeded = not _moved_by_another_reaction(model, rule, _HAND_WRITERS)
            seeds = {
                "in_house": not _moved_by_another_reaction(model, rule, _IN_HOUSE_WRITERS),
                "room": not _moved_by_another_reaction(model, rule, _ROOM_WRITERS),
                "anchor": not _moved_by_another_reaction(model, rule, _ANCHOR_WRITERS),
            }
            for response in action_groups(rule.response):
                for action, state in _action_sequence_states(
                    response.actions,
                    people[owner],
                    seeds,
                    received=isinstance(rule.on, ReceivedObject),
                ):
                    posture = state["posture"]
                    posture_known = state["posture_changed"] or posture_seeded
                    hands_known = state["hands_changed"] or hands_seeded
                    if isinstance(action, FallAction):
                        if floor_placements is None:
                            raise ValueError(f"{rule.id}: fall requires baked floor placements")
                        if posture_known and posture != "standing":
                            raise ValueError(f"{rule.id}: fall requires a standing owner")
                        if hands_known and state["hands"] > 0:
                            raise ValueError(f"{rule.id}: fall requires empty hands")
                        _check_fall_placement(
                            rule.id, action, state, people[owner].avatar, floor_placements
                        )
                    if isinstance(action, OpenDoorAction):
                        places.room(action.room_id)
                    if isinstance(action, RingDoorbellAction) and state["in_house"] is True:
                        raise ValueError(f"{rule.id}: ring_doorbell owner must be out of the house")
                    if isinstance(action, ArriveAction) and state["in_house"] is True:
                        raise ValueError(f"{rule.id}: arrive owner must be out of the house")
                    # `leave` writes posture "standing", so the posture check
                    # alone would pass `[leave, gesture]`, `[leave, move]` and
                    # the rest to a mid-episode `action_failed`.
                    if isinstance(action, OUTSIDE_REFUSED) and state["in_house"] is False:
                        raise ValueError(f"{rule.id}: {action.kind} requires an owner in the house")
                    if isinstance(action, MoveAction):
                        if action.to is not None:
                            places.room(action.to)
                        _check_facing(rule.id, action.facing, owner, people)
                    if isinstance(action, ArriveAction):
                        entrance = places.room(ENTRANCE)
                        if action.at is not None and entrance.anchor(action.at).kind != "floor":
                            raise ValueError(
                                f"{rule.id}: arrive at entrance/{action.at}, which is not a floor spot"
                            )
                        _check_facing(rule.id, action.facing, owner, people)
                    if posture_known and isinstance(action, StandAction) and posture != "sitting":
                        raise ValueError(f"{rule.id}: stand requires a sitting owner")
                    if (
                        posture_known
                        and isinstance(action, GestureAction)
                        and posture != "standing"
                    ):
                        raise ValueError(f"{rule.id}: gesture requires a standing owner")
                    if (
                        hands_known
                        and isinstance(action, GestureAction)
                        and action.gesture != "none"
                        and state["hands"] > 0
                    ):
                        raise ValueError(f"{rule.id}: gesture requires free hands")
                    # A lying character reaches nothing: the engine refuses
                    # `pick_up` outright, and lying leaves no hand to give.
                    # `look` joins them because the engine refuses a gaze from
                    # the floor. `leave` and `move` join them because they
                    # stand the owner up, which only `stand` may do, and only
                    # from sitting.
                    if (
                        posture_known
                        and isinstance(action, LYING_REFUSED)
                        and posture == "lying_on_floor"
                    ):
                        raise ValueError(
                            f"{rule.id}: {action.kind} requires a standing or sitting owner"
                        )
                    if hands_known and isinstance(action, PutDownAction):
                        hands = state["hands"]
                        if hands < 1:
                            raise ValueError(f"{rule.id}: put_down requires something in hand")
                        if action.hand is None and hands > 1 and not state["both"]:
                            raise ValueError(
                                f"{rule.id}: put_down must name the hand when both hold something"
                            )
                        if (
                            action.hand is not None
                            and not state["hands_changed"]
                            and not isinstance(rule.on, ReceivedObject)
                            and action.hand not in people[owner].holding
                        ):
                            raise ValueError(f"{rule.id}: the {action.hand} hand is empty")
                    if hands_known and isinstance(action, PickUpAction) and state["hands"] >= 2:
                        raise ValueError(f"{rule.id}: pick_up requires a free hand")
