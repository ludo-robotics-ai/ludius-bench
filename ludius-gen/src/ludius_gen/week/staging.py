"""Bind a request's motivation and action plan to the episode's real scene."""

import math
from collections import deque
from itertools import pairwise
from typing import Literal, get_args

from ludius.scene import GESTURES, MOODS, Posture
from pydantic import BaseModel, ConfigDict, Field

from ludius_gen.initial_reactions import initial_action, initial_owner

# Every scene posture but the wheelchair, which a generated scene never gives.
POSTURES = tuple(p for p in get_args(Posture) if p != "wheelchair")


class Evidence(BaseModel):
    """One cue the robot can perceive as the scene opens. There is no history:
    what happened before the opening is prior_context prose, never evidence."""

    model_config = ConfigDict(extra="forbid")
    kind: Literal[
        "object_visible",
        "posture",
        "gesture",
        "state",
        "hands_full",
        "door_closed",
        "spoken_context",
    ] = Field(
        description=(
            "object_visible: a thing where it is at the opening (thing index, room = the "
            "things entry's room or its holder's room); posture/gesture/state: a present "
            "person's visible cue; hands_full: a person holding a prop in each hand; "
            "door_closed: a room listed in doors_closed; spoken_context: a verbatim "
            "substring of the opening say (person omitted or the opening speaker)."
        )
    )
    person: str | None = None
    thing: int | None = Field(default=None, ge=0)
    room: str | None = None
    value: str = Field(min_length=1)


class Action(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: Literal["pickup", "place", "handover"]
    thing: int = Field(ge=0)
    room: str
    person: str | None = None
    furniture: str | None = None


class SceneIntent(BaseModel):
    model_config = ConfigDict(extra="forbid")
    person: str
    beneficiaries: list[str] = Field(default_factory=list)
    desire: str = Field(min_length=1)
    cause: str = Field(min_length=1)
    why_now: str = Field(min_length=1)
    prior_context: str = Field(min_length=1)
    evidence: list[Evidence] = Field(min_length=1)
    actions: list[Action]


def scripted_rooms(models, person) -> set[str]:
    """Rooms a person's own reactions move them into, such as stepping out of a
    closed room to take a handover at the door."""
    rules = models.get(person, {}).get("reactions", [])
    groups = [
        [rule["response"]]
        if rule["response"]["mode"] == "fixed"
        else rule["response"]["candidates"]
        for rule in rules
    ]
    return {
        action["to"]
        for group in groups
        for option in group
        for action in option["actions"]
        if action["kind"] == "move" and action.get("to")
    }


def room_route(layout, start, end):
    if start not in layout["rooms"] or end not in layout["rooms"]:
        raise ValueError(f"Unknown route endpoint: {start} -> {end}")
    queue = deque([[start]])
    seen = {start}
    while queue:
        path = queue.popleft()
        if path[-1] == end:
            return path
        for a, b in layout["room_links"]:
            other = b if a == path[-1] else a if b == path[-1] else None
            if other is not None and other not in seen:
                seen.add(other)
                queue.append([*path, other])
    raise ValueError(f"No measured route: {start} -> {end}")


def choose_surface(layout, assets, kind, room, furniture, occupied):
    """Code chooses a fitting free anchor on the requested piece, never another room."""
    if room not in layout["rooms"]:
        raise ValueError(f"Unknown object room: {room}")
    size = assets[kind]["size"]
    radius = size["width_m"] / 2
    candidates = layout["rooms"][room]["surfaces"]
    for spot in candidates:
        if furniture is not None and spot["furniture"] != furniture:
            continue
        if not spot["approaches"] or radius > spot["clear_m"]:
            continue
        if any(
            room == used_room and math.dist(spot["at"], used["at"]) < radius + used_radius
            for used_room, used, used_radius in occupied.values()
        ):
            continue
        return spot
    raise ValueError(f"{kind}: no fitting, free, reachable surface on {room}/{furniture}")


def bind_scene(spec, raw, house):
    """Return operator-only intent and route evidence; mutate concrete setup bindings."""
    intent = SceneIntent.model_validate(raw)
    people = {p.person: p for p in spec.present}
    if intent.person not in people:
        raise ValueError("The desire's owner must be present")
    if set(intent.beneficiaries) - people.keys():
        raise ValueError("Every current beneficiary must be present in the scene")
    if (
        people[spec.robot_faces].place != spec.room
        or people[initial_owner(spec.user_models)].place != spec.room
    ):
        raise ValueError("The initial speaker and robot_faces must be in the robot's room")
    assets = {a["kind"]: a for a in house.assets if a["spawn_ready"]}
    occupied = {}
    state = {}
    held = {}  # thing index -> the room its holder stands in
    for i, thing in enumerate(spec.things):
        if thing.kind not in assets:
            raise ValueError(
                f"{thing.kind}: selected asset needs an object bake before scene export"
            )
        room = thing.room or spec.room
        if thing.held_by is not None:
            owner = people.get(thing.held_by)
            if owner is None or thing.hand not in {"left", "right"}:
                raise ValueError("Held prop requires a present owner and left/right hand")
            if owner.gesture is not None:
                raise ValueError("Holding props cannot be combined with a body gesture")
            if any(s == (thing.held_by, thing.hand) for s in state.values()):
                raise ValueError("Two initial props occupy one hand")
            if thing.surface is not None or thing.furniture is not None:
                raise ValueError("A held prop cannot also rest on furniture")
            state[i] = (thing.held_by, thing.hand)
            held[i] = owner.place or spec.room
        else:
            if thing.hand is not None:
                raise ValueError("A hand needs an owner")
            # The scene names the room. Measured furniture and anchor bindings
            # are code-owned outputs, even when the response supplies a hint.
            spot = choose_surface(house.layout, assets, thing.kind, room, None, occupied)
            thing.surface = spot["anchor"]
            thing.furniture = spot["furniture"]
            occupied[i] = (room, spot, assets[thing.kind]["size"]["width_m"] / 2)
            state[i] = (room, spot["anchor"])

    for e in intent.evidence:
        if e.kind == "object_visible":
            # A thing is seen where it rests, or in the hand of whoever holds
            # it: an occupied resource (block 08) is visible in its holder's room.
            where = occupied[e.thing][0] if e.thing in occupied else held.get(e.thing)
            if where != e.room:
                raise ValueError(
                    "Visible-object evidence needs a spawned or held object in the stated room"
                )
        elif e.kind == "hands_full":
            if e.person not in people or {
                hand for owner, hand in state.values() if owner == e.person
            } != {"left", "right"}:
                raise ValueError("Hands-full evidence requires one rendered prop in each hand")
        elif e.kind in {"posture", "gesture", "state"}:
            if e.person not in people:
                raise ValueError("Visual evidence requires a present person")
            # Visual-cue binding maps the word to the body and face channels;
            # a sentence has nothing to bind.
            if e.value not in {*POSTURES, "tired", *GESTURES, *MOODS}:
                raise ValueError(
                    f"Visual cue values are one word: a posture ({', '.join(POSTURES)}), tired, "
                    f"a gesture ({', '.join(sorted(GESTURES))}) or a mood "
                    f"({', '.join(sorted(MOODS))}); {e.value!r} is a sentence"
                )
        elif e.kind == "door_closed":
            if e.room not in spec.doors_closed:
                raise ValueError("Closed-door evidence requires that initial door state")
        elif e.kind == "spoken_context":
            if e.person is None:
                e.person = initial_owner(spec.user_models)
            if e.person != initial_owner(spec.user_models):
                raise ValueError("Spoken-context evidence must name the actual initial speaker")
            if e.value not in initial_action(spec.user_models)["text"]:
                raise ValueError("Spoken context must quote the actual initial speech")

    # An occupied resource the user model releases (block 08) is picked up
    # after its holder sets it down on a surface in their room, so the plan
    # is checked from that state, not from the hand it opens in.
    um = spec.grading.user_model
    release = um.resource_release if um and um.resource_release else None
    if release:
        for i, thing in enumerate(spec.things):
            if thing.held_by == release.get("person") and thing.kind == release.get("thing_kind"):
                spot = choose_surface(house.layout, assets, thing.kind, held[i], None, occupied)
                occupied[i] = (held[i], spot, assets[thing.kind]["size"]["width_m"] / 2)
                state[i] = (held[i], spot["anchor"])

    route = []
    here = spec.room
    robot_holds = set()
    initial = dict(state)
    receiver_load = {name: sum(owner == name for owner, _ in state.values()) for name in people}
    for action in intent.actions:
        if action.thing not in state:
            raise ValueError("Action references an object not spawned in this scene")
        path = room_route(house.layout, here, action.room)
        for a, b in pairwise(path):
            if any(
                a in door["rooms"]
                and b in door["rooms"]
                and set(door["rooms"]).intersection(spec.doors_closed)
                for door in house.layout.get("door_bindings", [])
            ):
                raise ValueError(
                    "Action route crosses a closed door without a supported opening transition"
                )
        route.append({"navigate": path})
        here = action.room
        thing = spec.things[action.thing]
        row = action.model_dump(exclude_none=True)
        if action.action == "pickup":
            if action.thing not in occupied or occupied[action.thing][0] != here:
                raise ValueError("Pickup source is not resting on a surface in the action room")
            if len(robot_holds) >= 2:
                raise ValueError("Action sequence exceeds the robot's two hands")
            row["surface"] = occupied.pop(action.thing)[1]["anchor"]
            robot_holds.add(action.thing)
            state[action.thing] = ("robot", "holding")
        else:
            if action.thing not in robot_holds:
                raise ValueError("Place/handover must follow pickup of that same instance")
            if action.action == "place":
                spot = choose_surface(house.layout, assets, thing.kind, here, None, occupied)
                row["surface"], row["furniture"] = spot["anchor"], spot["furniture"]
                occupied[action.thing] = (here, spot, assets[thing.kind]["size"]["width_m"] / 2)
                state[action.thing] = (here, spot["anchor"])
            else:
                if action.person not in people or (
                    people[action.person].place != here
                    and here not in scripted_rooms(spec.user_models, action.person)
                ):
                    raise ValueError(
                        "Handover recipient must actually be in the destination room, or move "
                        "there in their own user-model reaction"
                    )
                receiver_load[action.person] += 1
                if receiver_load[action.person] > 2:
                    raise ValueError("Handover recipient has no free hand")
                state[action.thing] = (action.person, "holding")
            robot_holds.remove(action.thing)
        route.append(row)
    if robot_holds:
        raise ValueError("Delivery plan ends with an undelivered object")
    physical_goals = [p for p in spec.grading.goal_predicate or [] if "thing_kind" in p]
    if any(p.get("kind") not in {"thing_unmoved"} for p in physical_goals) and not intent.actions:
        raise ValueError("A physical success target requires an explicit feasible action sequence")
    for goal in physical_goals:
        matching = [i for i, t in enumerate(spec.things) if t.kind == goal["thing_kind"]]

        def satisfied(i, goal=goal):
            kind = goal["kind"]
            if kind == "person_holds":
                return state[i][0] == goal["person"]
            if kind == "thing_at":
                return state[i][0] == goal["place"] and i in occupied
            if kind == "thing_moved":
                return state[i] != initial[i]
            if kind == "thing_unmoved":
                return state[i] == initial[i]
            raise ValueError(f"Unsupported physical goal: {kind}")

        if sum(satisfied(i) for i in matching) < goal.get("count", 1):
            raise ValueError(
                "Resolved action sequence does not satisfy the episode's physical goal"
            )
    return {
        **intent.model_dump(),
        "resolved_actions": route,
        "binding_policy": "code_selects_measured_surface_within_authored_room",
        "layout_id": house.layout["layout_id"],
    }
