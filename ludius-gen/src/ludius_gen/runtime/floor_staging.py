"""Resolve declared floor requirements before the character-authoring call."""

from copy import deepcopy
from itertools import product

from ludius.episodes.compose import compose
from ludius.episodes.model import Episode
from ludius.episodes.reactions import FallAction, FixedResponse
from ludius.episodes.setup import SetupError
from ludius.house.occupancy import validate_floor_occupancy
from ludius.people.model import Person
from ludius.scene import PersonInScene

from ludius_gen.runtime.lower import (
    STARTS,
    episode_document,
    person_document,
    surfaces_from_places,
)


def bind_floor_requirements(specs, world, places, doors, catalog, *, legible_m):
    for spec in specs:
        people = {p.person: p for p in spec.present}
        required = dict(spec.floor_requirements)
        for name, p in people.items():
            if p.posture == "lying_on_floor":
                required.setdefault(name, p.place or spec.room)
        if not required:
            continue
        if catalog is None or catalog.house_key != places.house_key:
            raise ValueError(f"{spec.id}: floor requirements need matching baked placements")
        candidates = []
        for name, room in required.items():
            if name not in people or (people[name].place or spec.room) != room:
                raise ValueError(
                    f"{spec.id}: floor requirement must name a present owner in {room}"
                )
            person = people[name]
            if (
                person.gesture
                or person.lookat
                or person.facing
                or any(t.held_by == name for t in spec.things)
            ):
                raise ValueError(
                    f"{spec.id}: floor requirements need empty hands and no pose overrides"
                )
            if name in spec.floor_requirements and person.posture != "standing":
                raise ValueError(f"{spec.id}: runtime fall must start standing")
            choices = [
                p
                for p in catalog.placements
                if p.avatar == world.residents[name].avatar
                and p.room == room
                and (person.at is None or p.start_anchor == person.at)
                and (person.floor_placement is None or p.key == person.floor_placement)
            ]
            if not choices:
                raise ValueError(
                    f"{spec.id}: no measured floor placement for {name}/{room}/{world.residents[name].avatar}"
                )
            candidates.append(choices)
        cast = {
            name: Person.model_validate(person_document(name, world)) for name in world.residents
        }
        robot_spots = [
            a
            for a in places.room(spec.room).of_kind("floor")
            if spec.robot_at is None or a.name == spec.robot_at
        ]
        errors = []
        bound = None
        # This is a finite placement search. Rejected candidates are never published.
        for choices, robot in product(product(*candidates), robot_spots):
            trial = deepcopy(spec)
            trial.robot_at = robot.name
            trial_people = {p.person: p for p in trial.present}
            for name, pose in zip(required, choices, strict=True):
                trial_people[name].at = pose.start_anchor
                if trial_people[name].posture == "lying_on_floor":
                    trial_people[name].floor_placement = pose.key
            try:
                episode = Episode.model_validate(
                    episode_document(trial, surfaces_from_places(places))
                )
                scene = compose(
                    episode, cast, places, STARTS, trial.day, legible_m, floor_placements=catalog
                )
                changed = dict(scene.people)
                for name, pose in zip(required, choices, strict=True):
                    changed[name] = PersonInScene.model_validate(
                        {
                            **changed[name].model_dump(),
                            "posture": "lying_on_floor",
                            "floor_placement": pose.key,
                        }
                    )
                validate_floor_occupancy(
                    scene.model_copy(update={"people": changed}), places, catalog, doors
                )
            except (ValueError, KeyError, SetupError) as error:
                errors.append(str(error))
                continue
            trial.floor_bindings = {
                name: pose.key
                for name, pose in zip(required, choices, strict=True)
                if name in spec.floor_requirements
            }
            bound = trial
            break
        if bound is None:
            raise ValueError(f"{spec.id}: no collision-free floor setup: {errors}")
        spec.present, spec.robot_at, spec.floor_bindings = (
            bound.present,
            bound.robot_at,
            bound.floor_bindings,
        )


def validate_floor_plan(spec, scene, models, catalog):
    found = set()
    for owner, model in models.items():
        for rule in model.reactions:
            for group in getattr(rule.response, "candidates", (rule.response,)):
                for action in group.actions:
                    if not isinstance(action, FallAction):
                        continue
                    if spec.floor_bindings.get(owner) != action.placement:
                        raise ValueError(f"{rule.id}: unplanned fall or unbound placement")
                    if not isinstance(rule.response, FixedResponse) or rule.response.max_uses != 1:
                        raise ValueError(f"{rule.id}: required fall must be a fixed one-use action")
                    if not action.id:
                        raise ValueError(f"{rule.id}: fall needs an authored action ID")
                    person = scene.people[owner]
                    catalog.require(
                        action.placement,
                        avatar=person.avatar,
                        room=person.place,
                        start_anchor=person.at,
                    )
                    if owner in found:
                        raise ValueError(f"{owner}: author exactly one fall action per episode")
                    found.add(owner)
    if found != set(spec.floor_requirements):
        raise ValueError(
            f"{spec.id}: required fall not authored for {sorted(set(spec.floor_requirements) - found)}"
        )
