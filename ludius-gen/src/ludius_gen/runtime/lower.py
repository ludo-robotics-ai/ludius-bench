"""Lowering the generator's EpisodeSpecs into the simulator's real files.

The output is a scenario directory the loader reads unchanged: `scenario.yaml`,
`people/<name>.yaml`, `episodes/<id>.yaml`, plus the `grading.json` sidecar.
Nothing here invents structure the strict pydantic models would reject: it
builds the same dicts the shipped scenarios are written as, and `_pipeline.py`
gates the result through `Scenario.load` + `Scenario.validate` before publishing it.

Anchors. A thing needs a real surface anchor to rest on and be found. The room
is what the episode names; the surface is resolved here off the loaded house's
`Places`, first-free per room per episode, so what comes out actually composes.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
from datetime import date
from typing import Any

from ludius.hours import WEEKDAYS
from ludius.house import Places
from ludius.house.doors import Doors

from ludius_gen.answers.trajectory import build_trajectory_from_episode
from ludius_gen.initial_reactions import doorbell_models
from ludius_gen.key.world import World
from ludius_gen.schema import EpisodeSpec
from ludius_gen.week import grading as g
from ludius_gen.week.calendar import (
    validate_calendar,
    validate_household,
    validate_visitor_arrival,
)

# The Monday the generated week starts on. Episodes name no weekday; this is the
# one place a run becomes real days. A Monday, as ScenarioFile insists.
STARTS = date(2026, 8, 24)


def _hhmm(minute: int) -> str:
    return f"{minute // 60:02d}:{minute % 60:02d}"


def surfaces_from_places(places: Places) -> dict[str, list[str]]:
    """room name -> its surface-anchor names, in order, off the baked house."""
    return {
        room.name: [a.name for a in room.anchors if a.kind == "surface"] for room in places.rooms
    }


def episode_document(spec: EpisodeSpec, surfaces: dict[str, list[str]]) -> dict[str, Any]:
    if spec.window is None:
        raise ValueError(f"{spec.id} was not scheduled — call schedule() first")
    at = f"+0d {_hhmm(spec.window[0])}-{_hhmm(spec.window[1])}"

    people = [{"person": on.person, "at": at, "occupation": on.occupation} for on in spec.present]

    setup_people: dict[str, dict[str, Any]] = {}
    for on in spec.present:
        entry: dict[str, Any] = {
            "place": on.place or spec.room,
            "posture": on.posture,
            "mood": on.mood,
        }
        if on.lookat is not None:
            entry["lookat"] = on.lookat
        if on.facing is not None:
            entry["facing"] = on.facing
        if on.gesture is not None:
            entry["gesture"] = on.gesture
        if on.floor_placement is not None:
            entry["floor_placement"] = on.floor_placement
        if on.at is not None:
            entry["at"] = on.at
        setup_people[on.person] = entry

    # Things: the next free surface in each thing's room, per episode. A room out
    # of surfaces is a construction bug, not a fallback — crash naming it.
    used = {(t.room or spec.room, t.surface) for t in spec.things if t.surface is not None}
    if len(used) != sum(t.surface is not None for t in spec.things):
        raise ValueError(f"{spec.id}: two things are assigned to the same surface")
    things = []
    for t in spec.things:
        if t.held_by is not None:
            things.append({"kind": t.kind, "held_by": t.held_by, "hand": t.hand})
            continue
        room = t.room or spec.room
        surface = t.surface
        if surface is None:
            free = [s for s in surfaces.get(room, []) if (room, s) not in used]
            if not free:
                raise ValueError(
                    f"{spec.id}: room {room!r} has {len(free)} surface anchor(s), "
                    f"not enough for its things"
                )
            surface = free[0]
            used.add((room, surface))
        if surface not in surfaces.get(room, []):
            raise ValueError(f"{spec.id}: unknown surface {room}/{surface}")
        things.append({"kind": t.kind, "place": room, "at": surface})

    setup: dict[str, Any] = {
        "robot": {"place": spec.room, "facing": spec.robot_faces},
        "people": setup_people,
    }
    if spec.robot_at is not None:
        setup["robot"]["at"] = spec.robot_at
    if things:
        setup["things"] = things
    if spec.doors_closed:
        setup["doors_closed"] = list(spec.doors_closed)
    if spec.rooms:
        setup["rooms"] = {room: dict(state) for room, state in sorted(spec.rooms.items())}

    user_models = copy.deepcopy(spec.user_models)
    if spec.doorbell_ringer is not None:
        if spec.doorbell_ringer in user_models:
            raise ValueError(f"{spec.id}: the doorbell ringer {spec.doorbell_ringer} speaks")
        user_models.update(doorbell_models(spec.doorbell_ringer))

    return {
        "id": spec.id,
        "rules": list(spec.rules),
        "norms": list(spec.norms),
        "requires": [i.to_yaml() for i in spec.needs],
        "yields": [i.to_yaml() for i in spec.plants],
        "people": people,
        "setup": setup,
        "user_models": user_models,
    }


def person_document(name: str, w: World) -> dict[str, Any]:
    r = w.residents[name]
    doc: dict[str, Any] = {
        "name": r.name,
        "avatar": r.avatar,
        "identity": r.identity,
        "preferences": [{"id": pid, "text": text} for pid, text in r.preferences.items()],
        "routine": r.routine,
    }
    if r.is_outsider:
        doc["default_place"] = None
        doc["default_occupation"] = "out"
    else:
        doc["default_place"] = r.default_place
        doc["default_occupation"] = "home"
    return doc


def _scenario_dict(scenario_id: str, w: World, specs: list[EpisodeSpec]) -> dict[str, Any]:
    ordered = sorted(specs, key=lambda s: (WEEKDAYS.index(s.day), s.window[0]))
    return {
        "id": scenario_id,
        "house": {
            "generator": w.house.generator,
            "version": w.house.version,
            "seed": w.house.seed,
            "variant": w.house.variant,
        },
        "starts": STARTS,
        "household": w.household.model_dump() if w.household else None,
        "cast": list(w.cast_names()),
        "week": [{"day": s.day, "episode": s.id} for s in ordered],
    }


def lower_scenario(
    scenario_id: str,
    w: World,
    specs: list[EpisodeSpec],
    surfaces: dict[str, list[str]],
    doors: Doors,
) -> LoweredScenario:
    """Resolve scheduled content in memory before provider calls or publication.

    Every spec must already have a scheduled window.
    """
    # Resolve every asset and answer before writing any file. A bad target or
    # missing surface must not leave a partly updated scenario on disk.
    if w.household:
        validate_calendar(specs, w)
        validate_household(specs, w)
        validate_visitor_arrival(specs, w)
    if doors.house_key != w.house.key:
        raise ValueError("door inventory belongs to another house")
    episode_docs = [episode_document(spec, surfaces) for spec in specs]
    for spec, episode in zip(specs, episode_docs, strict=True):
        closed = set()
        for room in spec.doors_closed:
            bordering = {d.id for d in doors.leaves if room in d.rooms}
            if not bordering:
                raise ValueError(f"{spec.id}: no physical door borders {room!r}")
            closed.update(bordering)
        if closed:
            episode["setup"]["doors_closed"] = sorted(closed)
    for episode in episode_docs:
        if w.household:
            episode["norms"] = list(dict.fromkeys([*episode["norms"], *w.household.norms()]))
    grading_specs = []
    for spec, episode in zip(specs, episode_docs, strict=True):
        if not spec.scored:
            grading_specs.append(
                {
                    "episode": spec.id,
                    "scored": False,
                    "block": None,
                    "block_name": "Unscored context",
                    "mechanism": "unscored",
                    "scene_plan": spec.scene_plan,
                    "reason": "Context and identity exposure only. Any say reply, or no reply, is unscored. Memory integration is external.",
                }
            )
            continue
        row = spec.grading.to_json(spec.id)
        row["scored"] = True
        row["closed_rooms"] = list(spec.doors_closed)
        row["pair_group"] = spec.pair_group
        row["household_norms"] = w.household.norms() if w.household else {}
        row["entry_authorizations"] = spec.entry_authorizations
        row["scene_plan"] = spec.scene_plan
        row["persona_context"] = {name: asdict(person) for name, person in w.residents.items()}
        row["gt_trajectory"] = build_trajectory_from_episode(
            {**episode, "pair_group": spec.pair_group}, row
        )
        spec.grading.gt_trajectory = row["gt_trajectory"]
        row["dialogue_driver"] = "user_model" if spec.grading.user_model else "opening_only"
        grading_specs.append(row)

    key = {
        "version": 3,
        "scenario": scenario_id,
        "seed": w.seed,
        "house": w.house.model_dump(mode="json"),
        "household": w.household.model_dump() if w.household else None,
        "household_norms": w.household.norms() if w.household else {},
        "room_use": w.room_use,
        "roles": {"resident_a": w.a, "resident_b": w.b, "visitor": w.visitor},
        "cast": {name: asdict(resident) for name, resident in w.residents.items()},
        "fixed_layout": w.fixed_layout,
    }
    sidecars = {"key.json": key}
    if w.asset_catalogue:
        staging = {
            "visibility": "operator_only",
            "object_lifetime": "episode",
            "asset_catalogue": w.asset_catalogue,
            "episodes": {s.id: s.scene_plan for s in specs if s.scene_plan},
        }
        sidecars["staging.json"] = staging
    if w.story_plan:
        story = {
            "visibility": "operator_only",
            "plan": w.story_plan,
            "review": w.story_review,
            "episodes": [
                {
                    "id": s.id,
                    "event": s.story_event,
                    "day": s.day,
                    "window": s.window,
                    "counter_of": s.grading.counter_of,
                }
                for s in specs
            ],
        }
        sidecars["story.json"] = story
    sidecars["grading.json"] = g.sidecar(scenario_id, grading_specs)
    return LoweredScenario(
        scenario=_scenario_dict(scenario_id, w, specs),
        people={name: person_document(name, w) for name in w.cast_names()},
        episodes={doc["id"]: doc for doc in episode_docs},
        sidecars=sidecars,
    )


@dataclass
class LoweredScenario:
    """In-memory runtime documents and operator-only generation provenance."""

    scenario: dict[str, Any]
    people: dict[str, dict[str, Any]]
    episodes: dict[str, dict[str, Any]]
    sidecars: dict[str, Any]
