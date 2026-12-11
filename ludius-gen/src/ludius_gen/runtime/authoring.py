"""Compose once, author interactions, then bind scoring to the same runtime content."""

from __future__ import annotations

from ludius.component import CATALOGUES
from ludius.episodes.compose import compose
from ludius.episodes.model import Episode
from ludius.episodes.reactions import authored_action_ids
from ludius.people.model import Person
from ludius.scenarios.model import Catalogue

from ludius_gen.initial_reactions import initial_owner
from ludius_gen.knowledge.schema import AMBIGUOUS_INSTRUCTIONS
from ludius_gen.runtime.evaluation_plan import author_evaluation, lower_evaluation
from ludius_gen.runtime.floor_staging import bind_floor_requirements, validate_floor_plan
from ludius_gen.runtime.lower import STARTS, lower_scenario, surfaces_from_places
from ludius_gen.runtime.review_rules import (
    face_whom_they_look_at,
    harder_pick,
    unblock_doorways,
    with_own_replies,
)
from ludius_gen.runtime.user_model_author import (
    author_user_models,
    validate_doorbell_plan,
)


def _action_requirement(spec, binding):
    """What a declared action symbol must bind to: who acts, and any fixed shape."""
    kind, _, owner = binding.source.partition(":")
    requirement = {"description": binding.requirement, "source": binding.source}
    if kind == "fall":
        requirement.update(speaker=owner, kind="fall", placement=spec.floor_bindings[owner])
    elif kind == "doorbell":
        requirement.update(speaker=owner, kind="doorbell")
    else:
        requirement["speaker"] = initial_owner(spec.user_models)
    return requirement


def prepare_runtime(
    scenario_id, world, specs, places, doors, *, legible_m, author, floor_placements=None
):
    """Return complete runtime documents without publishing any scenario files.

    Evaluation authoring owns scoring meaning before composition. Composition supplies IDs;
    character authoring supplies fixed action IDs; binding changes references only.
    """
    bind_floor_requirements(specs, world, places, doors, floor_placements, legible_m=legible_m)
    content = lower_scenario(scenario_id, world, specs, surfaces_from_places(places), doors)
    catalogue = Catalogue.load(CATALOGUES)
    norms = {**catalogue.norms, **(world.household.norms() if world.household else {})}
    rooms = {room.name: {anchor.name for anchor in room.anchors} for room in places.rooms}
    household = {*content.people, *(doc.get("name", "") for doc in content.people.values())}
    plans = {
        spec.id: author_evaluation(
            spec,
            author,
            context={
                "norms": {key: norms[key] for key in content.episodes[spec.id]["norms"]},
                "rules": {key: catalogue.rules[key] for key in content.episodes[spec.id]["rules"]},
                "entry_authorizations": spec.entry_authorizations,
                "rooms": {room: sorted(anchors) for room, anchors in rooms.items()},
            },
            cast=household,
        )
        for spec in specs
    }
    cast = {name: Person.model_validate(doc) for name, doc in content.people.items()}
    provenance = {}
    for spec in specs:
        print(f"Authoring runtime: {spec.id}", flush=True)
        setup = content.episodes[spec.id]["setup"]
        setup["people"] = face_whom_they_look_at(setup["people"])
        episode = Episode.model_validate(content.episodes[spec.id])
        scene = compose(
            episode, cast, places, STARTS, spec.day, legible_m, floor_placements=floor_placements
        )
        # The review placement rules need the composed spots: nobody in a
        # doorway, and an SI13 wanted thing that is not the nearest pick.
        moved = unblock_doorways(setup, scene, places, doors, legible_m=legible_m)
        wanted = [
            p["thing_kind"]
            for p in spec.grading.goal_predicate or []
            if p["kind"] == "person_holds"
        ]
        if (
            spec.block == AMBIGUOUS_INSTRUCTIONS
            and spec.grading.counter_of is None
            and len(wanted) == 1
        ):
            moved = harder_pick(setup, scene, places, wanted_kind=wanted[0]) or moved
        if moved:
            episode = Episode.model_validate(content.episodes[spec.id])
            scene = compose(
                episode,
                cast,
                places,
                STARTS,
                spec.day,
                legible_m,
                floor_placements=floor_placements,
            )
        plan = plans[spec.id]
        action_requirements = (
            {b.symbol: _action_requirement(spec, b) for b in plan.action_requirements}
            if plan
            else {}
        )
        user_models = author_user_models(
            client=author,
            scene=scene,
            episode=episode,
            spec=spec,
            world=world,
            places=places,
            doors=doors,
            action_requirements=action_requirements,
            floor_placements=floor_placements,
        )
        validate_floor_plan(spec, scene, user_models.models, floor_placements)
        validate_doorbell_plan(spec, user_models.models)
        document = content.episodes[spec.id]
        document["user_models"] = with_own_replies(
            {
                name: model.model_dump(mode="json", exclude_none=True)
                for name, model in user_models.models.items()
            },
            [on.person for on in spec.present if scene.people[on.person].place is not None],
        )
        episode = Episode.model_validate(document)
        # Consume compose's actual insertion-ordered IDs, never allocate a parallel set.
        source_bindings = {f"object:{i}": key for i, key in enumerate(scene.things)}
        for i, (wanted, (key, thing)) in enumerate(
            zip(episode.setup.things, scene.things.items(), strict=True)
        ):
            if wanted.kind != thing.kind:
                raise ValueError(f"{episode.id}: composed object order changed at {key}")
            if thing.place is not None:
                source_bindings[f"object_room:{i}"] = thing.place
                source_bindings[f"object_anchor:{i}"] = thing.at
        source_bindings.update({f"actor:{name}": name for name in (*scene.people, "robot")})
        source_bindings.update({f"room:{room}": room for room in rooms})
        source_bindings.update(
            {
                f"anchor:{room}:{anchor}": anchor
                for room, anchors in rooms.items()
                for anchor in anchors
            }
        )
        if plan is not None:
            evaluation = lower_evaluation(
                plan,
                state=scene.model_dump(mode="json"),
                rooms=rooms,
                authored_refs=authored_action_ids(episode.user_models),
                action_bindings=user_models.action_bindings,
                source_bindings=source_bindings,
            )
            document["evaluation"] = evaluation.model_dump(mode="json", exclude_none=True)
        provenance[spec.id] = {
            "scored": spec.scored,
            "evaluation_plan": plan.model_dump(mode="json") if plan else None,
            "source_bindings": source_bindings,
            "user_model_authoring": user_models.model_dump(mode="json"),
            "compiled_evaluation": document.get("evaluation"),
            "initial_state": scene.model_dump(mode="json"),
        }
        # Validate authored reactions and scoring against the final runtime model.
        final_episode = Episode.model_validate(document)
        compose(
            final_episode,
            cast,
            places,
            STARTS,
            spec.day,
            legible_m,
            floor_placements=floor_placements,
        )
    content.sidecars["authoring.json"] = {
        "version": 1,
        "visibility": "operator_only",
        "scenario": scenario_id,
        "evaluation_source_of_truth": "episodes/*.yaml",
        "episodes": provenance,
        "calls": author.records,
    }
    grading = content.sidecars["grading.json"]
    grading["shared_setup"]["runtime_status"] = (
        "Episode YAML owns executable reactions and evaluation. This sidecar retains design intent "
        "and illustrative reference trajectories, not an independent scoring implementation."
    )
    return content
