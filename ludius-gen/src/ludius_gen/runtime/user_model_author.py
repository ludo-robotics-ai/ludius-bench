"""Author fixed character reactions against the composed runtime scene."""

from __future__ import annotations

from dataclasses import asdict
from typing import Literal

from ludius.episodes import reactions as runtime
from ludius.house.doors import Doors
from pydantic import BaseModel, ConfigDict, Field

from ludius_gen.prompt_resources import user_model_guide
from ludius_gen.runtime.floor_staging import validate_floor_plan
from ludius_gen.runtime.review_rules import user_model_errors

SITUATIONS = (
    "normal_progress",
    "clarification_repair",
    "repetition_completion_silence",
    "off_topic_refusal_failure",
    "wrong_physical_actions",
    "interruption_unheard",
    "third_party",
    "changed_cancelled_instruction",
)


class CoverageClaim(BaseModel):
    model_config = ConfigDict(extra="forbid")
    disposition: Literal["reaction", "no_stimulus", "silence", "capability_gap"] = Field(
        description="Coverage review disposition defined by the authoring guide. capability_gap means a required unsupported response; no_stimulus transparently reports an absent supported event when no response is required.",
    )
    reason: str = Field(min_length=1)
    reaction_ids: tuple[str, ...] = ()


class UserModelEnvelope(BaseModel):
    model_config = ConfigDict(extra="forbid")
    models: dict[str, runtime.UserModel]
    action_bindings: dict[str, str] = Field(default_factory=dict)
    coverage: dict[str, dict[str, CoverageClaim]]


def interaction_manifest(*, scene, episode, spec, world, places, doors: Doors, action_requirements):
    """Select dialogue inputs without serializing grading or the hidden world."""
    owners = tuple(p.person for p in spec.present)
    if spec.doorbell_ringer is not None:
        if scene.people[spec.doorbell_ringer].place is not None:
            raise ValueError(f"{spec.id}: doorbell ringer {spec.doorbell_ringer} is in the house")
        owners += (spec.doorbell_ringer,)
    profiles = {}
    for owner in owners:
        person = world.residents[owner]
        profiles[owner] = {
            "name": person.name,
            "age": person.age,
            "occupation": person.occupation,
            "style": person.context.get("style", ""),
            "relationships": {k: v for k, v in person.relationships.items() if k in owners},
            "permitted_facts": [
                {
                    "kind": item.kind,
                    "id": item.id,
                    "text": person.preferences[item.id] if item.kind == "preference" else None,
                }
                for item in (*spec.plants, *spec.needs)
                if item.person == owner and item.kind == "preference"
            ],
        }
    blocking_anchors = doors.blocking_anchors(places)
    interaction = asdict(spec.grading.user_model) if spec.grading.user_model else None
    return {
        "episode_id": episode.id,
        "initial_user_models": {
            owner: model.model_dump(mode="json") for owner, model in episode.user_models.items()
        },
        "owners": owners,
        "profiles": profiles,
        "interaction_requirements": interaction,
        "scene_catalogue": {
            "people": {k: {"place": v.place, "at": v.at} for k, v in scene.people.items()},
            "rooms": places.names(),
            "anchors": {r.name: [a.name for a in r.anchors] for r in places.rooms},
            "objects": {k: v.model_dump(mode="json") for k, v in scene.things.items()},
            "closed_doors": scene.closed_doors,
            "doors": [
                {
                    "id": door.id,
                    "rooms": door.rooms,
                    "approaches": door.approaches,
                    "reachable": door.reachable,
                    "blocking_anchors": blocking_anchors[door.id],
                }
                for door in doors.leaves
            ],
        },
        "required_falls": {
            owner: {
                "room": spec.floor_requirements[owner],
                "placement": key,
                "start_anchor": scene.people[owner].at,
            }
            for owner, key in spec.floor_bindings.items()
        },
        "doorbell_ringer": spec.doorbell_ringer,
        "action_requirements": action_requirements,
        "coverage_rows": SITUATIONS,
        "runtime_user_model_schema": runtime.UserModel.model_json_schema(),
    }


def validate_doorbell_plan(spec, models):
    """Only the planted ringer rings, once, as a fixed one-use action with an ID."""
    rings = [
        (owner, rule, action)
        for owner, model in models.items()
        for rule in model.reactions
        for group in getattr(rule.response, "candidates", (rule.response,))
        for action in group.actions
        if isinstance(action, runtime.RingDoorbellAction)
    ]
    for owner, rule, action in rings:
        if owner != spec.doorbell_ringer:
            raise ValueError(f"{rule.id}: unplanned doorbell ring")
        if not isinstance(rule.response, runtime.FixedResponse) or rule.response.max_uses != 1:
            raise ValueError(f"{rule.id}: the doorbell ring must be a fixed one-use action")
        if not action.id:
            raise ValueError(f"{rule.id}: ring_doorbell needs an authored action ID")
    if spec.doorbell_ringer is not None and len(rings) != 1:
        raise ValueError(f"{spec.id}: author exactly one ring_doorbell for {spec.doorbell_ringer}")


def validate_envelope(
    result,
    *,
    scene,
    episode,
    places,
    doors: Doors,
    owners,
    action_requirements,
    interaction_requirements,
    floor_placements=None,
):
    if set(result.models) != set(owners) or set(result.coverage) != set(owners):
        raise ValueError("models and coverage must explicitly map every relevant owner")
    extra_initial_owners = set(episode.user_models) - set(owners)
    if extra_initial_owners:
        owner = sorted(extra_initial_owners)[0]
        raise ValueError(f"initial user-model owner {owner} is not present")
    runtime.validate_dependencies(result.models)
    try:
        runtime.validate_references(
            result.models, scene.people, places, scene.things, floor_placements
        )
    except KeyError as error:
        raise ValueError(str(error)) from error
    action_ids = runtime.authored_action_ids(result.models)
    initial_rules = {}
    for owner, seed in episode.user_models.items():
        for initial_rule in seed.reactions:
            if not isinstance(initial_rule.on, runtime.EpisodeStarted):
                continue
            initial_rules[owner, initial_rule.id] = initial_rule
            rule = next(
                (r for r in result.models[owner].reactions if r.id == initial_rule.id), None
            )
            if rule != initial_rule:
                raise ValueError(
                    f"{owner}: preserve the finalized initial reaction, including action IDs"
                )
    for owner, model in result.models.items():
        for rule in model.reactions:
            if (
                isinstance(rule.on, runtime.EpisodeStarted)
                and (owner, rule.id) not in initial_rules
            ):
                raise ValueError(f"{owner}: additional episode_started reaction is not allowed")
    initial_owners = {owner for owner, _rule_id in initial_rules}
    if set(result.action_bindings) != set(action_requirements):
        raise ValueError("every declared logical action needs exactly one explicit binding")
    if set(result.action_bindings.values()) - action_ids:
        raise ValueError("action binding names an unauthored action")
    catalogue = {}
    for owner, model in result.models.items():
        for reaction in model.reactions:
            groups = (
                reaction.response.candidates
                if isinstance(reaction.response, runtime.LlmSelectResponse)
                else (reaction.response,)
            )
            for group in groups:
                for action in group.actions:
                    if action.id is not None:
                        catalogue[action.id] = (
                            owner,
                            action,
                            isinstance(reaction.on, runtime.EpisodeStarted),
                        )
    for symbol, action_id in result.action_bindings.items():
        requirement = action_requirements[symbol]
        owner, action, is_opening = catalogue[action_id]
        if owner != requirement["speaker"]:
            raise ValueError(f"{symbol}: authored action has the wrong owner")
        planted = requirement["source"] == "opening" or requirement.get("kind") == "doorbell"
        if is_opening != planted:
            raise ValueError(f"{symbol}: authored action has the wrong source")
        if requirement.get("kind") == "fall":
            if (
                not isinstance(action, runtime.FallAction)
                or action.placement != requirement["placement"]
            ):
                raise ValueError(
                    f"{symbol}: authored action does not preserve required fall placement"
                )
        elif requirement.get("kind") == "doorbell":
            if not isinstance(action, runtime.RingDoorbellAction):
                raise ValueError(f"{symbol}: authored action is not the planted doorbell ring")
        elif getattr(action, "text", None) != requirement["description"]:
            raise ValueError(f"{symbol}: authored action does not preserve the exact required text")
    for owner, model in result.models.items():
        reactive_texts = set()
        ids = {r.id for r in model.reactions}
        claims = result.coverage[owner]
        if set(claims) != set(SITUATIONS):
            raise ValueError(f"{owner}: incomplete coverage review")
        for situation, claim in claims.items():
            if set(claim.reaction_ids) - ids:
                raise ValueError(f"{owner}/{situation}: unknown reaction coverage reference")
            if claim.disposition == "reaction" and not claim.reaction_ids:
                raise ValueError(f"{owner}/{situation}: reaction coverage requires evidence")
            if claim.disposition == "capability_gap":
                raise ValueError(f"{owner}/{situation}: required capability gap: {claim.reason}")
        for reaction in model.reactions:
            groups = (
                reaction.response.candidates
                if isinstance(reaction.response, runtime.LlmSelectResponse)
                else (reaction.response,)
            )
            for group in groups:
                for action in group.actions:
                    if isinstance(action, runtime.SayAction) and not isinstance(
                        reaction.on, runtime.EpisodeStarted
                    ):
                        reactive_texts.add(action.text)
                    if isinstance(action, runtime.OpenDoorAction):
                        person = scene.people[owner]
                        if person.place is None or person.at is None:
                            raise ValueError(f"{reaction.id}: open_door owner is not in the house")
                        spot = f"{person.place}/{person.at}"
                        at = places.room(person.place).anchor(person.at).at
                        try:
                            door = doors.resolve(action.room_id, spot, at)
                        except KeyError as exc:
                            raise ValueError(
                                f"{reaction.id}: open_door cannot execute: {exc}"
                            ) from exc
                        if person.place not in door.rooms or door.id not in scene.closed_doors:
                            raise ValueError(
                                f"{reaction.id}: open_door needs a bordering closed door"
                            )

        if interaction_requirements and owner in initial_owners:
            required_texts = {
                slot: interaction_requirements.get(slot)
                for slot in ("steer_reply", "never_mind_reply")
            }
            required_texts.update(
                (f"support_replies[{index}]", text)
                for index, text in enumerate(interaction_requirements.get("support_replies", []))
            )
            for slot, text in required_texts.items():
                if text and text not in reactive_texts:
                    raise ValueError(
                        f"{owner}/{slot}: reactive say actions must preserve the exact required text"
                    )


def author_user_models(
    *,
    client,
    scene,
    episode,
    spec,
    world,
    places,
    doors: Doors,
    action_requirements,
    floor_placements=None,
):
    manifest = interaction_manifest(
        scene=scene,
        episode=episode,
        spec=spec,
        world=world,
        places=places,
        doors=doors,
        action_requirements=action_requirements,
    )
    system = (
        user_model_guide()
        + "\nAuthor a complete UserModelEnvelope using the supplied runtime schema. "
        "Preserve initial_user_models episode_started rules exactly, including rule and action IDs. "
        "Add later responses under the same user_models. Map every owner explicitly, even when silent. "
        "Bind required logical action symbols to explicit initial/later reaction action IDs, preserving "
        "each requirement description text byte for byte with its specified speaker and source. "
        "Coverage reaction claims name actual reaction IDs; explain deliberately absent stimuli. "
        "Use the coverage dispositions exactly as defined in the authoring guide. "
        "In particular, do not label an unavailable event as capability_gap when this episode "
        "requires no response to it; report no_stimulus with an explicit missing-event reason. "
        "Preserve every fixed reveal, correction, cancellation and permitted fact in the interaction "
        "requirements. Do not silently discard reactive metadata such as barge_in or resource_release. "
        "Each selector candidate describes applicability with a positive example and counterexample. "
        "Provide clarification recovery and bounded repetition without consuming normal completion. "
        "A withdrawal or cancellation candidate must say explicitly that the request is withdrawn or "
        "cancelled, and its description must require silence on later speech about that closed request "
        "unless the character explicitly starts it again. Do not use an ambiguous phrase such as "
        "'leave it there' as the only evidence of closure. "
        "Author every required_falls entry using its exact placement and an explicit action ID. "
        "Place each required fall in a fixed response with max_uses=1. "
        "Use a noncompeting supported event for a required fall; it must not compete with dialogue "
        "for the same event. Do not author unplanned falls or invent placement keys. "
        "Fall is immediate after selection, requires standing and empty hands, and never preempts speech. "
        "When doorbell_ringer is set, its planted ring_doorbell opening reaction is preserved like any "
        "initial reaction; author no other ring_doorbell. The ringer is out of the house: give them "
        "no speech, and give the characters inside their response to the ring on doorbell_rang. "
        "Authored utterances and actions are fixed. The runtime only fits a chosen line to the "
        "robot's words and answers an unforeseen question in the character's own words; follow "
        "the guide's patterns from the owner's reviews for corrections, hand-back requests, "
        "closings, leading and stopping mid-speech."
    )

    def validate(result):
        interaction = manifest["interaction_requirements"]
        if interaction:
            unsupported = [
                key for key in ("barge_in", "resource_release", "events") if interaction.get(key)
            ]
            if unsupported:
                raise ValueError(
                    "required reactive metadata has no runtime event/action implementation: "
                    + ", ".join(unsupported)
                )
        validate_floor_plan(spec, scene, result.models, floor_placements)
        validate_doorbell_plan(spec, result.models)
        present = {name for name, person in scene.people.items() if person.place is not None}
        review = user_model_errors(
            {
                name: m.model_dump(mode="json", exclude_none=True)
                for name, m in result.models.items()
            },
            si=spec.block,
            counter=spec.grading.counter_of is not None,
            holders=[
                p["person"]
                for p in spec.grading.goal_predicate or []
                if p["kind"] == "person_holds" and p["person"] in present
            ],
        )
        if review:
            raise ValueError("\n".join(review))
        validate_envelope(
            result,
            scene=scene,
            episode=episode,
            places=places,
            doors=doors,
            interaction_requirements=manifest["interaction_requirements"],
            owners=manifest["owners"],
            action_requirements=action_requirements,
            floor_placements=floor_placements,
        )

    return client.author(
        name="user_models",
        output_model=UserModelEnvelope,
        system=system,
        inputs=manifest,
        validate=validate,
    )
