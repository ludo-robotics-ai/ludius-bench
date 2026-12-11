"""A generated episode can open with the visitor ringing the doorbell from outside."""

import pytest
from ludius.episodes.compose import compose
from ludius.episodes.model import Episode
from ludius.episodes.reactions import UserModel
from ludius.house.doors import Doors
from ludius.people.model import Person
from start_fixtures import runtime_models
from test_generator_authoring import Author, inputs
from test_scene_scope import HOUSE, _valid_raw

from ludius_gen.initial_reactions import (
    doorbell_models,
    initial_action,
    initial_owner,
)
from ludius_gen.runtime import authoring
from ludius_gen.runtime.evaluation_plan import evaluation_manifest
from ludius_gen.runtime.lower import (
    STARTS,
    episode_document,
    person_document,
    surfaces_from_places,
)
from ludius_gen.runtime.user_model_author import (
    SITUATIONS,
    CoverageClaim,
    UserModelEnvelope,
    interaction_manifest,
    validate_doorbell_plan,
    validate_envelope,
)
from ludius_gen.week.scenes import NormalizeError, normalize


def test_normalizer_accepts_an_absent_cast_member_as_ringer():
    raw = _valid_raw()
    raw["doorbell_ringer"] = "guest"
    spec = normalize(raw, "06", HOUSE, {"person", "guest"}, set(), set())
    assert spec.doorbell_ringer == "guest"
    assert normalize(_valid_raw(), "06", HOUSE, {"person"}, set(), set()).doorbell_ringer is None


@pytest.mark.parametrize("ringer", ["person", "stranger"])
def test_normalizer_rejects_a_present_or_unknown_ringer(ringer):
    raw = _valid_raw()
    raw["doorbell_ringer"] = ringer
    with pytest.raises(NormalizeError, match="doorbell_ringer"):
        normalize(raw, "06", HOUSE, {"person", "guest"}, set(), set())


def setup():
    world, places, spec = inputs()
    spec.doorbell_ringer = world.visitor
    return world, places, spec


def composed(world, places, spec):
    document = episode_document(spec, surfaces_from_places(places))
    episode = Episode.model_validate(document)
    cast = {name: Person.model_validate(person_document(name, world)) for name in world.residents}
    scene = compose(episode, cast, places, STARTS, spec.day, 2.5)
    return document, episode, scene


def planted(ringer):
    return UserModel.model_validate(doorbell_models(ringer)[ringer])


def test_compilation_plants_the_ring_for_a_ringer_out_of_the_house():
    world, places, spec = setup()
    document, episode, scene = composed(world, places, spec)
    assert scene.people[world.visitor].place is None
    assert episode.user_models[world.visitor] == planted(world.visitor)
    assert initial_owner(document["user_models"]) == world.a
    actions = evaluation_manifest(spec)["sources"]["actions"]
    assert actions[f"doorbell:{world.visitor}"] == f"{world.visitor} rings the doorbell."


def test_manifest_lists_the_ringer_and_refuses_one_inside_the_house():
    world, places, spec = setup()
    _document, episode, scene = composed(world, places, spec)
    kwargs = dict(
        episode=episode,
        spec=spec,
        world=world,
        places=places,
        doors=Doors(house_key=world.house.key, leaves=()),
        action_requirements={},
    )
    manifest = interaction_manifest(scene=scene, **kwargs)
    assert manifest["owners"] == (world.a, world.visitor)
    assert manifest["doorbell_ringer"] == world.visitor
    inside = scene.model_copy(
        update={"people": {**scene.people, world.visitor: scene.people[world.a]}}
    )
    with pytest.raises(ValueError, match="in the house"):
        interaction_manifest(scene=inside, **kwargs)


def test_envelope_binds_the_planted_ring_and_rejects_other_rings():
    world, places, spec = setup()
    document, episode, scene = composed(world, places, spec)
    opening = initial_action(spec.user_models)
    requirements = {
        "opening": {"source": "opening", "description": opening["text"], "speaker": world.a},
        "ring": {
            "source": f"doorbell:{world.visitor}",
            "description": f"{world.visitor} rings the doorbell.",
            "speaker": world.visitor,
            "kind": "doorbell",
        },
    }
    result = UserModelEnvelope(
        models=runtime_models(document["user_models"]),
        action_bindings={"opening": opening["id"], "ring": "doorbell-ring-action"},
        coverage={
            who: {
                s: CoverageClaim(disposition="no_stimulus", reason="Fixture.") for s in SITUATIONS
            }
            for who in (world.a, world.visitor)
        },
    )
    validate_envelope(
        result,
        scene=scene,
        episode=episode,
        places=places,
        doors=Doors(house_key=world.house.key, leaves=()),
        owners=(world.a, world.visitor),
        action_requirements=requirements,
        interaction_requirements=None,
    )
    validate_doorbell_plan(spec, result.models)

    extra = {**result.models, world.a: planted(world.a)}
    with pytest.raises(ValueError, match="unplanned doorbell ring"):
        validate_doorbell_plan(spec, extra)
    with pytest.raises(ValueError, match="exactly one ring_doorbell"):
        validate_doorbell_plan(spec, {world.a: result.models[world.a]})
    reused = planted(world.visitor).model_dump()
    reused["reactions"][0]["response"]["max_uses"] = 2
    with pytest.raises(ValueError, match="one-use"):
        validate_doorbell_plan(spec, {world.visitor: UserModel.model_validate(reused)})


def test_prepare_runtime_keeps_the_planted_ring_end_to_end():
    world, places, spec = setup()
    result = authoring.prepare_runtime(
        "sample",
        world,
        [spec],
        places,
        Doors(house_key=world.house.key, leaves=()),
        legible_m=10.0,
        author=Author(),
    )
    doc = result.episodes[spec.id]
    assert set(doc["user_models"]) == {world.a, world.visitor}
    assert UserModel.model_validate(doc["user_models"][world.visitor]) == planted(world.visitor)
