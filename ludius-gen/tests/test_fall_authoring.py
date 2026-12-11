import pytest
from floor_fixtures import placements
from ludius.episodes.compose import compose
from ludius.episodes.model import Episode
from ludius.house.doors import Doors
from ludius.people.model import Person
from test_generator_authoring import inputs

from ludius_gen.runtime.floor_staging import bind_floor_requirements, validate_floor_plan
from ludius_gen.runtime.lower import (
    STARTS,
    episode_document,
    person_document,
    surfaces_from_places,
)


def setup():
    world, places, spec = inputs()
    spec.things = []
    who = spec.present[0].person
    world.residents[who].avatar = "Female_Adult_01"
    catalog = placements()
    pose = catalog.placements[0].model_copy(
        update={"key": "living-room/fall-0", "room": "living-room"}
    )
    catalog = catalog.model_copy(
        update={"house_key": world.house.key, "placements": (pose,), "door_bounds": {}}
    )
    spec.floor_requirements = {who: "living-room"}
    return world, places, spec, catalog


def test_binds_actual_floor_key_and_collision_free_start_before_authoring():
    world, places, spec, catalog = setup()
    bind_floor_requirements(
        [spec], world, places, Doors(house_key=world.house.key, leaves=()), catalog, legible_m=2.5
    )
    who = spec.present[0].person
    assert spec.floor_bindings == {who: "living-room/fall-0"}
    assert spec.present[0].at == "floor-0"
    assert spec.robot_at != "floor-0"
    episode = Episode.model_validate(episode_document(spec, surfaces_from_places(places)))
    cast = {name: Person.model_validate(person_document(name, world)) for name in world.residents}
    scene = compose(episode, cast, places, STARTS, spec.day, 2.5, floor_placements=catalog)
    with pytest.raises(ValueError, match="required fall"):
        validate_floor_plan(spec, scene, episode.user_models, catalog)


def test_missing_avatar_or_unplanned_fall_is_rejected():
    world, places, spec, catalog = setup()
    catalog = catalog.model_copy(update={"placements": ()})
    with pytest.raises(ValueError, match="no measured floor placement"):
        bind_floor_requirements(
            [spec],
            world,
            places,
            Doors(house_key=world.house.key, leaves=()),
            catalog,
            legible_m=2.5,
        )


def test_compiler_rejects_a_second_fall_for_one_character():
    from types import SimpleNamespace

    from ludius.episodes.reactions import UserModel
    from reaction_fixtures import scene_with

    spec = SimpleNamespace(
        id="twice", floor_requirements={"emily": "hall"}, floor_bindings={"emily": "hall/fall-0"}
    )
    scene = scene_with({})
    scene = scene.model_copy(
        update={"people": {"emily": scene.people["emily"].model_copy(update={"at": "floor-0"})}}
    )
    model = UserModel.model_validate(
        {
            "reactions": [
                {
                    "id": "fall",
                    "on": {"kind": "speech_finished", "speaker": "robot", "heard_by": "emily"},
                    "response": {
                        "mode": "fixed",
                        "max_uses": 1,
                        "actions": [
                            {"id": "first", "kind": "fall", "placement": "hall/fall-0"},
                            {"id": "second", "kind": "fall", "placement": "hall/fall-0"},
                        ],
                    },
                }
            ]
        }
    )
    with pytest.raises(ValueError, match="one fall"):
        validate_floor_plan(spec, scene, {"emily": model}, placements())


def test_initial_floor_setup_compiles_the_same_measured_pose_without_a_fall_action():
    world, places, spec, catalog = setup()
    spec.floor_requirements = {}
    spec.present[0].posture = "lying_on_floor"
    from types import SimpleNamespace

    from ludius_gen.week.visual_cues import bind_visual_cues

    bind_visual_cues([spec], SimpleNamespace(layout={}))
    assert spec.present[0].at is None
    bind_floor_requirements(
        [spec], world, places, Doors(house_key=world.house.key, leaves=()), catalog, legible_m=2.5
    )
    episode = Episode.model_validate(episode_document(spec, surfaces_from_places(places)))
    cast = {name: Person.model_validate(person_document(name, world)) for name in world.residents}
    scene = compose(episode, cast, places, STARTS, spec.day, 2.5, floor_placements=catalog)
    who = spec.present[0].person
    assert scene.people[who].posture == "lying_on_floor"
    assert scene.view().floor_placements == ((who, "living-room/fall-0"),)
    assert spec.floor_bindings == {}
    validate_floor_plan(spec, scene, episode.user_models, catalog)


def test_fall_action_binding_uses_measured_placement_and_preserves_opening():
    from ludius.episodes.reactions import UserModel
    from start_fixtures import combine_models, runtime_models

    from ludius_gen.initial_reactions import initial_action, initial_owner
    from ludius_gen.runtime.evaluation_plan import evaluation_manifest
    from ludius_gen.runtime.user_model_author import (
        SITUATIONS,
        CoverageClaim,
        UserModelEnvelope,
        interaction_manifest,
        validate_envelope,
    )

    world, places, spec, catalog = setup()
    doors = Doors(house_key=world.house.key, leaves=())
    bind_floor_requirements([spec], world, places, doors, catalog, legible_m=2.5)
    who = spec.present[0].person
    episode = Episode.model_validate(episode_document(spec, surfaces_from_places(places)))
    cast = {name: Person.model_validate(person_document(name, world)) for name in world.residents}
    scene = compose(episode, cast, places, STARTS, spec.day, 2.5, floor_placements=catalog)
    fall_models = {
        who: UserModel.model_validate(
            {
                "reactions": [
                    {
                        "id": "fall-on-speech",
                        "on": {"kind": "speech_finished", "speaker": "robot", "heard_by": who},
                        "response": {
                            "mode": "fixed",
                            "max_uses": 1,
                            "actions": [
                                {
                                    "kind": "fall",
                                    "id": "fall-action",
                                    "placement": spec.floor_bindings[who],
                                }
                            ],
                        },
                    }
                ]
            }
        )
    }
    result = UserModelEnvelope(
        models=runtime_models(combine_models(episode.user_models, fall_models)),
        action_bindings={"fall": "fall-action", "opening": initial_action(spec.user_models)["id"]},
        coverage={
            who: {
                s: CoverageClaim(disposition="no_stimulus", reason="Fixture.") for s in SITUATIONS
            }
        },
    )
    actions = evaluation_manifest(spec)["sources"]["actions"]
    opening = initial_action(spec.user_models)
    requirements = {
        "opening": {
            "source": "opening",
            "description": opening["text"],
            "speaker": initial_owner(spec.user_models),
        },
        "fall": {
            "source": f"fall:{who}",
            "description": actions[f"fall:{who}"],
            "speaker": who,
            "kind": "fall",
            "placement": spec.floor_bindings[who],
        },
    }
    manifest = interaction_manifest(
        scene=scene,
        episode=episode,
        spec=spec,
        world=world,
        places=places,
        doors=doors,
        action_requirements=requirements,
    )
    assert manifest["initial_user_models"] == {
        owner: model.model_dump(mode="json") for owner, model in episode.user_models.items()
    }
    assert manifest["required_falls"] == {
        who: {
            "room": spec.room,
            "placement": spec.floor_bindings[who],
            "start_anchor": scene.people[who].at,
        }
    }
    validate_floor_plan(spec, scene, result.models, catalog)
    kwargs = dict(
        scene=scene,
        episode=episode,
        places=places,
        doors=doors,
        owners=(who,),
        action_requirements=requirements,
        interaction_requirements=None,
        floor_placements=catalog,
    )
    validate_envelope(result, **kwargs)
    requirements["fall"]["placement"] = "wrong-placement"
    with pytest.raises(ValueError, match="required fall placement"):
        validate_envelope(result, **kwargs)
