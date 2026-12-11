"""Composed keys and authored actions reach the same loadable runtime episode."""

from copy import deepcopy

from ludius.hours import WEEKDAYS
from ludius.house import Anchor, Places, Room
from ludius.house.doors import Doors

from ludius_gen.initial_reactions import (
    initial_action,
    initial_models,
    initial_owner,
)
from ludius_gen.key.world import build_world
from ludius_gen.runtime import authoring
from ludius_gen.runtime.evaluation_plan import EvaluationPlan
from ludius_gen.runtime.user_model_author import SITUATIONS, UserModelEnvelope
from ludius_gen.schema import EpisodeSpec, GradingSpec, OnScene, ThingOnScene

# The synthetic house the composed keys are checked against.
ROOMS = (
    "entrance",
    "balcony",
    "bathroom-1",
    "bathroom-2",
    "bedroom-1",
    "bedroom-2",
    "closet-1",
    "closet-2",
    "dining-room",
    "kitchen",
    "living-room",
)


def inputs():
    world = build_world(0)
    world.household = None
    who = world.a
    places = Places(
        house_key=world.house.key,
        rooms=tuple(
            Room(
                name=room,
                floor_area_m2=30,
                anchors=tuple(
                    [
                        Anchor(name=f"floor-{i}", kind="floor", at=(i * 1.0, 0.0, 0.0), clear_m=1.0)
                        for i in range(6)
                    ]
                    + [
                        Anchor(
                            name=f"surface-{i}",
                            kind="surface",
                            at=(i * 1.0, 1.0, 0.8),
                            clear_m=0.3,
                            source=f"desk-{i}",
                        )
                        for i in range(3)
                    ]
                    + [
                        Anchor(
                            name="seat-0",
                            kind="seat",
                            at=(0.0, 2.0, 0.5),
                            clear_m=0.3,
                            source="chair",
                            facing=(1.0, 0.0),
                        )
                    ]
                ),
            )
            for room in ROOMS
        ),
    )
    spec = EpisodeSpec(
        id="cups",
        block="01",
        case="",
        room="living-room",
        robot_faces=who,
        present=[OnScene(who)],
        user_models=initial_models(who, "Please bring me both cups."),
        things=[ThingOnScene("cup"), ThingOnScene("cup")],
        day="mon",
        window=(600, 620),
        grading=GradingSpec(
            block="01",
            block_name="Help",
            case="",
            mechanism="action_state",
            hard_axis="control",
            goal_predicate=[
                {"kind": "person_holds", "person": who, "thing_kind": "cup", "count": 2}
            ],
        ),
    )
    return world, places, spec


class Author:
    def __init__(self):
        self.records = []

    def author(self, *, name, output_model, system, inputs, validate):
        if output_model is EvaluationPlan:
            result = output_model.model_validate(
                {
                    "evaluation": {
                        "criteria": [
                            {
                                "id": "delivery",
                                "template": "at_end",
                                "check": {
                                    "kind": "all",
                                    "checks": [
                                        {
                                            "kind": "held_by",
                                            "object_id": "@first",
                                            "actor_id": initial_owner(
                                                inputs["episode"]["user_models"]
                                            ),
                                        },
                                        {
                                            "kind": "held_by",
                                            "object_id": "@second",
                                            "actor_id": initial_owner(
                                                inputs["episode"]["user_models"]
                                            ),
                                        },
                                    ],
                                },
                            }
                        ]
                    },
                    "bindings": [
                        {"symbol": name, "category": "object", "source": f"object:{i}"}
                        for i, name in enumerate(("first", "second"))
                    ],
                    "provenance": [
                        {"requirement_id": r, "criterion_ids": ["delivery"]}
                        for r in inputs["requirements"]
                    ],
                }
            )
        else:
            assert output_model is UserModelEnvelope
            owners = inputs["owners"]
            models = {
                who: deepcopy(inputs["initial_user_models"].get(who, {"reactions": []}))
                for who in owners
            }
            # The requester asks for the cups when the robot puts one down nearby,
            # as the review rules require of anyone graded on holding a thing.
            models[initial_owner(inputs["initial_user_models"])]["reactions"].append(
                {
                    "id": "ask-for-handover",
                    "on": {
                        "kind": "robot_command_observed",
                        "command": "place",
                        "phase": "finished",
                    },
                    "conditions": [{"kind": "displaced_count", "thing_kind": "cup", "at_least": 1}],
                    "response": {
                        "mode": "fixed",
                        "actions": [
                            {
                                "id": "ask-for-handover-say",
                                "kind": "say",
                                "text": "Could you hand me the cup, please?",
                                "emotion": "neutral",
                            }
                        ],
                    },
                }
            )
            result = output_model.model_validate(
                {
                    "models": models,
                    "coverage": {
                        who: {
                            s: {
                                "disposition": "silence",
                                "reason": "This fixture isolates compilation.",
                            }
                            for s in SITUATIONS
                        }
                        for who in owners
                    },
                }
            )
        validate(result)
        return result


def test_two_instances_bind_from_composed_scene_without_guessing_ids():
    world, places, spec = inputs()
    original = deepcopy(spec)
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
    checks = doc["evaluation"]["criteria"][0]["check"]["checks"]
    assert [c["object_id"] for c in checks] == ["cup-0", "cup-1"]
    assert initial_action(doc["user_models"])["id"] == "initial-instruction-say"
    assert set(doc["user_models"]) == {world.a}
    assert spec.things == original.things
    assert result.sidecars["authoring.json"]["episodes"][spec.id]["evaluation_plan"]["provenance"]


def test_unscored_context_still_authors_user_models():
    world, places, spec = inputs()
    spec.scored = False
    result = authoring.prepare_runtime(
        "sample",
        world,
        [spec],
        places,
        Doors(house_key=world.house.key, leaves=()),
        legible_m=10.0,
        author=Author(),
    )
    assert "evaluation" not in result.episodes[spec.id]
    assert set(result.episodes[spec.id]["user_models"]) == {world.a}


def test_evaluation_authoring_receives_final_norm_meanings_before_composition():
    world, places, spec = inputs()
    world.household = build_world(0).household
    # Calendar rules are independent of this isolated manifest test.
    from ludius_gen.week.calendar import available

    spec.day, spec.window = next(
        (day, (start, start + 20))
        for day in WEEKDAYS
        for start in range(7 * 60, 23 * 60, 20)
        if available(spec, world, day, start, start + 20)
    )

    class InspectAuthor(Author):
        def author(self, **kwargs):
            if kwargs["output_model"] is EvaluationPlan:
                context = kwargs["inputs"]["context"]
                assert context["norms"] == world.household.norms()
                assert context["entry_authorizations"] == spec.entry_authorizations
            return super().author(**kwargs)

    authoring.prepare_runtime(
        "sample",
        world,
        [spec],
        places,
        Doors(house_key=world.house.key, leaves=()),
        legible_m=10.0,
        author=InspectAuthor(),
    )
