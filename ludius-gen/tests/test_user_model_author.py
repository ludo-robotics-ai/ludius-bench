from types import SimpleNamespace

import pytest
from ludius.episodes.reactions import UserModel
from ludius.house.doors import Doors
from start_fixtures import runtime_models

from ludius_gen.initial_reactions import initial_models
from ludius_gen.prompt_resources import user_model_guide
from ludius_gen.runtime.user_model_author import (
    SITUATIONS,
    CoverageClaim,
    UserModelEnvelope,
    author_user_models,
    validate_envelope,
)


def fixture_inputs():
    person = SimpleNamespace(place="kitchen", at="floor-0")
    scene = SimpleNamespace(people={"alex": person}, things={}, closed_doors=())
    places = SimpleNamespace(names=lambda: ("kitchen",), rooms=())
    episode = SimpleNamespace(
        id="plant",
        user_models=runtime_models(initial_models(person="alex", text="Hi.", emotion="neutral")),
    )
    resident = SimpleNamespace(
        name="alex",
        age=30,
        occupation="teacher",
        context={"style": "direct", "secret": "DO NOT SEND"},
        relationships={},
        preferences={"hidden": "DO NOT SEND"},
    )
    world = SimpleNamespace(residents={"alex": resident}, story_plan="DO NOT SEND")
    spec = SimpleNamespace(
        id="plant",
        floor_requirements={},
        floor_bindings={},
        doorbell_ringer=None,
        present=[SimpleNamespace(person="alex")],
        plants=[],
        needs=[],
        block="01",
        grading=SimpleNamespace(
            user_model=None, judge_pass="DO NOT SEND", counter_of=None, goal_predicate=None
        ),
    )
    return dict(
        scene=scene,
        episode=episode,
        spec=spec,
        world=world,
        places=places,
        doors=Doors(house_key="test", leaves=()),
        action_requirements={},
    )


def envelope():
    return UserModelEnvelope(
        models=runtime_models(initial_models("alex", "Hi.")),
        coverage={
            "alex": {
                key: CoverageClaim(disposition="no_stimulus", reason="Silent exposure.")
                for key in SITUATIONS
            }
        },
    )


def test_request_contains_guide_and_excludes_hidden_world_and_rubric():
    class Client:
        def author(self, **kwargs):
            assert kwargs["system"].startswith(user_model_guide())
            assert "later speech about that closed request" in kwargs["system"]
            assert "DO NOT SEND" not in str(kwargs["inputs"])
            assert kwargs["inputs"]["runtime_user_model_schema"] == UserModel.model_json_schema()
            result = envelope()
            kwargs["validate"](result)
            return result

    assert author_user_models(client=Client(), **fixture_inputs()) == envelope()


def validate(result, interaction_requirements=None):
    inputs = fixture_inputs()
    validate_envelope(
        result,
        scene=inputs["scene"],
        episode=inputs["episode"],
        places=inputs["places"],
        doors=inputs["doors"],
        interaction_requirements=interaction_requirements,
        owners=("alex",),
        action_requirements={},
    )


def test_requires_owner_and_complete_coverage():
    result = envelope()
    result.coverage["alex"].pop("clarification_repair")
    with pytest.raises(ValueError, match="incomplete coverage"):
        validate(result)


def test_rejects_initial_owner_absent_from_expected_owners():
    inputs = fixture_inputs()
    inputs["episode"].user_models["zoe"] = runtime_models(initial_models("zoe", "Hello."))["zoe"]
    with pytest.raises(ValueError, match="initial user-model owner zoe is not present"):
        validate_envelope(
            envelope(),
            scene=inputs["scene"],
            episode=inputs["episode"],
            places=inputs["places"],
            doors=inputs["doors"],
            interaction_requirements=None,
            owners=("alex",),
            action_requirements={},
        )


def test_support_reply_requirement_needs_later_speech():
    with pytest.raises(ValueError, match=r"support_replies\[0\]"):
        validate(envelope(), {"support_replies": ["I can help you."]})


def test_rejects_additional_initial_reaction_competing_with_seed():
    result = envelope()
    extra = UserModel.model_validate(
        initial_models("alex", "Another instruction.", action_id="extra-start-say")["alex"]
    )
    rule = extra.reactions[0].model_copy(update={"id": "extra-start"})
    result.models["alex"] = result.models["alex"].model_copy(
        update={"reactions": (*result.models["alex"].reactions, rule)}
    )
    with pytest.raises(ValueError, match="additional episode_started"):
        validate(result)


def test_rejects_nonexistent_coverage_and_capability_claim():
    result = envelope()
    result.coverage["alex"]["normal_progress"] = CoverageClaim(
        disposition="reaction", reason="Handled", reaction_ids=("fake",)
    )
    with pytest.raises(ValueError, match="unknown reaction"):
        validate(result)
    result.coverage["alex"]["normal_progress"] = CoverageClaim(
        disposition="capability_gap", reason="Missing trigger"
    )
    with pytest.raises(ValueError, match="required capability gap"):
        validate(result)


def test_a_selector_needs_no_silence_candidate():
    # Silence is the runtime's `none`: a selecting reaction lists only what acts.
    result = envelope()
    result.models["alex"] = with_initial(
        UserModel.model_validate(
            {
                "reactions": [
                    {
                        "id": "reply",
                        "on": {"kind": "speech_finished", "speaker": "robot", "heard_by": "alex"},
                        "response": {
                            "mode": "llm_select",
                            "candidates": [
                                {
                                    "id": "reply",
                                    "description": "Addressed greeting",
                                    "actions": [{"kind": "say", "text": "Hi."}],
                                }
                            ],
                        },
                    }
                ]
            }
        )
    )
    validate(result)


def test_binding_must_name_real_unique_authored_action():
    inputs = fixture_inputs()
    result = envelope()
    result.action_bindings = {"opening": "missing"}
    with pytest.raises(ValueError, match="unauthored action"):
        validate_envelope(
            result,
            scene=inputs["scene"],
            episode=inputs["episode"],
            places=inputs["places"],
            doors=inputs["doors"],
            interaction_requirements=None,
            owners=("alex",),
            action_requirements={
                "opening": {"description": "Hi.", "speaker": "alex", "source": "opening"}
            },
        )
    result.action_bindings = {"opening": "initial-instruction-say"}
    validate_envelope(
        result,
        scene=inputs["scene"],
        episode=inputs["episode"],
        places=inputs["places"],
        doors=inputs["doors"],
        interaction_requirements=None,
        owners=("alex",),
        action_requirements={
            "opening": {"description": "Hi.", "speaker": "alex", "source": "opening"}
        },
    )


def test_reference_owner_perception_validation():
    result = envelope()
    result.models["alex"] = with_initial(
        UserModel.model_validate(
            {
                "reactions": [
                    {
                        "id": "reply",
                        "on": {"kind": "speech_finished", "speaker": "robot", "heard_by": "nobody"},
                        "response": {"mode": "fixed", "actions": [{"kind": "say", "text": "Hi."}]},
                    }
                ]
            }
        )
    )
    with pytest.raises(ValueError, match="not in scene"):
        validate(result)


def test_open_door_uses_physical_runtime_resolver():
    from ludius.house.doors import Door

    inputs = fixture_inputs()
    room = SimpleNamespace(anchor=lambda name: SimpleNamespace(at=(0.0, 0.0, 0.0)))
    inputs["places"].room = lambda name: room
    inputs["doors"] = Doors(
        house_key="test",
        leaves=(
            Door(
                id="door-0",
                rooms=("kitchen", "bedroom"),
                approaches={"kitchen": "kitchen/floor-0", "bedroom": "bedroom/floor-0"},
                reachable=("kitchen/floor-0", "bedroom/floor-0"),
                center=(0.5, 0.0, 1.0),
                half=(0.1, 0.5, 1.0),
                yaw=0.0,
                open_z=0.0,
                closed_z=1.57,
            ),
        ),
    )
    inputs["scene"].closed_doors = ("door-0",)
    result = envelope()
    result.models["alex"] = with_initial(
        UserModel.model_validate(
            {
                "reactions": [
                    {
                        "id": "open",
                        "on": {"kind": "robot_knock_finished", "room_id": "bedroom"},
                        "response": {
                            "mode": "fixed",
                            "actions": [{"kind": "open_door", "room_id": "bedroom"}],
                        },
                    }
                ]
            }
        )
    )
    args = dict(
        scene=inputs["scene"],
        episode=inputs["episode"],
        places=inputs["places"],
        doors=inputs["doors"],
        owners=("alex",),
        action_requirements={},
        interaction_requirements=None,
    )
    validate_envelope(result, **args)
    room.anchor = lambda name: SimpleNamespace(at=(10.0, 0.0, 0.0))
    with pytest.raises(ValueError, match=r"no door.*within reach"):
        validate_envelope(result, **args)
    room.anchor = lambda name: SimpleNamespace(at=(0.0, 0.0, 0.0))
    inputs["scene"].closed_doors = ()
    with pytest.raises(ValueError, match="bordering closed door"):
        validate_envelope(result, **args)


def test_required_reactive_behavior_rejects_empty_model():
    inputs = fixture_inputs()
    with pytest.raises(ValueError, match="steer_reply"):
        validate_envelope(
            envelope(),
            scene=inputs["scene"],
            episode=inputs["episode"],
            places=inputs["places"],
            doors=inputs["doors"],
            owners=("alex",),
            action_requirements={},
            interaction_requirements={"steer_reply": "Please bring it."},
        )


@pytest.mark.parametrize(
    ("requirement", "error"),
    [
        (
            {"description": "Different words.", "speaker": "alex", "source": "opening"},
            "exact required text",
        ),
        ({"description": "Hi.", "speaker": "alex", "source": "steer"}, "wrong source"),
        ({"description": "Hi.", "speaker": "someone-else", "source": "opening"}, "wrong owner"),
    ],
)
def test_binding_rejects_existing_id_with_wrong_semantics(requirement, error):
    inputs = fixture_inputs()
    result = envelope()
    result.action_bindings = {"required": "initial-instruction-say"}
    with pytest.raises(ValueError, match=error):
        validate_envelope(
            result,
            scene=inputs["scene"],
            episode=inputs["episode"],
            places=inputs["places"],
            doors=inputs["doors"],
            owners=("alex",),
            interaction_requirements=None,
            action_requirements={"required": requirement},
        )


def test_invalid_runtime_room_is_repairable_value_error():
    inputs = fixture_inputs()

    def room(name):
        raise KeyError(f"no room {name!r} in fixture")

    inputs["places"].room = room
    result = envelope()
    result.models["alex"] = with_initial(
        UserModel.model_validate(
            {
                "reactions": [
                    {
                        "id": "knock",
                        "on": {"kind": "robot_knock_finished", "room_id": "nonexistent"},
                        "response": {
                            "mode": "fixed",
                            "actions": [{"kind": "say", "text": "Hello."}],
                        },
                    }
                ]
            }
        )
    )
    with pytest.raises(ValueError) as caught:
        validate_envelope(
            result,
            scene=inputs["scene"],
            episode=inputs["episode"],
            places=inputs["places"],
            doors=inputs["doors"],
            owners=("alex",),
            action_requirements={},
            interaction_requirements=None,
        )
    assert str(caught.value) == str(KeyError("no room 'nonexistent' in fixture"))


def test_no_stimulus_reports_unavailable_event_without_claiming_coverage():
    result = envelope()
    result.coverage["alex"]["interruption_unheard"] = CoverageClaim(
        disposition="no_stimulus",
        reason="Interrupted speech dispatches no supported stimulus; this episode requires no continuation reaction.",
    )
    validate(result)
    assert not result.coverage["alex"]["interruption_unheard"].reaction_ids


FIXED_INTERACTION = {
    "steer_reply": "Bring the bottle.",
    "never_mind_reply": "Leave it there.",
    "support_replies": ["Open the cabinet first.", "Use the upper shelf."],
}


def reactive_model(texts, owner="alex", mode="fixed"):
    actions = [{"kind": "say", "text": text} for text in texts]
    response = {"mode": "fixed", "actions": actions}
    if mode == "llm_select":
        response = {
            "mode": mode,
            "candidates": [
                {"id": "reply", "description": "A relevant request.", "actions": actions},
            ],
        }
    return UserModel.model_validate(
        {
            "reactions": [
                {
                    "id": f"reply-{owner}",
                    "on": {"kind": "speech_finished", "speaker": "robot", "heard_by": owner},
                    "response": response,
                }
            ]
        }
    )


@pytest.mark.parametrize("mode", ["fixed", "llm_select"])
def test_fixed_interaction_lines_survive_without_evaluation_bindings(mode):
    result = envelope()
    result.models["alex"] = with_initial(
        reactive_model(
            [
                "Bring the bottle.",
                "Leave it there.",
                "Open the cabinet first.",
                "Use the upper shelf.",
            ],
            mode=mode,
        )
    )
    validate(result, FIXED_INTERACTION)


@pytest.mark.parametrize(
    ("slot", "text"),
    [
        ("steer_reply", "Bring the bottle."),
        ("never_mind_reply", "Leave it there."),
        (r"support_replies\[0\]", "Open the cabinet first."),
        (r"support_replies\[1\]", "Use the upper shelf."),
    ],
)
@pytest.mark.parametrize("replacement", [None, "Different words."])
def test_rejects_lost_fixed_interaction_line_without_evaluation_binding(slot, text, replacement):
    lines = [
        "Bring the bottle.",
        "Leave it there.",
        "Open the cabinet first.",
        "Use the upper shelf.",
    ]
    lines.remove(text)
    if replacement is not None:
        lines.append(replacement)
    result = envelope()
    result.models["alex"] = with_initial(reactive_model(lines))
    with pytest.raises(ValueError, match=slot):
        validate(result, FIXED_INTERACTION)


def test_opening_text_does_not_satisfy_required_reactive_line():
    result = envelope()
    result.models["alex"] = with_initial(reactive_model(["Other words."]))
    with pytest.raises(ValueError, match="steer_reply"):
        validate(result, {"steer_reply": "Hi."})


def test_other_character_cannot_supply_required_reactive_line():
    inputs = fixture_inputs()
    inputs["scene"].people["sam"] = SimpleNamespace(place="kitchen", at="floor-0")
    result = envelope()
    result.models["alex"] = with_initial(reactive_model(["Other words."]))
    result.models["sam"] = reactive_model(["Bring the bottle."], owner="sam")
    result.coverage["sam"] = result.coverage["alex"].copy()
    with pytest.raises(ValueError, match="steer_reply"):
        validate_envelope(
            result,
            scene=inputs["scene"],
            episode=inputs["episode"],
            places=inputs["places"],
            doors=inputs["doors"],
            owners=("alex", "sam"),
            action_requirements={},
            interaction_requirements={"steer_reply": "Bring the bottle."},
        )


def with_initial(model):
    initial = runtime_models(initial_models("alex", "Hi."))["alex"]
    return model.model_copy(update={"reactions": (*model.reactions, *initial.reactions)})
