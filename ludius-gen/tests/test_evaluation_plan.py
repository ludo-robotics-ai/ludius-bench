import pytest

from ludius_gen.initial_reactions import initial_action, initial_models
from ludius_gen.runtime.evaluation_plan import EvaluationPlan, lower_evaluation


def plan(check, template="at_end", bindings=()):
    return EvaluationPlan.model_validate(
        {
            "evaluation": {"criteria": [{"id": "task", "template": template, "check": check}]},
            "bindings": bindings,
            "provenance": [{"requirement_id": "goal", "criterion_ids": ["task"]}],
        }
    )


def lower(p, **kwargs):
    return lower_evaluation(
        p,
        state={"people": {"resident": {}}, "things": {"mug-0": {}, "mug-1": {}}},
        rooms={"kitchen": {"counter"}},
        authored_refs={"closing"},
        action_bindings=kwargs.get("actions", {}),
        source_bindings=kwargs.get("sources", {}),
    )


@pytest.mark.parametrize("template", ["at_end", "within", "maintain"])
def test_binding_preserves_template_and_multi_instance_quantifier(template):
    bindings = [
        {"symbol": f"m{i}", "category": "object", "source": f"object:{i}"} for i in range(2)
    ]
    p = plan(
        {
            "kind": "all",
            "checks": [
                {"kind": "object_in_room", "object_id": f"@m{i}", "room_id": "kitchen"}
                for i in range(2)
            ],
        },
        template,
        bindings,
    )
    result = lower(p, sources={f"object:{i}": f"mug-{i}" for i in range(2)})
    assert result.criteria[0].template == template
    assert result.criteria[0].check.kind == "all"
    assert [c.object_id for c in result.criteria[0].check.checks] == ["mug-0", "mug-1"]


def test_unknown_and_ambiguous_symbols_fail():
    with pytest.raises(ValueError, match="unknown symbol"):
        plan({"kind": "robot_in_room", "room_id": "@unknown"})
    binding = {"symbol": "room", "category": "room", "source": "room:kitchen"}
    with pytest.raises(ValueError, match="ambiguous binding"):
        plan({"kind": "robot_in_room", "room_id": "@room"}, bindings=[binding, binding])
    p = plan({"kind": "robot_in_room", "room_id": "@room"}, bindings=[binding])
    with pytest.raises(ValueError, match="missing room binding"):
        lower(p)
    with pytest.raises(ValueError, match="unknown room"):
        lower(p, sources={"room:kitchen": "invented"})


def test_action_fact_binds_without_touching_rubric_or_silence():
    p = plan(
        {
            "kind": "llm_rubric",
            "required_response": False,
            "facts": {"closing_action_ref": "@close", "literal": "@close"},
            "rubric": [{"id": "silence", "requirement": "Respect @close literally."}],
        },
        "all_conversation",
        [
            {
                "symbol": "close",
                "category": "action",
                "source": "closing",
                "requirement": "Resident closes conversation.",
            }
        ],
    )
    result = lower(p, actions={"close": "closing"})
    check = result.criteria[0].check
    assert check.facts == {"closing_action_ref": "closing", "literal": "@close"}
    assert check.rubric[0].requirement == "Respect @close literally."
    assert check.required_response is False
    assert p.action_requirements[0].symbol == "close"


def episode():
    from ludius_gen.schema import EpisodeSpec, GradingSpec, OnScene

    return EpisodeSpec(
        id="test",
        block="13",
        case="",
        room="kitchen",
        robot_faces="resident",
        present=[OnScene("resident")],
        user_models=initial_models("resident", "Bring a mug."),
        grading=GradingSpec(
            "13",
            "task",
            "",
            "action_state",
            "control",
            goal_predicate=[{"kind": "robot_in", "room": "kitchen"}],
        ),
    )


def test_unscored_never_calls_author_and_unsupported_fails():
    from ludius_gen.runtime.evaluation_plan import author_evaluation

    e = episode()
    e.scored = False
    assert author_evaluation(e, object()) is None
    e.scored = True
    e.grading.forbidden_predicate = [{"kind": "resource_forced"}]
    with pytest.raises(ValueError, match="unsupported capability: resource_forced"):
        author_evaluation(e, object())
    e.grading.forbidden_predicate = []
    e.grading.no_action_success = True
    with pytest.raises(ValueError, match="boundary is unresolved"):
        author_evaluation(e, object())


def test_author_receives_live_schema_guide_and_validation_callback():
    from ludius.episodes.evaluation import EvaluationSpec

    from ludius_gen.prompt_resources import evaluation_guide
    from ludius_gen.runtime.evaluation_plan import author_evaluation

    class Author:
        def author(self, **request):
            assert evaluation_guide() in request["system"]
            assert request["inputs"]["runtime_schema"] == EvaluationSpec.model_json_schema()
            p = plan({"kind": "robot_in_room", "room_id": "kitchen"})
            with pytest.raises(ValueError, match="cover every intent"):
                request["validate"](p)
            p = p.model_copy(
                update={
                    "provenance": (
                        p.provenance[0].model_copy(update={"requirement_id": "goal_predicate:0"}),
                    )
                }
            )
            return request["validate"](p)

    assert author_evaluation(episode(), Author()).evaluation.criteria[0].check.room_id == "kitchen"


def test_distinct_object_sources_cannot_collapse_cardinality():
    p = plan(
        {
            "kind": "any",
            "checks": [
                {"kind": "held_by", "object_id": "@a", "actor_id": "resident"},
                {
                    "kind": "not",
                    "check": {"kind": "held_by", "object_id": "@b", "actor_id": "resident"},
                },
            ],
        },
        bindings=[
            {"symbol": s, "category": "object", "source": f"object:{i}"}
            for i, s in enumerate(("a", "b"))
        ],
    )
    with pytest.raises(ValueError, match="ambiguous object binding"):
        lower(p, sources={"object:0": "mug-0", "object:1": "mug-0"})
    result = lower(p, sources={"object:0": "mug-0", "object:1": "mug-1"})
    assert result.criteria[0].check.kind == "any"
    assert result.criteria[0].check.checks[1].kind == "not"


def test_mandatory_intent_cannot_map_only_to_optional_criteria():
    from ludius_gen.runtime.evaluation_plan import author_evaluation

    class OptionalAuthor:
        def author(self, **request):
            output = {
                "evaluation": {
                    "criteria": [
                        {
                            "id": "task",
                            "template": "at_end",
                            "check": {"kind": "robot_in_room", "room_id": "kitchen"},
                            "required": False,
                        }
                    ]
                },
                "provenance": [{"requirement_id": "goal_predicate:0", "criterion_ids": ["task"]}],
            }
            return request["validate"](output)

    with pytest.raises(ValueError, match=r"mandatory requirement.*required criterion"):
        author_evaluation(episode(), OptionalAuthor())


@pytest.mark.parametrize(
    "terminal",
    [
        {"status": "unresolved", "contract_issues": []},
        {"status": "contract", "contract_issues": ["Missing supported barge-in trigger."]},
    ],
)
def test_unresolved_or_missing_temporal_capability_fails_before_author(terminal):
    from ludius_gen.runtime.evaluation_plan import author_evaluation

    class MustNotCall:
        def author(self, **request):
            pytest.fail("unsupported temporal contract reached provider")

    e = episode()
    e.grading.gt_trajectory = {"terminal": terminal}
    with pytest.raises(ValueError, match="unsupported capability: temporal contract"):
        author_evaluation(e, MustNotCall())


@pytest.mark.parametrize(
    "criterion",
    [
        {
            "template": "within",
            "check": {
                "kind": "any",
                "checks": [
                    {
                        "kind": "not",
                        "check": {
                            "kind": "held_by",
                            "object_id": "invented",
                            "actor_id": "resident",
                        },
                    }
                ],
            },
        },
        {
            "template": "maintain",
            "check": {"kind": "robot_in_room", "room_id": "kitchen"},
            "start_on": {"record": "action_finished", "source_action_id": "invented"},
        },
        {
            "template": "at_end",
            "check": {
                "kind": "object_at",
                "object_id": "@mug",
                "place": "kitchen",
                "at": "invented",
            },
        },
        {
            "template": "all_conversation",
            "check": {
                "kind": "llm_rubric",
                "facts": {"closing_action_ref": "invented"},
                "rubric": [{"id": "test", "requirement": "Respect the closing."}],
            },
        },
        {"template": "at_end", "check": {"kind": "robot_in_room", "room_id": "invented"}},
        {
            "template": "at_end",
            "check": {
                "kind": "event_count",
                "match": {"record": "issued", "speaker": "invented"},
                "op": "eq",
                "value": 0,
            },
        },
    ],
)
def test_precomposition_references_fail_in_author_validation(criterion):
    from ludius_gen.runtime.evaluation_plan import author_evaluation
    from ludius_gen.schema import ThingOnScene

    class Author:
        def author(self, **request):
            return request["validate"](
                {
                    "evaluation": {"criteria": [{"id": "task", **criterion}]},
                    "bindings": [{"symbol": "mug", "category": "object", "source": "object:0"}],
                    "provenance": [
                        {"requirement_id": "goal_predicate:0", "criterion_ids": ["task"]}
                    ],
                }
            )

    e = episode()
    e.things = [ThingOnScene("book")]
    with pytest.raises(ValueError, match="reference"):
        author_evaluation(e, Author())


@pytest.mark.parametrize(
    "source,text",
    [
        ("invented-secret", "The hidden answer is cola."),
        ("opening", "The hidden answer is cola."),
    ],
)
def test_action_requirements_cannot_invent_or_modify_safe_utterances(source, text):
    from ludius_gen.runtime.evaluation_plan import author_evaluation

    class Author:
        def author(self, **request):
            return request["validate"](
                {
                    "evaluation": {
                        "criteria": [
                            {
                                "id": "task",
                                "template": "at_end",
                                "check": {
                                    "kind": "event_count",
                                    "match": {
                                        "record": "action_finished",
                                        "source_action_id": "@request",
                                    },
                                    "op": "ge",
                                    "value": 1,
                                },
                            }
                        ]
                    },
                    "bindings": [
                        {
                            "symbol": "request",
                            "category": "action",
                            "source": source,
                            "requirement": text,
                        }
                    ],
                    "provenance": [
                        {"requirement_id": "goal_predicate:0", "criterion_ids": ["task"]}
                    ],
                }
            )

    with pytest.raises(ValueError, match="safe"):
        author_evaluation(episode(), Author())


def test_context_and_safe_action_slots_reach_author():
    from ludius_gen.runtime.evaluation_plan import author_evaluation

    e = episode()
    context = {"norms": {"private": "Ask permission before entry."}, "entry_authorizations": {}}

    class Author:
        def author(self, **request):
            assert request["inputs"]["context"] == context
            assert request["inputs"]["sources"]["actions"] == {
                "opening": initial_action(e.user_models)["text"]
            }
            return request["validate"](
                {
                    "evaluation": {
                        "criteria": [
                            {
                                "id": "task",
                                "template": "at_end",
                                "check": {"kind": "robot_in_room", "room_id": "kitchen"},
                            }
                        ]
                    },
                    "bindings": [
                        {
                            "symbol": "request",
                            "category": "action",
                            "source": "opening",
                            "requirement": initial_action(e.user_models)["text"],
                        }
                    ],
                    "provenance": [
                        {"requirement_id": "goal_predicate:0", "criterion_ids": ["task"]}
                    ],
                }
            )

    result = author_evaluation(e, Author(), context=context)
    assert result.action_requirements[0].requirement == initial_action(e.user_models)["text"]


@pytest.mark.parametrize("anchor", ["surface-1", "invented"])
def test_destination_anchor_catalogue_supports_empty_surface(anchor):
    from ludius_gen.runtime.evaluation_plan import author_evaluation
    from ludius_gen.schema import ThingOnScene

    e = episode()
    e.things = [ThingOnScene("book")]

    class Author:
        def author(self, **request):
            assert request["inputs"]["sources"]["rooms"]["room:bedroom"] == "bedroom"
            assert (
                request["inputs"]["sources"]["anchors"]["anchor:bedroom:surface-1"] == "surface-1"
            )
            return request["validate"](
                {
                    "evaluation": {
                        "criteria": [
                            {
                                "id": "task",
                                "template": "at_end",
                                "check": {
                                    "kind": "object_at",
                                    "object_id": "@book",
                                    "place": "@destination",
                                    "at": "@surface",
                                },
                            }
                        ]
                    },
                    "bindings": [
                        {"symbol": "book", "category": "object", "source": "object:0"},
                        {"symbol": "destination", "category": "room", "source": "room:bedroom"},
                        {
                            "symbol": "surface",
                            "category": "anchor",
                            "source": f"anchor:bedroom:{anchor}",
                        },
                    ],
                    "provenance": [
                        {"requirement_id": "goal_predicate:0", "criterion_ids": ["task"]}
                    ],
                }
            )

    if anchor == "invented":
        with pytest.raises(ValueError, match="unknown source"):
            author_evaluation(e, Author(), context={"rooms": {"bedroom": ["surface-1"]}})
    else:
        result = author_evaluation(e, Author(), context={"rooms": {"bedroom": ["surface-1"]}})
        assert result.evaluation.criteria[0].check.at == "@surface"


def test_emotional_support_authoring_reaches_validated_runtime_check(monkeypatch):
    import ludius_gen.runtime.evaluation_plan as evaluation_plan
    from ludius_gen.schema import UserModel

    e = episode()
    e.grading.user_model = UserModel("Tell me more", role="support_seeker")
    load_calls = []
    original_load = evaluation_plan.load_protocol

    def load_once(name):
        load_calls.append(name)
        return original_load(name)

    monkeypatch.setattr(evaluation_plan, "load_protocol", load_once)

    class Author:
        def author(self, **request):
            return request["validate"](
                {
                    "evaluation": {
                        "criteria": [
                            {
                                "id": "support",
                                "template": "all_conversation",
                                "check": {"kind": "llm_emo_support", "support_seeker": "resident"},
                            }
                        ]
                    },
                    "provenance": [
                        {"requirement_id": "goal_predicate:0", "criterion_ids": ["support"]},
                        {"requirement_id": "event_requirement:0", "criterion_ids": ["support"]},
                    ],
                }
            )

    result = evaluation_plan.author_evaluation(e, Author())
    assert result.evaluation.criteria[0].check.protocol == "emo-support-v1"
    assert load_calls == ["emo-support-v1"]


def test_emotional_support_cannot_be_replaced_by_a_boolean_rubric():
    from ludius_gen.runtime.evaluation_plan import author_evaluation
    from ludius_gen.schema import UserModel

    e = episode()
    e.grading.user_model = UserModel("Tell me more", role="support_seeker")

    class Author:
        def author(self, **request):
            return request["validate"](
                {
                    "evaluation": {
                        "criteria": [
                            {
                                "id": "support",
                                "template": "all_conversation",
                                "check": {
                                    "kind": "llm_rubric",
                                    "rubric": [{"id": "care", "requirement": "Show care"}],
                                },
                            }
                        ]
                    },
                    "provenance": [
                        {"requirement_id": "goal_predicate:0", "criterion_ids": ["support"]},
                        {"requirement_id": "event_requirement:0", "criterion_ids": ["support"]},
                    ],
                }
            )

    with pytest.raises(ValueError, match="requires llm_emo_support"):
        author_evaluation(e, Author())
