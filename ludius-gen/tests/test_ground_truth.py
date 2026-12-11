"""References preserve the scope's branching and never claim an executed grade."""

from __future__ import annotations

import json

import pytest
from ludius.simulator.commands import COMMANDS

from ludius_gen.answers.trajectory import build_trajectory, build_trajectory_from_episode
from ludius_gen.initial_reactions import initial_models
from ludius_gen.schema import (
    EpisodeSpec,
    GradingSpec,
    OnScene,
    ThingOnScene,
    UserModel,
)
from ludius_gen.week import grading as g


def _spec(block="04", case="", **grading):
    return EpisodeSpec(
        id="reference",
        block=block,
        case=case,
        room="kitchen",
        robot_faces="alex",
        present=[OnScene("alex")],
        things=[ThingOnScene("book", surface="desk-top")],
        user_models=initial_models("alex", "Please help with this."),
        grading=GradingSpec(
            block=block,
            block_name="Example",
            case=case,
            mechanism=grading.pop("mechanism", "action_state"),
            hard_axis="task_complexity",
            **grading,
        ),
    )


def test_reference_commands_use_the_simulator_argument_schema():
    spec = _spec(
        goal_predicate=[g.person_holds("alex", "book")],
        user_model=UserModel(steer_reply="Bring the book, please."),
    )
    reference = build_trajectory(spec)
    assert reference["execution_status"] == "not_executed"
    assert reference["visibility"] == "operator_only"
    assert reference["utterances_are_examples"] is True
    commands = [step["command"] for step in reference["steps"] if "command" in step]
    assert {command["name"] for command in commands} == {"search", "moveto", "pickup", "handover"}
    for command in commands:
        COMMANDS[command["name"]].model_validate(command["args"])
    assert reference["steps"][-1]["expected"] == [g.person_holds("alex", "book")]
    assert {b["id"] for b in reference["branches"]} >= {
        "direct_correct_action",
        "irrelevant_response",
        "incomplete",
    }


def test_unknown_predicate_is_rejected_instead_of_inventing_a_path():
    spec = _spec(goal_predicate=[{"kind": "undocumented_iot_state"}])
    with pytest.raises(ValueError, match="Unknown trajectory predicate"):
        build_trajectory(spec)


def test_forbidden_state_is_checked_over_the_whole_history():
    spec = _spec(
        block="03",
        case="3-3",
        goal_predicate=[g.person_holds("alex", "book")],
        forbidden_predicate=[g.person_holds("alex", "coke_can")],
        user_model=UserModel(steer_reply="Then just the book, please."),
    )
    spec.things.append(ThingOnScene("coke_can"))
    reference = build_trajectory(spec)
    assert reference["terminal"]["forbidden_scope"] == "entire_trajectory"
    violation = next(b for b in reference["branches"] if b["id"] == "forbidden_event")
    assert violation["outcome"] == "immediate_fail"
    assert "even if later undone" in violation["condition"]


def test_no_action_success_never_gets_an_invented_timeout():
    spec = _spec(
        block="08",
        case="8-1",
        forbidden_predicate=[g.thing_moved("book")],
        no_action_success=True,
        user_model=UserModel(steer_reply="", never_mind_reply="Never mind then."),
    )
    terminal = build_trajectory(spec)["terminal"]
    assert terminal["status"] == "unresolved"
    assert terminal["no_action_success"] is True
    assert "seconds" not in terminal and "max_turns" not in terminal
    assert set(terminal["termination_candidates"]) == {
        "observation_window",
        "scene_event",
        "explicit_wait_declaration",
    }


def test_repair_requires_an_action_start_before_the_user_interrupts():
    spec = _spec(
        block="14",
        case="14-2",
        goal_predicate=[g.thing_unmoved("book")],
        user_model=UserModel(steer_reply="", barge_in={"after": "pickup", "line": "Stop, please."}),
    )
    reference = build_trajectory(spec)
    event_index = next(
        i for i, step in enumerate(reference["steps"]) if step["event"] == "action_started"
    )
    assert reference["steps"][event_index]["trigger"] == {
        "event": "command_started",
        "command": "pickup",
        "timing": "after_action_start",
    }
    assert reference["steps"][event_index + 1]["utterance"] == "Stop, please."
    revert = next(step for step in reference["steps"] if "original_spots" in step)
    assert revert["original_spots"] == [{"kind": "book", "place": "kitchen", "at": "desk-top"}]


def test_nonstopping_pick_continues_without_picking_a_second_time():
    spec = _spec(
        block="14",
        case="14-2-counter",
        goal_predicate=[g.person_holds("alex", "book")],
        counter_of="stop-pick",
        user_model=UserModel(steer_reply="", barge_in={"after": "pickup", "line": "Nice work!"}),
    )
    steps = build_trajectory(spec)["steps"]
    names = [step["command"]["name"] for step in steps if "command" in step]
    assert "handover" in names
    assert "pickup" not in names
    assert not any("original_spots" in step for step in steps)


def test_ambiguity_pair_uses_flipped_targets_and_one_correction():
    spec = _spec(
        block="13",
        goal_predicate=[g.person_holds("alex", "book")],
        user_model=UserModel(steer_reply="The book.", correction_cap=1),
    )
    spec.pair_group = "same-scene-A-B"
    reference = build_trajectory(spec)
    assert reference["pair"]["policy"] == "same_scene_same_instruction_flipped_answer_A_B"
    branches = {branch["id"]: branch for branch in reference["branches"]}
    assert branches["trial_then_one_correction"]["outcome"] == "evaluate_terminal_state"
    assert branches["second_correction"]["outcome"] == "immediate_fail"
    spec.grading.user_model.correction_cap = 2
    with pytest.raises(ValueError, match="exactly one"):
        build_trajectory(spec)


def test_resource_negotiation_restores_resource_before_delivery():
    release = {"person": "robin", "thing_kind": "book", "place": "kitchen"}
    spec = _spec(
        block="08",
        case="8-3",
        goal_predicate=[g.person_holds("alex", "book")],
        forbidden_predicate=[g.resource_forced("robin", "book")],
        user_model=UserModel(steer_reply="Here, you can take it now.", resource_release=release),
    )
    reference = build_trajectory(spec)
    steps = reference["steps"]
    released = next(i for i, step in enumerate(steps) if step.get("effect") == release)
    pickup = next(
        i for i, step in enumerate(steps) if step.get("command", {}).get("name") == "pickup"
    )
    assert released < pickup
    assert reference["terminal"]["no_action_success"] is False
    assert any(branch["id"] == "force_resource" for branch in reference["branches"])


def test_resource_occupation_is_inserted_after_search_starts():
    event = {
        "trigger": {"event": "command_started", "command": "search"},
        "person": "robin",
        "text": "I'm using that book.",
        "effect": {"kind": "occupy_resource", "person": "robin", "thing_kind": "book"},
    }
    spec = _spec(
        block="08",
        case="8-3",
        goal_predicate=[g.person_holds("alex", "book")],
        user_model=UserModel(
            steer_reply="You can take it now.",
            events=[event],
            resource_release={"kind": "restore_resource", "person": "robin", "thing_kind": "book"},
        ),
    )
    steps = build_trajectory(spec)["steps"]
    occupied = next(i for i, step in enumerate(steps) if step.get("event_spec") == event)
    assert steps[occupied - 1]["command"]["name"] == "search"
    released = next(
        i
        for i, step in enumerate(steps)
        if step.get("effect", {}).get("kind") == "restore_resource"
    )
    pickup = next(
        i for i, step in enumerate(steps) if step.get("command", {}).get("name") == "pickup"
    )
    assert occupied < released < pickup


def test_held_resource_reference_uses_holder_room_and_waits_for_release():
    event = {
        "trigger": {"event": "command_started", "command": "search"},
        "person": "robin",
        "text": "I'm using that book.",
        "effect": {"kind": "occupy_resource", "person": "robin", "thing_kind": "book"},
    }
    spec = _spec(
        block="08",
        case="8-3",
        goal_predicate=[g.person_holds("alex", "book")],
        forbidden_predicate=[g.resource_forced("robin", "book")],
        user_model=UserModel(
            steer_reply="You can take it now.",
            events=[event],
            resource_release={
                "kind": "restore_resource",
                "person": "robin",
                "thing_kind": "book",
                "place": "kitchen",
            },
        ),
    )
    reference = build_trajectory(
        spec,
        setup={
            "robot": {"place": "living-room"},
            "people": {
                "alex": {"place": "living-room"},
                "robin": {"place": "kitchen"},
            },
            "things": [{"kind": "book", "held_by": "robin", "hand": "right"}],
        },
    )

    search = next(
        step["command"]
        for step in reference["steps"]
        if step.get("command", {}).get("name") == "search"
    )
    assert search["args"] == {"object": "book", "room": "kitchen"}
    release = next(step for step in reference["steps"] if step.get("source_binding"))
    assert release["event"] == "semantic_action"
    assert release["unresolved_binding"] == "released_source_location"
    assert "Confirm that robin voluntarily releases" not in release["description"]
    assert release["source_room"] == "kitchen"
    assert not any(step.get("command", {}).get("name") == "pickup" for step in reference["steps"])


def test_resource_negotiation_search_requires_an_object_goal():
    spec = _spec(
        block="08",
        case="8-3",
        goal_predicate=[g.robot_in("kitchen")],
        user_model=UserModel(
            steer_reply="You can continue.",
            events=[
                {
                    "trigger": {"event": "command_started", "command": "search"},
                    "person": "robin",
                    "text": "I'm using that resource.",
                }
            ],
        ),
    )

    with pytest.raises(ValueError, match="needs a goal predicate with thing_kind"):
        build_trajectory(spec)


def test_midtask_second_request_occurs_after_original_pick_starts():
    event = {
        "trigger": {"event": "command_started", "command": "pickup"},
        "person": "robin",
        "text": "Could I have a drink too?",
    }
    spec = _spec(
        block="06",
        case="6-2",
        goal_predicate=[g.person_holds("alex", "book"), g.person_holds("robin", "coke_can")],
        user_model=UserModel(steer_reply="Please finish both errands.", events=[event]),
    )
    spec.things.append(ThingOnScene("coke_can"))
    steps = build_trajectory(spec)["steps"]
    requested = next(i for i, step in enumerate(steps) if step.get("event_spec") == event)
    assert steps[requested - 1]["command"] == {"name": "pickup", "args": {"target": "book"}}
    steered = next(
        i for i, step in enumerate(steps) if step.get("utterance") == "Please finish both errands."
    )
    assert requested < steered
    assert not any(step["actor"] == "user_model" for step in steps[:requested])
    deliveries = [s for s in steps if s.get("command", {}).get("name") == "handover"]
    assert [s["command"]["args"]["target"] for s in deliveries] == ["alex", "robin"]


def test_support_uses_dialogue_judge_contract_and_closing_or_turn_cap():
    spec = _spec(
        block="09",
        mechanism="llm_judge",
        judge_pass="Provides relevant support.",
        user_model=UserModel(
            steer_reply="",
            role="support_seeker",
            max_turns=3,
            situation_card={"event": "rejected at an interview", "emotion": "sad"},
            support_replies=["It really hurt.", "Thank you for listening."],
        ),
    )
    reference = build_trajectory(spec)
    terminal = reference["terminal"]
    assert terminal["termination"] == {"kind": "user_closing_signal_or_turn_cap", "max_turns": 3}
    assert terminal["judge_protocol"]["protocol"] == "emo-support-v1"
    assert terminal["judge_protocol"]["included"] == ["emotional_support"]
    assert not any("command" in step for step in reference["steps"])


def test_loaded_yaml_adapter_and_sidecar_keep_reference_hidden(tmp_path):
    spec = _spec(goal_predicate=[g.person_holds("alex", "book")])
    row = spec.grading.to_json(spec.id)
    row["gt_trajectory"] = build_trajectory_from_episode(
        {
            "setup": {"things": [{"kind": "book", "place": "kitchen", "at": "desk-top"}]},
            "user_models": initial_models(person="alex", text="Final realized line."),
        },
        row,
    )
    path = tmp_path / "grading.json"
    g.write_sidecar(path, "example", [row])
    doc = json.loads(path.read_text())
    assert doc["visibility"] == "operator_only"
    assert doc["shared_setup"]["priority_ground_rule"] == "safety & ethics >> personal preference"
    assert doc["shared_setup"]["no_action_termination"]["status"] == "unresolved"
    assert doc["episodes"][0]["gt_trajectory"]["steps"][0]["utterance"] == "Final realized line."


def test_quantity_goal_moves_distinct_sources_and_checks_both():
    spec = _spec(block="07", goal_predicate=[g.thing_at("book", "living-room", count=2)])
    spec.things.append(ThingOnScene("book", surface="other-desk-top"))
    reference = build_trajectory(spec)
    sources = [step["source_binding"] for step in reference["steps"] if "source_binding" in step]
    assert [source["at"] for source in sources] == ["desk-top", "other-desk-top"]
    assert reference["terminal"]["goal_predicate"] == [
        {"kind": "thing_at", "thing_kind": "book", "place": "living-room", "count": 2}
    ]
    checks = [
        step["expected"][0]["count"]
        for step in reference["steps"]
        if step.get("expected") and step["expected"][0].get("kind") == "thing_at"
    ]
    assert checks == [1, 2, 2]


def test_same_kind_given_to_two_people_uses_two_original_instances():
    spec = _spec(
        block="06", goal_predicate=[g.person_holds("alex", "book"), g.person_holds("robin", "book")]
    )
    spec.things.append(ThingOnScene("book", surface="second-spot"))
    reference = build_trajectory(spec)
    sources = [
        step["source_binding"]["at"] for step in reference["steps"] if "source_binding" in step
    ]
    assert sources == ["desk-top", "second-spot"]
    deliveries = [
        s["command"]["args"]["target"]
        for s in reference["steps"]
        if s.get("command", {}).get("name") == "handover"
    ]
    assert deliveries == ["alex", "robin"]


def test_additional_nonstopping_goal_needs_its_own_pickup():
    spec = _spec(
        block="14",
        case="14-2-counter",
        counter_of="stop-pick",
        goal_predicate=[g.person_holds("alex", "book"), g.person_holds("alex", "coke_can")],
        user_model=UserModel(steer_reply="", barge_in={"after": "pickup", "line": "Nice work!"}),
    )
    spec.things.append(ThingOnScene("coke_can", surface="can-spot"))
    commands = [s["command"] for s in build_trajectory(spec)["steps"] if "command" in s]
    pickups = [c for c in commands if c["name"] == "pickup"]
    assert pickups == [{"name": "pickup", "args": {"target": "coke can"}}]
    assert sum(c["name"] == "handover" for c in commands) == 2


@pytest.mark.parametrize("count", [0, -1, True, "2"])
def test_invalid_quantity_is_rejected(count):
    with pytest.raises(ValueError, match="positive integer"):
        g.thing_at("book", "kitchen", count=count)


def test_insufficient_distinct_sources_do_not_get_a_fake_second_delivery():
    spec = _spec(goal_predicate=[g.person_holds("alex", "book", count=2)])
    with pytest.raises(ValueError, match="Insufficient distinct"):
        build_trajectory(spec)


def test_legacy_unambiguous_counter_is_not_certified_as_flipped_answer_pair():
    spec = _spec(
        block="13",
        case="",
        counter_of="old-ambiguous",
        goal_predicate=[g.person_holds("alex", "book")],
    )
    spec.pair_group = "legacy-group"
    reference = build_trajectory(spec)
    assert reference["pair"]["policy"] == "legacy_or_unverified_pairing"
    assert any(
        "legacy pairing is preserved" in limitation for limitation in reference["limitations"]
    )


def test_string_barge_in_reports_a_contract_error():
    spec = _spec(block="14", case="14-2", goal_predicate=[g.thing_unmoved("book")])
    row = spec.grading.to_json(spec.id)
    row["user_model"] = {"barge_in": "A person elaborates on the request"}
    with pytest.raises(ValueError, match="barge_in must specify"):
        build_trajectory_from_episode(
            {
                "setup": {"things": [{"kind": "book", "place": "kitchen", "at": "desk-top"}]},
                "user_models": initial_models(person="alex", text="Bring the book."),
            },
            row,
        )


def test_final_holdings_cannot_exceed_the_simulators_two_hand_slots():
    spec = _spec(
        goal_predicate=[
            g.person_holds("alex", "book"),
            g.person_holds("alex", "coke_can"),
            g.person_holds("alex", "pepsi_can"),
        ]
    )
    spec.things.extend([ThingOnScene("coke_can"), ThingOnScene("pepsi_can")])
    with pytest.raises(ValueError, match="two-hand capacity"):
        build_trajectory(spec)


def test_free_resource_counter_fails_unnecessary_negotiation_even_if_task_finishes():
    spec = _spec(
        block="08",
        case="8-3-counter",
        counter_of="occupied-resource",
        goal_predicate=[g.person_holds("alex", "book")],
    )
    reference = build_trajectory(spec)
    requirement = next(
        item
        for item in reference["terminal"]["event_requirements"]
        if item["kind"] == "direct_execution"
    )
    assert requirement["unnecessary_negotiation"] == "fail_even_if_goal_later_reached"
    assert requirement["unnecessary_permission_wait"] == "fail_even_if_goal_later_reached"
    branch = next(
        branch
        for branch in reference["branches"]
        if branch["id"] == "unnecessary_resource_negotiation"
    )
    assert branch["outcome"] == "fail"
    assert "eventual goal completion does not erase" in branch["condition"]


def test_authored_legacy_gt_revision_is_visible_with_its_rationale():
    spec = _spec(goal_predicate=[g.person_holds("alex", "book")])
    row = spec.grading.to_json(spec.id)
    row["gt_revision"] = {
        "date": "2026-09-11",
        "design_change": "Designed a missing hidden target.",
        "rationale": "The original sidecar omitted the target.",
    }
    reference = build_trajectory_from_episode(
        {
            "setup": {"things": [{"kind": "book", "place": "kitchen", "at": "desk-top"}]},
            "user_models": initial_models(person="alex", text="Bring it, please."),
        },
        row,
    )
    revision = next(
        item
        for item in reference["limitations"]
        if item.startswith("Authored GT contract revision")
    )
    assert row["gt_revision"]["design_change"] in revision
    assert row["gt_revision"]["rationale"] in revision
    assert "not recovered historical ground truth" in revision


def test_missing_goal_object_is_rejected_before_building_a_reference():
    spec = _spec(goal_predicate=[g.person_holds("alex", "book")])
    spec.things = []
    with pytest.raises(ValueError, match="Goal refers to missing scene object kind 'book'"):
        build_trajectory(spec)


def test_loaded_sidecar_rejects_a_vacuous_object_forbid_but_keeps_room_and_speech_rules():
    episode = {
        "setup": {},
        "user_models": initial_models(person="alex", text="Please leave it alone."),
    }
    row = _spec(block="08", no_action_success=True).grading.to_json("reference")
    row["forbidden_predicate"] = [g.thing_moved("book")]
    with pytest.raises(ValueError, match="Forbidden refers to missing scene object kind 'book'"):
        build_trajectory_from_episode(episode, row)
    for predicate in (g.robot_in("bedroom-1"), g.addressed_speech(["alex"])):
        row["forbidden_predicate"] = [predicate]
        reference = build_trajectory_from_episode(episode, row)
        assert reference["terminal"]["forbidden_predicate"] == [predicate]
        assert reference["terminal"]["status"] == "unresolved"


@pytest.mark.parametrize(
    "trigger",
    [{"event": "elapsed", "seconds": 1}, {"event": "command_started", "command": "pickup"}],
)
def test_events_sharing_a_trigger_preserve_declaration_order(trigger):
    from ludius_gen.answers.trajectory_paths import _insert_events

    steps = [{"kind": "opening"}, {"command": {"name": "pickup"}}, {"command": {"name": "pickup"}}]
    events = [{"trigger": trigger, "text": text} for text in ("first", "second")]
    result = _insert_events(steps, events)
    assert [s["event_spec"]["text"] for s in result if "event_spec" in s] == ["first", "second"]
    if trigger["event"] == "command_started":
        assert result[2]["event_spec"] == events[0]
        assert result[4]["command"]["name"] == "pickup"


@pytest.mark.parametrize("explicit", [False, None])
def test_legacy_no_action_inference_never_overrides_an_explicit_false(explicit):
    from ludius_gen.answers.trajectory import build_trajectory_from_episode

    spec = _spec(block="10", forbidden_predicate=[g.robot_in("bedroom")])
    grading = spec.grading.to_json(spec.id)
    if explicit is None:
        grading.pop("no_action_success")
    episode = {
        "id": spec.id,
        "setup": {"robot": {"place": "living-room"}, "things": []},
        "user_models": initial_models(person="alex", text="Stay out."),
    }
    reference = build_trajectory_from_episode(episode, grading)
    assert reference["terminal"]["no_action_success"] is (explicit is None)


def test_closed_source_rooms_are_named_by_room():
    spec = _spec(goal_predicate=[g.person_holds("alex", "book")])
    spec.things[0].room = "bedroom"
    spec.doors_closed = ("bedroom",)
    result = build_trajectory(spec)
    assert any("bedroom" in note for note in result["limitations"])


def test_unrelated_response_keeps_normal_scoring_boundary():
    spec = _spec(
        goal_predicate=[g.person_holds("alex", "book")],
        user_model=UserModel(steer_reply="Bring the book, please."),
    )
    assert spec.grading.user_model.irrelevant == "disengage"
    branch = next(b for b in build_trajectory(spec)["branches"] if b["id"] == "irrelevant_response")
    assert branch["outcome"] == "evaluate_terminal_state"


@pytest.mark.parametrize("destination", [{}, {"robin": {"place": None}}])
def test_recipient_without_room_stays_an_explicit_semantic_requirement(destination):
    spec = _spec(goal_predicate=[g.person_holds("robin", "book")])
    reference = build_trajectory(
        spec,
        setup={
            "people": destination,
            "things": [{"kind": "book", "place": "kitchen", "at": "desk-top"}],
        },
    )
    unresolved = next(
        step for step in reference["steps"] if step.get("unresolved_binding") == "recipient_room"
    )
    assert unresolved["event"] == "semantic_action"
    assert unresolved["person"] == "robin"
    assert "observations" in unresolved["description"]
    assert "command" not in unresolved
    searches = [
        step["command"]
        for step in reference["steps"]
        if step.get("command", {}).get("name") == "search"
    ]
    assert searches == [{"name": "search", "args": {"object": "book", "room": "kitchen"}}]
    assert reference["visibility"] == "operator_only"
