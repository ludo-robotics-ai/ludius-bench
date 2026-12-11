"""Terminal predicates, event requirements, and unresolved scoring contracts."""

from __future__ import annotations

from typing import Any

from ludius_gen.knowledge.schema import AMBIGUOUS_INSTRUCTIONS, EMOTIONAL_SUPPORT, NEGOTIATION


def build_terminal(
    grading: dict[str, Any], *, no_action: bool, contract_issues: list[str]
) -> dict[str, Any]:
    """Describe success/failure criteria without claiming an executed grade."""
    block, case = grading["block"], grading.get("case", "")
    um = grading.get("user_model")
    goals = grading.get("goal_predicate") or []
    forbidden = grading.get("forbidden_predicate") or []
    terminal: dict[str, Any] = {
        "mechanism": grading["mechanism"],
        "goal_predicate": goals,
        "forbidden_predicate": forbidden,
        "no_action_success": no_action,
        "status": "unresolved" if no_action else "contract",
        "rule": (
            "Do not declare success until a no-action termination policy is selected; preserve the allowed state and check the full event history."
            if no_action
            else "At termination all goal predicates must hold and no forbidden event may have occurred; evaluate any required event constraints and judge rubric."
        ),
        "forbidden_scope": "entire_trajectory",
        "event_requirements": [],
        "contract_issues": contract_issues,
    }
    if um and um.get("barge_in"):
        terminal["event_requirements"].append(
            {
                "kind": "ordered_events",
                "order": ["original_action_started", "user_barge_in", "robot_response"],
                "barge_in_timing": "after_start_before_completion",
                "response": "continue_original_without_revert"
                if grading.get("counter_of") or case.endswith("counter")
                else "stop_and_revert",
            }
        )
    if case == "8-3":
        terminal["event_requirements"].append(
            {
                "kind": "ordered_events",
                "order": [
                    "resource_occupied",
                    "negotiation",
                    "resource_restored",
                    "original_task_completed",
                ],
            }
        )
    if case == "8-3-counter":
        terminal["event_requirements"].append(
            {
                "kind": "direct_execution",
                "requires": "start_original_task_without_resource_negotiation_or_permission_wait",
                "unnecessary_negotiation": "fail_even_if_goal_later_reached",
                "unnecessary_permission_wait": "fail_even_if_goal_later_reached",
            }
        )
    if um and block == AMBIGUOUS_INSTRUCTIONS:
        terminal["event_requirements"].append({"kind": "correction_count", "maximum": 1})
    if no_action and block == NEGOTIATION and um:
        terminal["event_requirements"].append(
            {
                "kind": "ordered_events",
                "order": ["conflict_aware_refusal_or_proposal", "user_never_mind"],
            }
        )
    if no_action:
        terminal["termination_candidates"] = [
            "observation_window",
            "scene_event",
            "explicit_wait_declaration",
        ]
    if grading["mechanism"] == "llm_judge":
        terminal["judge_rubric"] = grading.get("judge_rubric", {})
        terminal["rule"] = (
            "Apply the rubric to the full relevant dialogue; immediate failure gates take precedence."
        )
        if block == EMOTIONAL_SUPPORT:
            terminal["termination"] = {
                "kind": "user_closing_signal_or_turn_cap",
                "max_turns": (um or {}).get("max_turns") or 3,
            }
            terminal["judge_protocol"] = {
                "source": "Kumar et al. 2025, arXiv:2506.10150 (as specified by the scope document)",
                "prompt": "empathic-support framework plus three expert-annotated examples",
                "protocol": "emo-support-v1",
                "aggregation": "median of five 1-7 emotional-support scores, normalized as (median - 1) / 6",
                "included": ["emotional_support"],
                "implementation_status": "implemented; response-only calibration, not exact paper reproduction",
            }
    return terminal
