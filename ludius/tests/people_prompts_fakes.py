"""A recorded stand-in for the selector's model: one queue per question it is asked.

The runtime asks six things (`simulator/people_prompts.py`): which reaction a
character runs (arbitration), which authored candidate held, whether that
condition really held, whether a remembered preference was asked about, what
the character replies in their own words, and whether that reply is said as it
is, as "I'm not sure." or not at all. Tests script the decisions they are about
and leave the rest to defaults that change nothing: a condition checked is
satisfied, no remembered preference is asked about, no reply of the character's
own is offered, and one that is offered is said.
"""

from __future__ import annotations

import json


def answer(content: dict) -> dict:
    return {"choices": [{"message": {"content": json.dumps(content)}}]}


def asked(payload: dict) -> str:
    return payload["response_format"]["json_schema"]["name"]


def user_data(payload: dict) -> dict:
    return json.loads(payload["messages"][1]["content"])


class RecordedModel:
    """Decisions — arbitration and selection — come from `decisions`, in order.

    A bare string is a selection of that id, citing every heard sentence as its
    evidence; a dict without `evidence_sentences` cites the same; a selection
    without `reason` gets a scripted one; a dict with `choices` is a raw
    provider response; an exception is raised. `payloads`
    holds the decision requests only, `asked` every request.
    """

    def __init__(
        self,
        *decisions,
        verdicts=(),
        remembered=(),
        replies=(),
        checked=(),
    ):
        self.decisions = list(decisions)
        self.verdicts = list(verdicts)
        self.remembered = list(remembered)
        self.checked = list(checked)
        self.replies = list(replies)
        self.payloads: list[dict] = []
        self.asked: list[dict] = []

    def __call__(self, payload: dict) -> dict:
        self.asked.append(payload)
        kind = asked(payload)
        data = user_data(payload)
        if kind == "condition_check":
            satisfied = self.verdicts.pop(0) if self.verdicts else True
            return answer({"reason": "scripted", "satisfied": satisfied})
        if kind == "reply_check":
            # A verdict is scripted by name and answered as the questions that
            # give it: `not_sure` by an unshown fact, `declines` by a promise,
            # `silent` by speaking for someone else, `states` by saying where
            # they are.
            verdict = self.checked.pop(0) if self.checked else "say"
            return answer(
                {
                    "reason": "scripted",
                    "asked": True,
                    "acts": verdict == "declines",
                    "states_place": verdict == "states",
                    "for_other": verdict == "silent",
                    "contradicts": False,
                    "volunteers": False,
                    "unshown": verdict == "not_sure",
                }
            )
        if kind == "remembered_preference":
            return answer({"asked": self.remembered.pop(0) if self.remembered else None})
        if kind == "character_line":
            return answer({"say": self.replies.pop(0) if self.replies else None})
        self.payloads.append(payload)
        decision = self.decisions.pop(0)
        if isinstance(decision, BaseException):
            raise decision
        if isinstance(decision, dict) and "choices" in decision:
            return decision
        if kind == "reaction_candidate":
            if isinstance(decision, str):
                decision = {"choice_id": decision}
            if "evidence_sentences" not in decision:
                cited = [s["n"] for s in data["current_sentences"]]
                decision = {
                    **decision,
                    "evidence_sentences": [] if decision["choice_id"] == "none" else cited,
                }
            if "reason" not in decision:
                decision = {"reason": "scripted", **decision}
        return answer(decision)
