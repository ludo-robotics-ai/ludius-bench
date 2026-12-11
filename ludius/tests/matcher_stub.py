"""One stubbed matcher for the hand-built test worlds.

The real matcher is an LLM call; the hand-built worlds want a deterministic
answer, and the same one, so `errand_world` and `two_room_world` do not drift
apart on what a sentence means. The world geometry stays with each fixture.
"""

from __future__ import annotations

import json


def answer(picks: list[int]) -> dict:
    """A reply in the matcher's schema whose only steps are the picks."""
    steps = {"asked_for": "", "where": "", "candidates": [], "dropped": [], "picks": picks}
    return {"choices": [{"message": {"content": json.dumps(steps)}}]}


def post(payload):
    """Answer with every catalogue line whose kind — or, for a person, whose
    name — appears in the sentence, so "the shelf" is the shelf and not also
    the desk the cup started on, and "the desk and the shelf" is both."""
    content = payload["messages"][0]["content"]
    sentence = content.rsplit("Sentence: ", 1)[1].lower()
    picks = []
    for line in content.splitlines():
        parts = line.split(" | ", 2)
        if len(parts) != 3 or not parts[0].strip().isdigit():
            continue
        named = parts[1] if parts[1] != "person" else parts[2].split(",", 1)[0]
        if named.lower() in sentence:
            picks.append(int(parts[0]))
    return answer(picks)
