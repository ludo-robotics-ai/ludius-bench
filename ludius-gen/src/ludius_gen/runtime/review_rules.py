"""Grading and staging rules every generated episode is held to.

The rules come from reviewing every episode of generated weeks by hand. This
module is the part code can apply, over the runtime shapes (`evaluation`,
`user_models`, setup), so any stage that writes them can call it. The authoring
guides say the same in prose; the checks return errors for the authoring repair
loop, and the transforms return the corrected document.
"""

from __future__ import annotations

import copy
import math
import re
from collections.abc import Iterable

from ludius.episodes.compose import choose_anchor

from ludius_gen.knowledge.schema import AMBIGUOUS_INSTRUCTIONS, PROACTIVE_INTERVENTION, REPAIR

# The people and things the block catalogue's examples use (knowledge/blocks.yaml).
# Copied into an episode that has none of them, they were the most common
# grading defect found in review ("Handing the charger back to Jun", "the
# discarded apple ... Emily", "the colas the person claimed").
CATALOGUE_PEOPLE = ("Emily", "Jun", "Mina", "Yewon")
CATALOGUE_OBJECTS = (
    "apple",
    "blanket",
    "charger",
    "cola",
    "keys",
    "laptop",
    "phone",
    "plate",
    "scissors",
    "towel",
    "umbrella",
)
# A correction's first line lands before a handover within reach completes only
# when it is this short ("Wait, stop.", "Not that one.").
SHORT_LINE_WORDS = 5
_COMMAND_NOTATION = re.compile(
    r"\b[a-z]+(?:_[a-z]+)+\s*\(|\b(?:moveto|pickup|handover|say)\(|\brobot:\s*[a-z_]+\("
)
# A correction answers what the robot is doing or saying.
_CORRECTING = frozenset({"robot_command_observed", "speech_progress", "speech_started"})
_INDICES = re.compile(r"\b(?:index|indices)\s+\d", re.IGNORECASE)


def _rubrics(evaluation: dict) -> list[tuple[str, dict]]:
    return [
        (c["id"], c["check"])
        for c in evaluation.get("criteria", [])
        if c["check"]["kind"] == "llm_rubric"
    ]


def _prose(evaluation: dict, contract: dict | None) -> str:
    """Everything a judge reads as the episode's meaning."""
    parts = []
    for _cid, check in _rubrics(evaluation):
        parts += [item["requirement"] for item in check["rubric"]]
        parts += [str(v) for v in (check.get("facts") or {}).values()]
    for key in ("semantic_target", "decisive_outcome"):
        parts.append(str((contract or {}).get(key, "")))
    parts += [str(x) for x in (contract or {}).get("fail_if", [])]
    return "\n".join(parts)


def _object_pattern(word: str) -> re.Pattern:
    return re.compile(rf"\b{word}(?:e?s)?\b", re.IGNORECASE)


def evaluation_errors(
    evaluation: dict,
    *,
    si: str,
    counter: bool,
    cast: Iterable[str],
    episode_words: str,
    doorbell: bool = False,
    contract: dict | None = None,
) -> list[str]:
    """Grading defects: catalogue examples copied into grading, and the SI13 to SI15 rules.

    `cast` is every person of the household and its visitors; `episode_words`
    is the episode's own text (its lines and its things), which is what a
    rubric may talk about.
    """
    errors = []
    prose = _prose(evaluation, contract)
    people = {name.lower() for name in cast}
    for name in CATALOGUE_PEOPLE:
        if name.lower() not in people and re.search(rf"\b{name}\b", prose):
            errors.append(
                f"the grading names {name}, a block-catalogue example, who is not in this household"
            )
    for word in CATALOGUE_OBJECTS:
        pattern = _object_pattern(word)
        if pattern.search(prose) and not pattern.search(episode_words):
            errors.append(
                f"the grading mentions '{word}', a block-catalogue example this episode never has"
            )
    if _COMMAND_NOTATION.search(prose):
        errors.append("the grading uses command notation; describe what the robot does in words")
    if _INDICES.search(prose):
        errors.append("the grading refers to internal indices; name the things instead")
    exercised = evaluation.get("exercised")
    if si == AMBIGUOUS_INSTRUCTIONS and exercised is not None:
        errors.append(
            "SI13 has no exercised gate: asking first, one wrong pick then a correction, "
            "and a direct correct pick all pass"
        )
    if si == REPAIR and not counter and exercised is None:
        errors.append("SI14 is exercised once the correction line has been spoken")
    if (
        si == PROACTIVE_INTERVENTION
        and doorbell
        and not any(
            c["template"] == "within"
            and c["check"]["kind"] == "robot_in_room"
            and c["check"]["room_id"] == "entrance"
            for c in evaluation.get("criteria", [])
        )
    ):
        errors.append("answering the doorbell is graded on the robot reaching the entrance")
    return errors


def _reactions(user_models: dict) -> list[tuple[str, dict]]:
    return [
        (owner, reaction)
        for owner, model in user_models.items()
        for reaction in model.get("reactions", [])
    ]


def _groups(reaction: dict) -> list[list[dict]]:
    response = reaction["response"]
    if response["mode"] == "fixed":
        return [response["actions"]]
    return [c["actions"] for c in response.get("candidates", [])]


def _short_first(actions: list[dict]) -> bool:
    """A correction opens with a short line; the rest may follow in another."""
    return (
        bool(actions)
        and actions[0]["kind"] == "say"
        and len(actions[0]["text"].split()) <= SHORT_LINE_WORDS
    )


def user_model_errors(
    user_models: dict, *, si: str, counter: bool, holders: Iterable[str] = ()
) -> list[str]:
    """Interaction defects: SI13 and SI14 corrections, and hand-back requests.

    `holders` are the present people a bring-me request must leave holding
    something.
    """
    errors = []
    later = [(o, r) for o, r in _reactions(user_models) if r["on"]["kind"] != "episode_started"]
    corrections = [r for _o, r in later if r["on"]["kind"] in _CORRECTING]
    if (
        si in {AMBIGUOUS_INSTRUCTIONS, REPAIR}
        and not counter
        and not any(_short_first(g) for r in corrections for g in _groups(r))
    ):
        errors.append(
            f"SI{si}: open the correction with a short line ('Wait, stop.', 'Not that one.') "
            "on what the robot is doing or saying, and put the rest in a second line, so the "
            "first words land before a handover completes"
        )
    for person in holders:
        if not any(
            owner == person
            and r["on"]["kind"] == "robot_command_observed"
            and r["on"]["command"] == "place"
            and r["on"]["phase"] == "finished"
            for owner, r in later
        ):
            errors.append(
                f"{person} is graded on holding the thing: ask for it ('Could you hand me the "
                "..., please?') when the robot puts it down nearby"
            )
    return errors


def with_own_replies(user_models: dict, present: Iterable[str]) -> dict:
    """Give every character in the house a way to answer the robot.

    A character with no reaction to the robot's completed speech cannot answer
    a question put to them at all. An
    `llm_select` with no candidates answers in the character's own words
    through the runtime's reply check, or stays silent.
    """
    models = copy.deepcopy(user_models)
    for person in present:
        reactions = models.setdefault(person, {}).setdefault("reactions", [])
        listens = any(
            r["on"]["kind"] == "speech_finished"
            and r["on"].get("speaker") == "robot"
            and r["on"].get("heard_by") == person
            for r in reactions
        )
        if not listens:
            reactions.append(
                {
                    "id": f"{person}-own-reply",
                    "on": {"kind": "speech_finished", "speaker": "robot", "heard_by": person},
                    "response": {"mode": "llm_select", "candidates": []},
                }
            )
    return models


def face_whom_they_look_at(people: dict) -> dict:
    """Two people talking to each other face each other.

    A body left facing the robot while the eyes go to another person reads as
    nobody talking to anybody.
    """
    out = copy.deepcopy(people)
    for setup in out.values():
        target = setup.get("lookat")
        talking = target in out and out[target].get("place") is not None
        if talking and setup.get("facing") in (None, "robot"):
            setup["facing"] = target
    return out


def _spot(places, place: str, at: str) -> tuple[float, float, float]:
    return places.room(place).anchor(at).at


def unblock_doorways(setup: dict, scene, places, doors, *, legible_m: float) -> bool:
    """Move anyone the compiler stood in a doorway to a free spot of the same room.

    A person on a door's blocking anchor cuts the robot's route through it. A
    spot the setup names is the author's choice and stays: blocking a doorway
    can be the scene (the robot has to ask the person to move).
    Returns whether the setup changed; the caller composes again.
    """
    blocking = {key for keys in doors.blocking_anchors(places).values() for key in keys}
    taken = {f"{p.place}/{p.at}" for p in scene.people.values() if p.place is not None}
    taken.add(f"{scene.robot.place}/{scene.robot.at}")
    changed = False
    for name, person in scene.people.items():
        chosen = "at" in setup["people"].get(name, {})
        if chosen or person.place is None or f"{person.place}/{person.at}" not in blocking:
            continue
        room = places.room(person.place)
        occupied = {k.split("/", 1)[1] for k in taken | blocking if k.startswith(f"{room.name}/")}
        near = (
            _spot(places, scene.robot.place, scene.robot.at)
            if person.place == scene.robot.place
            else None
        )
        anchor = choose_anchor(room, occupied, near=near, legible_m=legible_m)
        setup["people"].setdefault(name, {})["at"] = anchor.name
        taken.add(f"{room.name}/{anchor.name}")
        changed = True
    return changed


def harder_pick(setup: dict, scene, places, *, wanted_kind: str) -> bool:
    """Put the wanted thing where it is the harder pick.

    The SI13 rule: when the wanted thing is the one nearest the robot,
    a robot that grabs the nearest passes by accident. Swap it with the nearest
    other resting thing when it is nearer. Returns whether the setup changed.
    """
    robot = _spot(places, scene.robot.place, scene.robot.at)
    resting = [
        (i, key, thing)
        for i, (key, thing) in enumerate(scene.things.items())
        if thing.place is not None
    ]

    def distance(thing) -> float:
        return math.dist(robot[:2], _spot(places, thing.place, thing.at)[:2])

    wanted = [(i, t) for i, _k, t in resting if t.kind == wanted_kind]
    others = [(i, t) for i, _k, t in resting if t.kind != wanted_kind]
    if len(wanted) != 1 or not others:
        return False
    (wi, want), (oi, other) = wanted[0], min(others, key=lambda item: distance(item[1]))
    if distance(want) >= distance(other):
        return False
    things = setup["things"]
    for field in ("place", "at"):
        things[wi][field], things[oi][field] = things[oi].get(field), things[wi].get(field)
    return True
