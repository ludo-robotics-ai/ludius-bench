"""Authoring refuses a character action exactly where the engine would.

`validate_references` refuses an episode whose character would be asked for
something the engine's `apply` raises on, so the refusal comes at load rather
than as an `action_failed` mid-episode. The two are written apart: the
authoring sets `LYING_REFUSED` and `OUTSIDE_REFUSED` with their posture and
hand checks, and the engine's own guards in `simulator/character_actions.py`.
A lying character holds nothing: `PersonInScene` refuses a lying body with
anything in hand. So its `put_down` is refused for the empty hand as well as
for the posture, and no scene can hold the cup that would tell the two apart.
This runs every member of `CHARACTER_ACTIONS` from every body a character can
be in and asks both.
"""

from __future__ import annotations

import pytest
from character_fixtures import emily, model, scene_with, two_room_world

from ludius.episodes.model import UserModel
from ludius.episodes.reactions import CHARACTER_ACTIONS, validate_references
from ludius.scene import ThingInScene
from ludius.simulator.character_actions import apply

CUP_HELD = {"cup-0": ThingInScene(kind="cup", place=None, at=None)}
CUP_RESTING = {"cup-0": ThingInScene(kind="cup", place="hall", at="surface-0")}

#: One action per member of `CHARACTER_ACTIONS`, and the things its scene needs.
ACTIONS = {
    "move": ({"kind": "move", "to": "entrance"}, {}),
    "leave": ({"kind": "leave"}, {}),
    "arrive": ({"kind": "arrive"}, {}),
    "stand": ({"kind": "stand"}, {}),
    "gesture": ({"kind": "gesture", "gesture": "shrug"}, {}),
    "look": ({"kind": "look", "at": "robot"}, {}),
    "put_down": ({"kind": "put_down", "on": "the desk"}, CUP_HELD),
    "pick_up": ({"kind": "pick_up", "object": "the cup"}, CUP_RESTING),
}

#: Every body a character can be in.
BODIES = {
    "standing": dict(at="floor-2"),
    "sitting": dict(posture="sitting", at="seat-0"),
    "lying": dict(posture="lying_on_floor", at="floor-0", floor_placement="hall/fall-0"),
    "outside": dict(place=None, at=None, occupation="out"),
}


def held(body: str, kind: str) -> bool:
    return kind == "put_down" and body != "lying"


def person(body: str, kind: str):
    return emily(**BODIES[body], holding={"right": "cup-0"} if held(body, kind) else {})


def things(body: str, kind: str) -> dict:
    return ACTIONS[kind][1] if kind != "put_down" or held(body, kind) else {}


def authoring_refuses(tmp_path, body: str, kind: str) -> bool:
    models: dict[str, UserModel] = model(ACTIONS[kind][0])
    try:
        validate_references(
            models,
            {"emily": person(body, kind)},
            two_room_world(tmp_path).places,
            things(body, kind),
            None,
        )
    except (ValueError, KeyError):
        return True
    return False


def engine_refuses(tmp_path, body: str, kind: str) -> bool:
    parsed = model(ACTIONS[kind][0])["emily"].reactions[0].response.actions[0]
    scene = scene_with(things(body, kind), people={"emily": person(body, kind)}, robot_at="floor-3")
    try:
        apply(parsed, "emily", scene, two_room_world(tmp_path / "engine"))
    except (ValueError, KeyError):
        return True
    return False


def test_every_character_action_is_asked():
    kinds = {cls.model_fields["kind"].annotation.__args__[0] for cls in CHARACTER_ACTIONS}
    assert kinds == set(ACTIONS)


@pytest.mark.parametrize("body", BODIES)
@pytest.mark.parametrize("kind", ACTIONS)
def test_authoring_refuses_what_the_engine_refuses(tmp_path, kind, body):
    assert authoring_refuses(tmp_path, body, kind) == engine_refuses(tmp_path, body, kind)
