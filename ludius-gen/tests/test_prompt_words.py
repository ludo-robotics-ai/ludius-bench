"""Words come from the runtime: every registry entry the scene call needs is
in its assembled prompt, and no prompt source spells one as a literal, so a
rename in the runtime reaches the model through `ludius.materials` and
never through a string a prompt author typed."""

import ast
from pathlib import Path

from ludius_gen.key.roles import HouseView, RoomFacts
from ludius_gen.materials import words
from ludius_gen.week import scene_prompt, story

HOUSE = HouseView(
    rooms=(
        RoomFacts("living-room", False, False, ("surface-0", "surface-1")),
        RoomFacts("kitchen", False, False, ("surface-0",)),
    ),
    resident_rooms={},
    kitchen="kitchen",
    common="living-room",
    dining=None,
    assets=[{"kind": k, "spawn_ready": True} for k in ("book", "coke_can")],
)
PROMPT_SOURCES = (Path(scene_prompt.__file__), Path(story.__file__))


def registry_words() -> dict[str, list[str]]:
    w = words()
    return {
        "command": list(w["commands"]),
        "character action": list(w["character_actions"]),
        "trigger": list(w["triggers"]),
        "mood": w["person"]["moods"],
        "gesture": w["person"]["gestures"],
        "posture": w["person"]["postures"],
        "hand": w["person"]["hands"],
        "room curtains": w["room"]["curtains"],
        "room power": w["room"]["power"],
        "room climate": w["room"]["climate"],
        "liquid": w["room"]["liquids"],
        "record kind": w["evaluation"]["record_kinds"],
    }


def assembled_prompt() -> str:
    return (
        scene_prompt._system()
        + "\n"
        + scene_prompt._user(
            "08", HOUSE, ["jun", "yewon"], {}, ["answer-what-was-asked"], [], 2, []
        )
    )


def test_every_registry_word_the_scene_call_needs_is_in_its_prompt() -> None:
    prompt = assembled_prompt()
    for kind, entries in registry_words().items():
        for entry in entries:
            assert entry in prompt, f"{kind} {entry!r} is not in the scene prompt"
    for name in words()["commands"]:
        assert f"{name}(" in prompt, f"command {name} is not rendered with its arguments"


def string_literals(source: Path) -> list[str]:
    return [
        node.value
        for node in ast.walk(ast.parse(source.read_text()))
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    ]


def test_no_prompt_source_spells_a_registry_word() -> None:
    for source in PROMPT_SOURCES:
        literals = string_literals(source)
        for kind, entries in registry_words().items():
            for entry in entries:
                # A literal that is the entry, or that carries an entry no
                # English sentence contains (the underscored names), is typed
                # vocabulary; a rename in the runtime would not reach it.
                spelled = [
                    text for text in literals if text == entry or ("_" in entry and entry in text)
                ]
                assert not spelled, f"{source.name} spells {kind} {entry!r}: {spelled[:2]}"
