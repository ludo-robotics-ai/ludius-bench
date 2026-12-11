"""The materials document equals a committed golden, and every registry it is
built from agrees with the declarations it is built from.

The golden is `tests/golden/materials.json`. A word added anywhere changes it,
and the change is confirmed by regenerating the file on purpose:

    .venv/bin/python -m ludius.materials > tests/golden/materials.json
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import get_args

from ludius import materials
from ludius.episodes.evaluation import RECORD_ROLES
from ludius.episodes.reactions import CHARACTER_ACTIONS
from ludius.simulator.commands import COMMANDS, devices, gesture, hands, knock, speech, walk

GOLDEN = Path(__file__).with_name("golden") / "materials.json"


def test_the_document_equals_the_golden() -> None:
    got = materials.document()
    want = json.loads(GOLDEN.read_text())
    assert got == want, (
        "the materials changed; if on purpose, run "
        "`.venv/bin/python -m ludius.materials > tests/golden/materials.json`"
    )


def test_the_digest_is_of_the_materials() -> None:
    doc = materials.document()
    assert (
        doc["digest"] == hashlib.sha256(materials.canonical(doc["materials"]).encode()).hexdigest()
    )


def test_the_command_registry_is_the_families_declarations() -> None:
    declared = {}
    for family in (knock, speech, walk, hands, gesture, devices):
        declared.update(family.COMMANDS)
    declared["stop"] = COMMANDS["stop"]
    assert declared == COMMANDS


def test_every_character_action_and_record_kind_is_in_the_document() -> None:
    doc = materials.document()["materials"]
    kinds = {get_args(cls.model_fields["kind"].annotation)[0] for cls in CHARACTER_ACTIONS}
    assert kinds <= set(doc["character_actions"])
    assert set(doc["evaluation"]["record_roles"]) == set(RECORD_ROLES)
    assert doc["evaluation"]["judges"] == ["llm_rubric", "llm_emo_support"]
    assert "object_in_room" in doc["evaluation"]["state_checks"]
    assert set(doc["commands"]) == set(COMMANDS)
