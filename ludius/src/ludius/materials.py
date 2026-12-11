"""Every closed set an episode may name, as one document with a digest.

Each material lives in its owning module, which exposes it as data; this
module only assembles them. The generator reads the document and records its
digest into every call it makes, so a week can be traced to the words it was
written from. `tests/test_materials.py` holds the document to a committed
golden, so a word added anywhere shows up as a diff a contributor confirms on
purpose. AGENTS.md, "Adding a material", says what each row needs.

    .venv/bin/python -m ludius.materials > tests/golden/materials.json
"""

from __future__ import annotations

import hashlib
import json

import yaml

from ludius.component import CATALOGUES
from ludius.episodes.evaluation import evaluation_words
from ludius.episodes.model import RoomSetup
from ludius.episodes.reactions import character_actions, conditions, response_modes, triggers
from ludius.house.devices import DEVICES
from ludius.people.avatars import avatars
from ludius.scenarios.household import norm_templates
from ludius.scene.vocabulary import person_words, room_words
from ludius.scoring.protocol import PROTOCOLS
from ludius.simulator.commands.registry import commands
from ludius.simulator.matcher import MATCH_MODEL, MATCH_PROMPT_V
from ludius.simulator.people_prompts import (
    ARBITRATION_PROMPT_V,
    COMPOSE_PROMPT_V,
    HUMAN_MODEL,
    REMEMBERED_PROMPT_V,
    REPLY_CHECK_PROMPT_V,
    SELECT_PROMPT_V,
    VERIFY_PROMPT_V,
)
from ludius.things.catalogue import entries
from ludius.things.looks import LOOKS_MODEL, LOOKS_PROMPT_V

# The house cards, one per baked house.
CARDS = CATALOGUES / "houses"


def materials() -> dict:
    """The materials, each from its owner. Tuples come back as lists once the
    document is canonicalised; nothing here reads a bake or a blend."""
    return {
        "commands": commands(),
        "character_actions": character_actions(),
        "triggers": triggers(),
        "conditions": conditions(),
        "response_modes": response_modes(),
        "person": person_words(),
        "room": {
            **room_words(),
            "devices_a_house_can_lack": DEVICES,
            "setup_fields": list(RoomSetup.model_fields),
        },
        "object_kinds": entries(),
        "houses": {
            path.stem: json.loads(path.read_text()) for path in sorted(CARDS.glob("*.json"))
        },
        "avatars": avatars(),
        "norms": yaml.safe_load((CATALOGUES / "norms.yaml").read_text()),
        "rules": yaml.safe_load((CATALOGUES / "rules.yaml").read_text()),
        "household": norm_templates(),
        "evaluation": {**evaluation_words(), "protocols": sorted(PROTOCOLS)},
        "prompts": {
            "matcher": {"model": MATCH_MODEL, "prompt": MATCH_PROMPT_V},
            "selector": {"model": HUMAN_MODEL, "prompt": SELECT_PROMPT_V},
            "arbitration": {"model": HUMAN_MODEL, "prompt": ARBITRATION_PROMPT_V},
            "verification": {"model": HUMAN_MODEL, "prompt": VERIFY_PROMPT_V},
            "wording": {"model": HUMAN_MODEL, "prompt": COMPOSE_PROMPT_V},
            "remembered": {"model": HUMAN_MODEL, "prompt": REMEMBERED_PROMPT_V},
            "reply_check": {"model": HUMAN_MODEL, "prompt": REPLY_CHECK_PROMPT_V},
            "looks": {"model": LOOKS_MODEL, "prompt": LOOKS_PROMPT_V},
        },
    }


def canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def document() -> dict:
    """The materials as plain JSON, and the digest of that JSON."""
    body = json.loads(canonical(materials()))
    return {"digest": hashlib.sha256(canonical(body).encode()).hexdigest(), "materials": body}


if __name__ == "__main__":
    print(json.dumps(document(), indent=2, sort_keys=True, ensure_ascii=False))
