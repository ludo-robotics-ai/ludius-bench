"""The materials document, read once per run.

Every word a prompt renders (commands, character actions, triggers, moods,
gestures, postures, room-state values, check kinds) comes from here, and the
document's digest is what a call records as what it read.
"""

from __future__ import annotations

from functools import cache

from ludius import materials


@cache
def document() -> dict:
    return materials.document()


def words() -> dict:
    return document()["materials"]


def digest() -> str:
    return document()["digest"]
