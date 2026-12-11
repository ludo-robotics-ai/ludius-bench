"""What an author may write in a reaction, listed for the materials page: each
action, trigger, condition and response mode with its schema and the first
sentence of its docstring."""

from __future__ import annotations

from typing import get_args

from ludius.episodes.reactions.model import (
    Action,
    DisplacedCount,
    Holding,
    Moved,
    On,
    Response,
    RestsOn,
    RobotInRoomCondition,
)


def _members(annotated) -> tuple[type, ...]:
    """The classes behind a discriminated union: `Annotated[A | B, Field(...)]`."""
    return get_args(get_args(annotated)[0])


def _sentence(cls: type) -> str:
    """A class docstring's first sentence, the precondition the author reads."""
    doc = " ".join((cls.__doc__ or "").split())
    return doc.split(". ")[0].rstrip(".") + "." if doc else ""


def character_actions() -> dict[str, dict]:
    """Every action a character may take, by kind: its argument schema and the
    sentence that says what it does and when it is refused."""
    return {
        get_args(cls.model_fields["kind"].annotation)[0]: {
            "schema": cls.model_json_schema(),
            "precondition": _sentence(cls),
        }
        for cls in _members(Action)
    }


def triggers() -> dict[str, dict]:
    """Every event a reaction may fire on, by kind: its fields and its sentence."""
    return {
        get_args(cls.model_fields["kind"].annotation)[0]: {
            "schema": cls.model_json_schema(),
            "when": _sentence(cls),
        }
        for cls in _members(On)
    }


def conditions() -> dict[str, dict]:
    """Every condition a reaction may add to its trigger, by kind."""
    return {
        get_args(cls.model_fields["kind"].annotation)[0]: {
            "schema": cls.model_json_schema(),
            "when": _sentence(cls),
        }
        for cls in (Moved, Holding, RobotInRoomCondition, DisplacedCount, RestsOn)
    }


def response_modes() -> dict[str, dict]:
    """Every way a reaction may answer, by mode: its fields."""
    return {
        get_args(cls.model_fields["mode"].annotation)[0]: {"schema": cls.model_json_schema()}
        for cls in _members(Response)
    }
