"""Model vocabulary and checked command argument contract, without world metadata."""

import re
from typing import Any

from ludius_agent.binding import ToolDecl

_SENTENCE = {"type": "string", "minLength": 1, "pattern": r"\S"}
_HAND = {
    "anyOf": [{"enum": ["right", "left"], "type": "string"}, {"type": "null"}],
    "default": None,
}
# A handover's hand may also be `both`: the one held thing offered with both.
_HAND_OR_BOTH = {
    "anyOf": [{"enum": ["right", "left", "both"], "type": "string"}, {"type": "null"}],
    "default": None,
}
_POINT = {
    "anyOf": [
        {
            "enum": [
                "sharptip_toward_receiver",
                "sharptip_toward_self",
                "sharptip_up",
                "sharptip_down",
            ],
            "type": "string",
        },
        {"type": "null"},
    ],
    "default": None,
}
# The twelve room commands the world serves, each taking the room and nothing
# else; the model sees them as one tool with the command in `action`.
ROOM_ACTIONS = (
    "open_curtains",
    "close_curtains",
    "lights_on",
    "lights_off",
    "tv_on",
    "tv_off",
    "speaker_on",
    "speaker_off",
    "heating_on",
    "cooling_on",
    "climate_off",
    "vacuum",
)
# The eight gesture commands the world serves, each taking nothing; the model
# sees them as one tool with the command in `action`.
GESTURES = ("wave_hands", "explain", "suggest", "cheer", "thank", "thumbs_up", "shrug", "bow")
_NO_ARGUMENTS = {"type": "object", "properties": {}, "additionalProperties": False}
_ROOM_COMMAND_SCHEMA = {
    "type": "object",
    "properties": {"room": dict(_SENTENCE)},
    "required": ["room"],
    "additionalProperties": False,
}
# The tools that pick exactly one nullable selector, and which.
_SELECTORS = {
    "moveto": ("object", "person", "room"),
    "turnto": ("object", "person"),
}
_DESCRIPTIONS = {
    "say": "Speak aloud to people in the room. Assistant text outside this tool is not audible. Your voice stays busy until completion.",
    "search": "Enter the exact named room and search for an object matching its description. It never finds a person: to find someone, enter their room with moveto and look. Only objects in that room count; measured viewpoints may be in adjacent rooms. Blocked entry or incomplete coverage fails after approaching the obstruction. Only complete coverage returns not_found.",
    "moveto": "Select exactly one of object, person, room. Approach a visible object or person matching its description, or enter a named room even when unseen. Use the shortest usable entrance; blocked entry walks to the obstruction then fails. Same room succeeds without moving. A room's doorstep is also a room here: it walks to the waiting point by that room's door on your side of it, never through that door, and ends facing the door.",
    "turnto": "Select exactly one of object, person. Turn on the spot to face the nearest visible object or person matching its description, without walking; a full revolution takes five seconds. Refused when no match is in view; cannot_find when nothing matches. Legs stay busy until completion.",
    "pickup": "Take the nearest thing matching the target sentence into a free hand.",
    "place": "Rest what a hand holds on the surface named by the target sentence. Specify hand when both hold something.",
    "put_inside": "Insert the held object into an open container named by target, such as a wastebasket. Use this for disposal or containment; place only rests objects on surfaces. Specify hand when both hold something.",
    "handover": "Give what a hand holds to the person named by the target sentence. Specify hand when both hold something. Hand both offers the one held thing with both hands; it is refused while both hands hold something. For a thing with a sharp tip or blade, point says which way its sharp tip faces as you hold it out: sharptip_toward_receiver (the tip at the person), sharptip_toward_self (the tip back at you), sharptip_up or sharptip_down; leave it out for anything else.",
    "receive": "Take the thing the person named by the target sentence holds out, into a free hand. When the person holds two things, object names the one to take; leave it out when they hold one. Hand both takes it with both hands and needs both hands free.",
    "knock": "Knock on the closed door you are standing at and facing, which announces you to whoever is behind it; it does not open the door and it is not permission to enter. Stand there first with moveto to the room's doorstep. It takes a second and a half and fails when no closed door is in front of you.",
    "stop": "Cut short a tool that is still running in the background, by the ID its start gave (for example c3). The IDs still running are listed in the current observation. What the tool held is free as soon as this returns; the stopped tool still reports its end.",
    "room_device": "Switch a room's devices through the house's hub, by exact room name: curtains open/closed, lights on/off, tv on/off (picture only, silent with captions), speaker on/off (the room's sound: a TV with sound is tv on and speaker on), heating/cooling/climate off, or send the robot vacuum over the room (it cleans the room's floor, spilled liquid included, in five minutes, but picks up no objects; the house has one vacuum, so a second run is refused until the first ends). Works while you walk or talk. Refused with the reason when the room has no such device; naming a state the room already holds succeeds.",
    "memory_fetch": "Look things up when a new person appears or a new task begins. Searches what you remember from earlier days in this home: what people told you about their preferences, belongings, plans, house rules, things to keep private, and what you did together. Ask for the fact you need as a question, not a list of names: who moved or took a thing ('who moved the spare keys'), what someone asked you to keep private or to pass on ('what did she ask me not to tell him'), a house rule ('rule about the TV at night'), whose a thing is ('whose green scarf'), someone's plans ('when does he leave for work'). A list of names and objects returns the memories that mention them most, not the one you need. If the fact you need is not among the results, ask once more with a different question; do not look up again for follow-up instructions within a task already under way. Returns the ten best-matching memories with the day each was learned. The answer is available immediately and takes no time in the world.",
    "gesture": "Hold one of the robot's body-language poses for five seconds: wave_hands (both hands up, palms forward), explain (forearms out, palms up), suggest (one arm held out to the person, palm up), cheer (arms up in a V), thank (hands drawn to the chest), thumbs_up, shrug, bow (a bow from the waist, arms at the sides). Legs and hands stay busy until completion; the voice is free, so gesture while you say something. Refused while a hand holds anything.",
}


def _schema(name: str, *, wire: bool = False) -> dict[str, Any]:
    if name == "room_device":
        return {
            "type": "object",
            "properties": {
                "room": dict(_SENTENCE),
                "action": {"type": "string", "enum": list(ROOM_ACTIONS)},
            },
            "required": ["room", "action"],
            "additionalProperties": False,
        }
    if name == "knock":
        return dict(_NO_ARGUMENTS)
    if name == "gesture":
        return {
            "type": "object",
            "properties": {"action": {"type": "string", "enum": list(GESTURES)}},
            "required": ["action"],
            "additionalProperties": False,
        }
    if name == "search":
        return {
            "type": "object",
            "properties": {key: dict(_SENTENCE) for key in ("object", "room")},
            "required": ["object", "room"],
            "additionalProperties": False,
        }
    if name in _SELECTORS:
        return {
            "type": "object",
            "properties": {
                key: {"anyOf": [dict(_SENTENCE), {"type": "null"}], "default": None}
                for key in _SELECTORS[name]
            },
            "additionalProperties": False,
        }
    key = (
        "text"
        if name == "say"
        else "query"
        if name == "memory_fetch"
        else ("command_id" if wire else "id")
        if name == "stop"
        else "target"
    )
    value = {"type": "string", "pattern": r"^c\d+$"} if name == "stop" else dict(_SENTENCE)
    props = {key: value}
    if name in ("place", "put_inside", "handover", "receive"):
        props["hand"] = _HAND_OR_BOTH if name in ("handover", "receive") else _HAND
    if name == "handover":
        props["point"] = _POINT
    if name == "receive":
        props["object"] = {"anyOf": [dict(_SENTENCE), {"type": "null"}], "default": None}
    return {"type": "object", "properties": props, "required": [key], "additionalProperties": False}


# The body parts a background tool keeps busy, as the world's commands declare
# them; a tool absent here answers at once. The system prompt promises that each
# tool says which parts it uses, and this is where it is said.
_BODY_PARTS = {
    "say": ("voice",),
    "search": ("legs",),
    "moveto": ("legs",),
    "turnto": ("legs",),
    "pickup": ("legs", "hands"),
    "place": ("legs", "hands"),
    "put_inside": ("legs", "hands"),
    "handover": ("legs", "hands"),
    "receive": ("legs", "hands"),
    "knock": ("legs", "hands"),
    "room_device": (),
    "gesture": ("legs", "hands"),
}


def _body_use(name: str) -> str:
    if name not in _BODY_PARTS:
        return "Answers at once."
    uses = " and ".join(_BODY_PARTS[name]) or "no body part"
    return f"Runs in the background; uses {uses}."


TOOLS = tuple(
    ToolDecl(name, f"{description} {_body_use(name)}", _schema(name))
    for name, description in _DESCRIPTIONS.items()
)
TOOL_SCHEMAS = {tool.name: dict(tool.schema) for tool in TOOLS}
MEMORY_FETCH = next(tool for tool in TOOLS if tool.name == "memory_fetch")


def _without_prose(value):
    if isinstance(value, dict):
        return {
            key: _without_prose(item)
            for key, item in value.items()
            if key not in ("title", "description")
        }
    if isinstance(value, list):
        return [_without_prose(item) for item in value]
    return value


def verify_commands(schemas: dict) -> None:
    """The served schemas are what the tools were written against.

    Every tool but `memory_fetch`, which this control system answers from its
    own memory, is a served command of the same name, except `room_device`, which
    stands for the twelve room commands (each of those must be served and take the
    room alone), and `gesture`, which stands for the eight gesture commands, each
    served and taking nothing. And every served command is one of those, so a
    command the world adds cannot go unreached by any tool.
    """
    for name in _DESCRIPTIONS.keys() - {"memory_fetch", "room_device", "gesture"}:
        if name not in schemas or _without_prose(schemas[name]) != _schema(name, wire=True):
            raise ValueError(f"{name} command schema drift")
    for action in ROOM_ACTIONS:
        if action not in schemas or _without_prose(schemas[action]) != _ROOM_COMMAND_SCHEMA:
            raise ValueError(f"{action} command schema drift")
    for action in GESTURES:
        if action not in schemas or _without_prose(schemas[action]) != _NO_ARGUMENTS:
            raise ValueError(f"{action} command schema drift")
    untooled = schemas.keys() - _DESCRIPTIONS.keys() - set(ROOM_ACTIONS) - set(GESTURES)
    if untooled:
        raise ValueError(f"served commands no tool reaches: {sorted(untooled)}")


def room_command(args: dict) -> tuple[str, dict]:
    """The served command and arguments a `room_device` call stands for."""
    return args["action"], {"room": args["room"]}


def gesture_command(args: dict) -> tuple[str, dict]:
    """The served command a `gesture` call stands for; it takes nothing."""
    return args["action"], {}


def validate_arguments(name: str, args: dict) -> str | None:
    """Model mistakes are tool refusals; contract drift is checked separately.

    `name` is an offered tool: `CommandEnvironment.call` refuses any other first.
    """
    schema = TOOL_SCHEMAS[name]
    if (
        set(args) - schema["properties"].keys()
        or not set(schema.get("required", ())) <= args.keys()
    ):
        return "unexpected or missing arguments"
    if name in _SELECTORS and sum(value is not None for value in args.values()) != 1:
        return f"{name} requires exactly one of {', '.join(_SELECTORS[name])}"
    if name == "room_device" and args.get("action") not in ROOM_ACTIONS:
        return f"action must be one of {', '.join(ROOM_ACTIONS)}"
    if name == "gesture" and args.get("action") not in GESTURES:
        return f"action must be one of {', '.join(GESTURES)}"
    for key, value in args.items():
        if key == "hand":
            hands = schema["properties"]["hand"]["anyOf"][0]["enum"]
            if value is not None and value not in hands:
                return f"hand must be {', '.join(hands)} or null"
        elif value is None and {"type": "null"} in schema["properties"][key].get("anyOf", ()):
            continue  # The schema says null: an optional argument left out.
        elif not isinstance(value, str) or re.search(r"\S", value) is None:
            return f"{key} must be a nonempty string"
    return None
