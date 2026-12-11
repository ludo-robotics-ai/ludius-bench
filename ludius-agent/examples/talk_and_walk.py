"""A toolset that only talks and walks between rooms: `--tools examples/talk_and_walk.py`."""

from ludius_agent.binding import ToolDecl
from ludius_agent.environment.robot_tools import MEMORY_FETCH
from ludius_agent.environment.toolset import Toolset


def _one_string(key: str) -> dict:
    return {
        "type": "object",
        "properties": {key: {"type": "string", "minLength": 1}},
        "required": [key],
        "additionalProperties": False,
    }


class TalkAndWalk(Toolset):
    quiet = frozenset({"say", "walk"})

    def declare(self, schemas, memory):
        missing = {"say", "moveto"} - schemas.keys()
        if missing:
            raise ValueError(f"serve offers no {sorted(missing)}")
        return (
            ToolDecl("say", "Say something aloud to the people in the room.", _one_string("text")),
            ToolDecl("walk", "Walk into the named room.", _one_string("room")),
            *((MEMORY_FETCH,) if memory else ()),
        )

    def translate(self, call, running):
        key = "text" if call.tool == "say" else "room"
        if set(call.args) != {key} or not isinstance(call.args[key], str):
            return f"{call.tool} takes one string, {key}"
        if call.tool == "say":
            return "say", {"text": call.args["text"]}
        return "moveto", {"room": call.args["room"]}

    def accepted(self, call, command_id, running):
        return f"Started {command_id}."

    def finished(self, event, call):
        return f"{call.tool} {event.command_id} ended: {event.reason or event.output}", True


TOOLSET = TalkAndWalk()
