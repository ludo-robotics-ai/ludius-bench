"""How served commands become the model's tools: the seat `--tools` fills.

A toolset declares the tools and which of them start quietly, turns a call into
the served command it issues, and words the answers. `CommandEnvironment` does
the rest: unknown tools, call ID reuse, answering `memory_fetch`, issuing,
command IDs and event delivery.
"""

import hashlib
import importlib.util
import json
import sys
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from ludius_agent.binding import Call, ToolDecl

from .robot_tools import (
    GESTURES,
    MEMORY_FETCH,
    ROOM_ACTIONS,
    TOOLS,
    gesture_command,
    room_command,
    validate_arguments,
    verify_commands,
)
from .wire import CommandResult

#: The reason ludius gives a command the robot's own stop cut short
#: (`simulator/engine/core.py`, the cut's `CommandResult`). A different wording there
#: falls back to waking the model, which costs a turn and hides nothing.
STOPPED = "stopped"

# A tool that answers at once gave the reason for the next turn: a memory, or a
# stop that freed the voice for the line the model meant to say next.
# The room and gesture commands are named for a run that offers the served
# commands themselves, where each is a tool of its own.
_QUIET = frozenset(
    (
        *(tool.name for tool in TOOLS if tool.name not in ("memory_fetch", "stop")),
        *ROOM_ACTIONS,
        *GESTURES,
    )
)


class Toolset(ABC):
    """One object serves every episode of a run; everything a call needs is passed in."""

    @property
    @abstractmethod
    def quiet(self) -> frozenset[str]:
        """The tools whose successful start does not wake the model."""

    @abstractmethod
    def declare(self, schemas: dict, memory: bool) -> tuple[ToolDecl, ...]:
        """The tools offered, in the order the model reads them, from `/commands`
        (served command name -> JSON schema). Raise when the served commands are
        not what the tools were written for. With `memory`, place `robot_tools.MEMORY_FETCH`
        among them once; the environment answers it. Without, leave it out."""

    @abstractmethod
    def translate(self, call: Call, running: Mapping[str, str]) -> tuple[str, dict] | str:
        """The served command and arguments a call issues, or the reason it is
        refused. `call.tool` is a declared tool other than `memory_fetch`.
        `running` maps each running command ID to the tool it was called as."""

    @abstractmethod
    def accepted(self, call: Call, command_id: str, running: Mapping[str, str]) -> str:
        """The call's answer once serve accepted its command as `command_id`;
        `running` already holds it."""

    @abstractmethod
    def finished(self, event: CommandResult, call: Call) -> tuple[str, bool]:
        """What the model reads when the command `call` issued ends, and whether
        that wakes it."""


def _wakes(event: CommandResult, call: Call) -> bool:
    # What the robot did to itself is no news: a stop already answered,
    # and the line it cut was cut by the model's own call.
    return call.tool != "stop" and event.reason != STOPPED


class DefaultToolset(Toolset):
    """This suite's hand-written tools (`robot_tools.py`), answered in sentences."""

    quiet = _QUIET

    def declare(self, schemas, memory):
        verify_commands(schemas)
        return tuple(tool for tool in TOOLS if memory or tool != MEMORY_FETCH)

    def translate(self, call, running):
        args = dict(call.args)
        reason = validate_arguments(call.tool, args)
        if reason:
            return reason
        if call.tool == "room_device":
            return room_command(args)
        if call.tool == "gesture":
            return gesture_command(args)
        if call.tool == "stop":
            if args["id"] not in running:
                return f"{args['id']} is not running"
            return "stop", {"command_id": args["id"]}
        return call.tool, args

    def accepted(self, call, command_id, running):
        if call.tool == "stop":
            # The world lets go of what the target held as it accepts the stop,
            # so the answer is the stop itself; both completions still arrive.
            target = call.args["id"]
            return f"Stopped {target} ({running[target]}). What it held is free now."
        return (
            f"Tool running in background with ID: {command_id}. "
            "You will be notified when it completes."
        )

    def finished(self, event, call):
        # The reason is the word to act on; `out_of_reach` and `no_room`
        # stay in the payload for whoever reads the journal.
        outcome = f"failed: {event.reason}" if event.reason else event.output
        return f"{event.command_id} ({call.tool}): {outcome}", _wakes(event, call)


class ServedToolset(Toolset):
    """The benchmark's commands as it serves them: one tool a command under its
    own name, description and schema, arguments passed on unchecked (the world
    checks its own commands), and the world's answers as JSON."""

    quiet = _QUIET

    def declare(self, schemas, memory):
        verify_commands(schemas)
        served = tuple(
            ToolDecl(
                name,
                schema.get("description", ""),
                {
                    key: value
                    for key, value in schema.items()
                    if key not in ("title", "description")
                },
            )
            for name, schema in schemas.items()
        )
        return served + ((MEMORY_FETCH,) if memory else ())

    def translate(self, call, running):
        return call.tool, dict(call.args)

    def accepted(self, call, command_id, running):
        return json.dumps({"command_id": command_id})

    def finished(self, event, call):
        text = json.dumps(
            {
                "kind": "command_result",
                "command_id": event.command_id,
                "command": event.command,
                "output": event.output,
                **({"reason": event.reason} if event.reason else {}),
            }
        )
        return text, _wakes(event, call)


BUILTIN = {"default": DefaultToolset, "served": ServedToolset}


@dataclass(frozen=True)
class Loaded:
    """A toolset and how provenance names it, loaded once for the whole run."""

    toolset: Toolset
    provenance: dict[str, str]


def load(source: str) -> Loaded:
    """The toolset `source` names: a builtin name, or a `.py` file whose
    module-level `TOOLSET` is a `Toolset`, recorded by its absolute path and the
    sha256 of the bytes executed."""
    if source in BUILTIN:
        return Loaded(BUILTIN[source](), {"builtin": source})
    path = Path(source).resolve()
    if path.suffix != ".py":
        raise ValueError(f"tools is {', '.join(BUILTIN)} or a .py file; got {source!r}")
    code = path.read_bytes()
    spec = importlib.util.spec_from_file_location(f"ludius_agent_toolset_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    exec(compile(code, path, "exec"), module.__dict__)
    if "TOOLSET" not in module.__dict__:
        raise ValueError(f"{path} defines no module-level TOOLSET")
    if not isinstance(module.TOOLSET, Toolset):
        raise TypeError(f"{path}: TOOLSET is a {type(module.TOOLSET).__name__}, not a Toolset")
    return Loaded(module.TOOLSET, {"path": str(path), "sha256": hashlib.sha256(code).hexdigest()})
