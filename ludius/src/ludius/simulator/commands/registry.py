"""The one table of commands by name, built from the families, and the two
readers of it: the schemas the page builds its forms from, and `build`."""

from __future__ import annotations

from ludius.simulator.commands import devices, gesture, hands, knock, speech, walk
from ludius.simulator.commands.base import Command, Stop

# In the order the page lists them; a family's own table keeps its order. The
# family is the module a command comes from, and what the materials document
# names it under, so a prompt can render one line per family.
FAMILIES: dict[str, dict[str, type[Command]]] = {
    "knock": knock.COMMANDS,
    "speech": speech.COMMANDS,
    "stop": {"stop": Stop},
    "walk": walk.COMMANDS,
    "hands": hands.COMMANDS,
    "gesture": gesture.COMMANDS,
    "devices": devices.COMMANDS,
}
COMMANDS: dict[str, type[Command]] = {
    name: cls for table in FAMILIES.values() for name, cls in table.items()
}


def command_schemas() -> dict[str, dict]:
    """What the page reads. Nothing offers a fixed set of choices yet, so nothing
    is filled in against the scene; when a command does, this is where that
    happens and the page still only sees JSON Schema."""
    return {name: cls.model_json_schema() for name, cls in COMMANDS.items()}


def commands() -> dict[str, dict]:
    """The robot commands as the materials document lists them: each name's
    family, argument schema, the resources it holds, and its fixed span in
    seconds (None where its plan or its words price it)."""
    return {
        name: {
            "family": family,
            "schema": cls.model_json_schema(),
            "resources": sorted(cls.RESOURCES),
            "span_s": cls.SPAN,
        }
        for family, table in FAMILIES.items()
        for name, cls in table.items()
    }


def build(name: str, arguments: dict) -> Command:
    if name not in COMMANDS:
        raise KeyError(f"no command {name!r}; have {sorted(COMMANDS)}")
    return COMMANDS[name].model_validate(arguments)
