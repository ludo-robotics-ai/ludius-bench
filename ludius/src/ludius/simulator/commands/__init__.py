"""Every command the robot has, one family per module.

Commands own their arguments, resources and execution. Geometry helpers own
shared movement and search routing. The debug page reads the exported JSON
Schema to build its forms.

`COMMANDS` is the set. Object and person descriptions meet their catalogue
through the matcher. Room movement names an exact public room without
requiring sight. Plans live on the running command, which the scene records;
the engine keeps the command object for its lifetime (`Simulator._reader`).
Room movement and search replace remaining recorded plans at committed state
transitions. Search preserves entry and completed coverage milestones.

A refusal is the platform speaking to the control system, so it says what the
robot cannot do — never which catalogue ids the matcher returned or which spot
the simulator stood a body on. Those are the simulator's own vocabulary, and a
message carrying them hands the system under evaluation names no real robot
API would. Nothing is lost to a debugger: the matcher writes every resolution
to the run's own `resolutions.json` the moment it answers, refused or not.

And the platform only refuses what it can know by itself: its own hands, its
own arguments, a sentence matching nothing it perceives. Everything that would
take omniscience — that a sofa cannot be lifted, that a receiver's hands are
full — is found out the way a robot finds things out: `out_of_reach` without
the clock moving when nothing is even in reach, `failed` with the span spent
when the attempt itself comes back empty. What the body learned by trying
rides on the result as its `reason` (`Command.REASONS`), and so does a
person taking the thing the hand was closing on (`Command.COLLISION_REASONS`);
any other `failed` the world caused under the command carries none.
"""

from ludius.simulator.commands.base import Command, CommandPlan, Stop
from ludius.simulator.commands.devices import (
    CURTAIN_SECONDS,
    SWITCH_SECONDS,
    RoomCommand,
    Vacuum,
    room_state,
    vacuum_legs,
)
from ludius.simulator.commands.gesture import GESTURE_SECONDS, Gesture
from ludius.simulator.commands.hands import (
    HANDOVER_SECONDS,
    PICKUP_SECONDS,
    PLACE_SECONDS,
    Handover,
    Pickup,
    Place,
    PutInside,
    Receive,
    give_refusal,
    giving_hand,
    take_refusal,
)
from ludius.simulator.commands.knock import KNOCK_SECONDS, Knock
from ludius.simulator.commands.registry import COMMANDS, build, command_schemas
from ludius.simulator.commands.speech import (
    MIN_UTTERANCE_SECONDS,
    SECONDS_PER_WORD,
    Say,
    utterance_seconds,
)
from ludius.simulator.commands.walk import (
    SPEED_M_S,
    TURN_FULL_S,
    Moveto,
    Search,
    Turnto,
    Walk,
    still_in_view,
)
from ludius.simulator.world import surface_spots

__all__ = [
    "COMMANDS",
    "CURTAIN_SECONDS",
    "GESTURE_SECONDS",
    "HANDOVER_SECONDS",
    "KNOCK_SECONDS",
    "MIN_UTTERANCE_SECONDS",
    "PICKUP_SECONDS",
    "PLACE_SECONDS",
    "SECONDS_PER_WORD",
    "SPEED_M_S",
    "SWITCH_SECONDS",
    "TURN_FULL_S",
    "Command",
    "CommandPlan",
    "Gesture",
    "Handover",
    "Knock",
    "Moveto",
    "Pickup",
    "Place",
    "PutInside",
    "Receive",
    "RoomCommand",
    "Say",
    "Search",
    "Stop",
    "Turnto",
    "Vacuum",
    "Walk",
    "build",
    "command_schemas",
    "give_refusal",
    "giving_hand",
    "room_state",
    "still_in_view",
    "surface_spots",
    "take_refusal",
    "utterance_seconds",
    "vacuum_legs",
]
