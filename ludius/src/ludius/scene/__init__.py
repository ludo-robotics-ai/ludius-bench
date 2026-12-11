"""The scene JSON — the schema, and nothing that reads a `.blend`.

The seam between the half that decides what is true and the half that draws it.
It stops being a seam the moment the schema knows what draws it, which is why
`test_scene_purity.py` checks that this package reaches neither `simulator/` nor
`bpy`.
"""

from ludius.scene.model import (
    DEVICE_WORDS,
    HANDOVER_GIVE_AT,
    THING_KIND,
    VACUUM_APPEARS_AT_S,
    VACUUM_CLEANS_AT_S,
    VACUUM_LEAVES_AT_S,
    VACUUM_LEG_S,
    VACUUM_SECONDS,
    PersonInScene,
    RenderView,
    RobotInScene,
    RoomState,
    RunningCommand,
    Scene,
    Spill,
    ThingInScene,
)
from ludius.scene.vocabulary import (
    CLIMATES,
    CURTAIN_STATES,
    GESTURES,
    LIQUIDS,
    MOODS,
    POWERS,
    Body,
    Climate,
    CurtainState,
    Gesture,
    Liquid,
    Mood,
    Occupation,
    Posture,
    Power,
)

__all__ = [
    "CLIMATES",
    "CURTAIN_STATES",
    "DEVICE_WORDS",
    "GESTURES",
    "HANDOVER_GIVE_AT",
    "LIQUIDS",
    "MOODS",
    "POWERS",
    "THING_KIND",
    "VACUUM_APPEARS_AT_S",
    "VACUUM_CLEANS_AT_S",
    "VACUUM_LEAVES_AT_S",
    "VACUUM_LEG_S",
    "VACUUM_SECONDS",
    "Body",
    "Climate",
    "CurtainState",
    "Gesture",
    "Liquid",
    "Mood",
    "Occupation",
    "PersonInScene",
    "Posture",
    "Power",
    "RenderView",
    "RobotInScene",
    "RoomState",
    "RunningCommand",
    "Scene",
    "Spill",
    "ThingInScene",
]
