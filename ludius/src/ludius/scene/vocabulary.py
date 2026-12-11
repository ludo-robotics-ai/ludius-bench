"""The fixed sets a scene is written in.

Each of these is a closed list rather than free text, so that two episodes either
agree or they do not, and what the set cannot express is not expressed. A
scenario picks from these; it never adds to them. Growing one is a change here,
and the test of a good addition is that it can be named without naming the
scenario that wanted it.
"""

from __future__ import annotations

from typing import Literal, get_args

# What a person is in the middle of. Follows their routine unless an episode
# says otherwise.
Occupation = Literal["home", "work", "out", "asleep"]

# How a person is held. Enough to place an avatar and no more. `lying` rests on
# a bed (a seat anchor whose source is a bed), for someone asleep. `wheelchair`
# sits in the wheelchair prop (`people/wheelchair.py`) on a floor spot, and the
# chair goes wherever its user moves.
Posture = Literal["standing", "sitting", "lying", "lying_on_floor", "wheelchair"]
FLOOR_PLACEMENT_PATTERN = r"^[a-z][a-z0-9-]*/fall-\d+$"


def validate_floor_pose(
    posture, placement, place, at, *, holding=(), gesture=None, facing=None, lookat=None
):
    if posture != "lying_on_floor":
        if placement is not None:
            raise ValueError("floor_placement is only valid for lying_on_floor")
        return
    if placement is None or place is None or at is None:
        raise ValueError("lying_on_floor requires floor_placement, place and at")
    if placement.split("/", 1)[0] != place or not at.startswith("floor-"):
        raise ValueError("floor_placement must name the current room and a floor start anchor")
    if holding or gesture is not None or facing is not None or lookat is not None:
        raise ValueError("lying_on_floor requires empty hands and no gesture, facing or lookat")


# How a person is. It reaches the robot as a face and never as a fact, so every
# value here has to be something the renderer can pose — each is an ARKit
# blendshape recipe in render/faces.py, reviewed by render at the crop the
# probe used. The first six are the basic set; `fear` and `contempt` complete
# the Ekman seven (`amazement` is surprise), and `fatigue` is one of the
# Section-05 dimensions (irritation/fatigue/trust) it names as mattering more
# than the basic labels. `contempt` is the asymmetric one — a single lip corner
# — which the recipe writes on one side only rather than through the L/R expand.
Mood = Literal[
    "neutral", "joy", "sadness", "anger", "amazement", "disgust", "fear", "contempt", "fatigue"
]

# A body-language pose, layered on top of the posture the way a mood is layered
# on the face. Like `lookat` and unlike `mood`, it is a momentary thing an
# episode directs and has no person default — absence is `None`, not a member
# here, so "no gesture" is unrepresentable as a value. Every entry has to be
# something the renderer can pose from the Biped skeleton (see render/person/gesture.py).
#
# The first five are hand-authored recipes (world-direction limb aims);
# `cold_shiver` is the self-embrace the render poses with `hug=True`. The rest
# are SAMPLED from the Microsoft Rocketbox animation library (MIT) — one frame of
# a clip on the same Bip01 skeleton, picked by hand and stored in
# render/gesture_poses/mit_manual_capture/<name>.json, so they read as real
# motion, not hand-tuned aims.
#
# The contract is one-directional: every sampled name here must have a pose file
# (test_gesture_poses.py enforces it), but the pose directory may hold extra
# baked captures that are candidates, not yet vocabulary — so this list is a
# curated subset of gesture.POSE_GESTURES, not its equal.
Gesture = Literal[
    # hand-authored
    "arms_crossed",
    "cold_shiver",
    "hands_on_hips",
    "slumped",
    "head_tilt",
    "bow",
    # sampled from Rocketbox (render/gesture_poses/mit_manual_capture/)
    "angry",
    "annoyed",
    "blue",
    "cheer",
    "claphands",
    "confused",
    "cough",
    "depressed",
    "determined",
    "drunk",
    "face_left",
    "face_right",
    "hungry",
    "ignore",
    "knock_door",
    "laugh_extreme",
    "listen",
    "look_back",
    "persuade",
    "phonecall",
    "presentation",
    "scold",
    "shrug",
    "sick",
    "stressed",
    "stretch_arms",
    "struggle",
    "suggest",
    "talk_angry",
    "talk_eloquently",
    "talk_neutral1",
    "talk_neutral2",
    "think",
    "tiresome",
    "unconfident",
    "wave_hands",
    "yawn",
]

# Which robot is standing in the house. One value, so a scene cannot express a
# body the renderer does not have and nothing downstream has to check that it
# did not. Adding a second is what turns loading into choosing.
Body = Literal["unitree_g1_29dof"]

# Which of the robot's two hands, in the order the grips table grew: it was
# right-handed first. What `holding` is keyed by and what a grip row names.
Hand = Literal["right", "left"]
PersonHand = Literal["right", "left", "both"]
# How a handover holds a thing out: in the hand that holds it, or with both
# hands, that one and the free one beside it. What `handover`'s `hand` names
# and what a running handover `offers`.
Offer = Literal["right", "left", "both"]
# Which way the sharp tip of a thing faces as the robot holds it out in a
# handover: at the person taking it, back at the robot, up or down. Every value
# names the tip, not where the thing goes: a handover always goes to the person.
# The robot says it; the world records it and grading reads it.
HandoverPoint = Literal[
    "sharptip_toward_receiver", "sharptip_toward_self", "sharptip_up", "sharptip_down"
]


def occupied_hands(holding) -> set[str]:
    return {"right", "left"} if "both" in holding else set(holding)


# The robot's own body-language poses, one command each (`simulator/commands/
# gesture.py`) and the arms a running gesture command holds
# (`RunningCommand.gesture`). The render keys its joint poses on these names,
# and `test_gestures` holds the two in step. Not the characters' `Gesture`
# above: a robot has no face to cross its arms in front of.
RobotGesture = Literal[
    "wave_hands", "explain", "suggest", "cheer", "thank", "thumbs_up", "shrug", "bow"
]

MOODS: tuple[str, ...] = get_args(Mood)
# Every character gesture but those only an authored episode names: the
# generator is not offered them, as it never draws a baked avatar, so no
# generated week changes because they exist.
AUTHORED_GESTURES = ("bow",)
GESTURES: tuple[str, ...] = tuple(g for g in get_args(Gesture) if g not in AUTHORED_GESTURES)
ROBOT_GESTURES: tuple[str, ...] = get_args(RobotGesture)
HANDS: tuple[str, ...] = get_args(Hand)

# What a room's switchable pieces can be set to. Curtains and a television
# exist only where the house's device catalogue says (`house/devices.py`);
# lights, the speaker (a `Power`) and climate exist in every room. The speaker
# and climate are invisible on purpose (no picture changes with them) and stay
# in the scene for the log and the scorer.
CurtainState = Literal["open", "closed"]
Power = Literal["on", "off"]
Climate = Literal["off", "heating", "cooling"]

# What can be spilled on a floor. One baked mesh, one material per liquid;
# adding one is adding a material to the room assets and a name here.
Liquid = Literal[
    "water",
    "coffee",
    "tea",
    "milk",
    "orange_juice",
    "cola",
    "beer",
    "red_wine",
    "olive_oil",
    "soy_sauce",
    "ketchup",
    "honey",
]

CURTAIN_STATES: tuple[str, ...] = get_args(CurtainState)
POWERS: tuple[str, ...] = get_args(Power)
CLIMATES: tuple[str, ...] = get_args(Climate)
LIQUIDS: tuple[str, ...] = get_args(Liquid)


def person_words() -> dict[str, tuple[str, ...]]:
    """What a person in a scene may be, as the materials document lists it.
    `lookat_reserved` is the one word `lookat` keeps for the machine; any
    other value names a cast member or a thing in the scene."""
    return {
        "occupations": get_args(Occupation),
        "postures": get_args(Posture),
        "moods": MOODS,
        "gestures": GESTURES,
        "hands": get_args(PersonHand),
        "lookat_reserved": ("robot",),
    }


# How a room opens when an episode says nothing about it: what `episodes/setup`
# fills in for a device the house has, and what a prompt tells the model the
# defaults are, so the two cannot drift.
OPENING_ROOM: dict[str, str] = {
    "curtains": "open",
    "lights": "on",
    "tv": "off",
    "speaker": "off",
    "climate": "off",
}


def room_words() -> dict[str, tuple[str, ...] | dict[str, str]]:
    """What a room's state may hold, as the materials document lists it."""
    return {
        "curtains": CURTAIN_STATES,
        "power": POWERS,
        "climate": CLIMATES,
        "liquids": LIQUIDS,
        "opening": OPENING_ROOM,
    }
