"""How the robot's arms stand: the everyday stance, and the carries the bake wears.

At URDF zero the G1's arms point straight forward, so every pose here is written
as a departure from that rather than from a rest the file does not describe.

Both carries are one-handed and the other arm hangs. Which arm holds is an
argument, not a fact of the pose: `arm(side, ...)` names its joints from `side`,
so the left-handed and two-handed versions are calls nobody has made yet rather
than code nobody has written.

In the package rather than beside the grip bake, because the tables have two
readers now: the bake verifies its carries against these joints, and the render
wears `REST` — both arms in the same hanging carry — on every body nothing has
posed. One table, so the stance a free arm wears and the hang the bake verified
a holding arm against cannot drift apart.
"""

from __future__ import annotations

# **The elbow is what lowers this arm, not the shoulder.** At URDF zero the G1's
# upper arm already hangs — the shoulder is at z=+0.292 and the elbow at +0.105 —
# and the forearm sticks straight out in front. So the file's own zero is nearly
# pose one, and swinging the shoulder from it raises the arm behind the robot
# rather than dropping it. Measured, because guessing it the other way produced a
# chicken wing that rendered without complaint.
#
# Held out in front: the G1's idle, with the elbow just off the file's zero so
# the forearm slopes rather than sitting at a set square.
FOREARM_FORWARD = {
    "shoulder_pitch_joint": 0.0,
    "shoulder_roll_joint": 0.10,
    "shoulder_yaw_joint": 0.0,
    "elbow_joint": 0.18,
}

# Straight down beside the thigh. `elbow_joint` at 1.5 folds the forearm from
# horizontal to vertical, which with the upper arm already hanging is the whole
# arm extended — the palm lands at z=-0.12, the lowest this arm reaches.
ARM_DOWN = {
    "shoulder_pitch_joint": 0.0,
    "shoulder_roll_joint": 0.07,
    "shoulder_yaw_joint": 0.0,
    "elbow_joint": 1.50,
}

POSES = {"forearm_forward": FOREARM_FORWARD, "arm_down": ARM_DOWN}

# Abduction is negative on the right and positive on the left: the roll axis is
# +X on both arms, so the same sign swings them opposite ways. Written as a sign
# rather than two tables so that `roll_extra` always means "further from the
# body" whichever hand is holding.
ROLL_SIGN = {"right": -1.0, "left": 1.0}

WRIST_JOINTS = ("wrist_roll_joint", "wrist_pitch_joint", "wrist_yaw_joint")


def arm(side: str, pose: str, roll_extra: float = 0.0, wrist: tuple = (0.0, 0.0, 0.0)) -> dict:
    """One arm's seven joints, for this pose and this side."""
    if pose not in POSES:
        raise KeyError(f"no pose {pose!r}; have {sorted(POSES)}")
    values = dict(POSES[pose])
    values["shoulder_roll_joint"] = ROLL_SIGN[side] * (values["shoulder_roll_joint"] + roll_extra)
    named = {f"{side}_{name}": value for name, value in values.items()}
    named.update({f"{side}_{name}": angle for name, angle in zip(WRIST_JOINTS, wrist, strict=True)})
    return named


# The everyday stance: both arms hanging at the sides, the bake's own carry on
# a body holding nothing. Every render wears this beneath the scene's joints —
# at URDF zero the forearms stick straight out, and a robot that walks the
# house presenting its palms reads as offering something to nobody.
REST = {**arm("right", "arm_down"), **arm("left", "arm_down")}


def worn(
    scene_joints: tuple[tuple[str, float], ...],
    grip_joints: dict[str, float],
    gesture: str | None = None,
) -> dict[str, float]:
    """The joints the robot's body wears in a frame, layered loudest last.

    The stance underneath everything, the scene's own joints over it, a held
    thing's grip over both, and a running gesture over all of it. The grip
    never actually contests the scene — `things.carried` refuses a scene that
    poses a held arm's joints itself — and a gesture never meets a grip, since
    a gesture command is refused while a hand holds anything; the order here
    is what makes those checks the only writers that matter.
    """
    return {**REST, **dict(scene_joints), **grip_joints, **(GESTURES[gesture] if gesture else {})}


# The robot's own body language: one arm pose per gesture command, worn over
# REST for the command's span and nothing else — a gesture is a running
# command, never a scene field, so a stopped one lowers the arms by leaving
# `running`. The arms were placed by eye against renders of the robot and
# reviewed; the wrists were then found
# by a grid search over the URDF's own forward kinematics for what each
# gesture has to show — a palm forward, a palm up, palms facing, a thumb on
# top — and `tests/test_gestures.py` holds every pose to those targets the
# same way, so a retuned joint that turns a palm the wrong way fails there
# rather than in a picture. Joint signs, for the next edit: negative shoulder
# pitch raises the arm forward, `ROLL_SIGN` abducts, a negative right (positive
# left) shoulder yaw turns the forearm across the chest, the elbow folds the
# forearm up below zero and straightens at +1.5, and the three wrist joints
# are written per side as the search found them.
#
# An open hand. The Dex3's thumb is hinged on the outer edge of the palm and
# at zero stands straight out of it; rotated in (thumb_0), flexed at the base
# (thumb_1) and bent at the tip (thumb_2) its last segment lies in the palm's
# plane pointing toward the midline, spread about 45 degrees from the fingers
# — where a person's thumb is on an open hand. Found by the same search as
# the wrists, on the thumb's distal segment (the base-to-tip vector never
# leaves the palm's normal by more than 40 degrees, and misled the first
# version into a thumb that pointed outward). The thumb joints run the other
# way on the left, so the mirror is written out rather than derived.
_OPEN_HAND = {
    "right_hand_thumb_0_joint": -1.04,
    "right_hand_thumb_1_joint": -1.04,
    "right_hand_thumb_2_joint": -0.52,
    "left_hand_thumb_0_joint": -1.04,
    "left_hand_thumb_1_joint": 1.04,
    "left_hand_thumb_2_joint": 0.52,
}
# The open hand with the two fingers curled: the thumb stands off the fist.
_THUMB_FIST = {
    **_OPEN_HAND,
    **{
        f"right_hand_{f}_joint": v
        for f, v in (("index_0", 1.5), ("index_1", 1.7), ("middle_0", 1.5), ("middle_1", 1.7))
    },
    **{
        f"left_hand_{f}_joint": -v
        for f, v in (("index_0", 1.5), ("index_1", 1.7), ("middle_0", 1.5), ("middle_1", 1.7))
    },
}


def _gesture_arm(
    side: str,
    pitch: float,
    roll: float,
    yaw: float,
    elbow: float,
    wrist: tuple[float, float, float],
) -> dict[str, float]:
    """One arm: shoulder roll and yaw mirrored by side, the wrist as written."""
    sign = ROLL_SIGN[side]
    return {
        f"{side}_shoulder_pitch_joint": pitch,
        f"{side}_shoulder_roll_joint": sign * roll,
        f"{side}_shoulder_yaw_joint": sign * yaw,
        f"{side}_elbow_joint": elbow,
        f"{side}_wrist_roll_joint": wrist[0],
        f"{side}_wrist_pitch_joint": wrist[1],
        f"{side}_wrist_yaw_joint": wrist[2],
    }


# Positive pitch tips the torso forward (+X).
BOW_RAD = 0.45


GESTURES: dict[str, dict[str, float]] = {
    # Both hands up beside the head, palms forward, fingers up.
    "wave_hands": {
        **_gesture_arm("right", -1.4, 0.5, 0.0, 0.1, (-1.37, 0.19, -0.21)),
        **_gesture_arm("left", -1.4, 0.5, 0.0, 0.1, (1.23, 0.19, 0.39)),
        **_OPEN_HAND,
    },
    # Both forearms out low, palms up, fingers forward: laying it out.
    "explain": {
        **_gesture_arm("right", -0.3, 0.5, 0.0, -0.2, (1.83, -0.21, -0.41)),
        **_gesture_arm("left", -0.3, 0.5, 0.0, -0.2, (-1.97, -0.21, 0.39)),
        **_OPEN_HAND,
    },
    # The right arm held out to the person, palm up: here, this.
    "suggest": {
        **_gesture_arm("right", -0.8, 0.3, 0.0, 0.6, (1.83, -0.01, -0.21)),
        **arm("left", "arm_down"),
        **{k: v for k, v in _OPEN_HAND.items() if k.startswith("right")},
    },
    # Both arms straight up in a wide V, palms forward.
    "cheer": {
        **_gesture_arm("right", -2.4, 0.85, 0.0, 1.2, (-1.17, -0.21, -0.21)),
        **_gesture_arm("left", -2.4, 0.85, 0.0, 1.2, (1.23, -0.21, 0.19)),
        **_OPEN_HAND,
    },
    # Both hands upright before the chest, palms facing each other, four
    # centimetres apart.
    "thank": {
        **_gesture_arm("right", -0.2, 0.05, -0.9, -0.75, (-0.97, -0.21, -0.61)),
        **_gesture_arm("left", -0.2, 0.05, -0.9, -0.75, (1.03, -0.21, 0.79)),
        **_OPEN_HAND,
    },
    # Both fists held forward at chest height, thumbs on top.
    "thumbs_up": {
        **_gesture_arm("right", -0.5, 0.4, 0.0, -0.4, (0.43, 0.39, -0.21)),
        **_gesture_arm("left", -0.5, 0.4, 0.0, -0.4, (-0.37, 0.39, 0.39)),
        **_THUMB_FIST,
    },
    # Both forearms raised out to the sides, palms up, fingers outward.
    "shrug": {
        **_gesture_arm("right", 0.0, 0.9, 0.0, -0.6, (1.83, -1.01, -0.81)),
        **_gesture_arm("left", 0.0, 0.9, 0.0, -0.6, (-1.57, -1.21, 0.99)),
        **_OPEN_HAND,
    },
    # A bow from the waist, arms hanging at the sides: the polite greeting of a
    # Korean household. About 26 degrees, short of the waist's 30-degree limit;
    # the head-mounted camera dips with it while it lasts.
    "bow": {"waist_pitch_joint": BOW_RAD},
}


# The free arm of a two-handed handover: held out like the offered carry,
# turned in towards the midline, the hand open and palm up beside the one that
# gives. Not beneath it: the G1's arms are too short for the free hand to
# reach under the giving wrist without the elbow passing through the torso,
# measured at ten centimetres short or more, so this is the two-handed offer
# the body can make. The wrists were found by the gestures' grid search, and
# `test_gestures` holds the palm up, the fingers forward and the hand inside
# the elbow.
ALONGSIDE: dict[str, dict[str, float]] = {
    side: {
        **_gesture_arm(side, 0.0, 0.10, -0.5, 0.18, wrist),
        **{k: v for k, v in _OPEN_HAND.items() if k.startswith(side)},
    }
    for side, wrist in (("right", (1.79, -0.45, 0.25)), ("left", (-1.79, -0.45, -0.25)))
}
