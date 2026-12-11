"""A mood, as ARKit blendshape weights.

Mood is in the scene and never in the observation: it reaches the robot as a
face and no other way, so this table is where the state becomes a picture. The
weights are the ones the face probe measured as legible down to a 336-pixel
crop; they are read from `emotive-home-infinigen`, not imported from it.
"""

from __future__ import annotations

import math

# Channels that exist as a Left/Right pair on the Rocketbox rig. Writing one
# name sets both.
SYMMETRIC = frozenset(
    {
        "eyeBlink",
        "eyeSquint",
        "eyeWide",
        "mouthSmile",
        "mouthFrown",
        "mouthDimple",
        "mouthStretch",
        "mouthPress",
        "mouthLowerDown",
        "mouthUpperUp",
        "browDown",
        "browOuterUp",
        "cheekSquint",
        "noseSneer",
    }
)

MOOD_CHANNELS: dict[str, dict[str, float]] = {
    "neutral": {},
    # A broad smile with smiling eyes. An open jaw reads as talking or
    # surprise, and a smile of 1.00 barely lifts
    # the Rocketbox mouth corners, so the smile goes past the shape's 1.00 (`person.face.
    # _write_channels` lets a key reach the weight it is given) and the jaw stays
    # nearly shut over the teeth the lips part on.
    "joy": {
        "mouthSmile": 1.60,
        "cheekSquint": 1.00,
        "eyeSquint": 0.90,
        "eyeBlink": 0.20,
        "jawOpen": 0.12,
        "mouthDimple": 0.70,
        "mouthUpperUp": 0.50,
        "mouthLowerDown": 0.35,
    },
    "sadness": {
        "browInnerUp": 1.00,
        "mouthFrown": 0.85,
        "mouthShrugLower": 0.60,
        "eyeBlink": 0.35,
        "cheekSquint": 0.20,
    },
    "anger": {
        "browDown": 1.00,
        "eyeSquint": 0.30,
        "jawOpen": 0.50,
        "mouthStretch": 0.60,
        "noseSneer": 0.50,
        "mouthUpperUp": 0.40,
    },
    "amazement": {
        "browInnerUp": 1.00,
        "browOuterUp": 1.00,
        "eyeWide": 1.00,
        "jawOpen": 0.75,
        "mouthFunnel": 0.40,
        "mouthStretch": 0.20,
    },
    "disgust": {
        "noseSneer": 1.00,
        "mouthUpperUp": 0.80,
        "browDown": 0.60,
        "mouthShrugUpper": 0.50,
        "eyeSquint": 0.45,
        "jawOpen": 0.20,
    },
    "fear": {
        "browInnerUp": 1.00,
        "browOuterUp": 0.55,
        "eyeWide": 0.90,
        "jawOpen": 0.35,
        "mouthStretch": 0.70,
        "mouthFrown": 0.30,
    },
    # Asymmetric on purpose: a single raised lip corner. The side-specific
    # channel names are not in SYMMETRIC, so `expand` leaves them one-sided —
    # this is the one mood the face is not mirror-symmetric for.
    "contempt": {
        "mouthSmileLeft": 0.75,
        "mouthDimpleLeft": 0.55,
        "noseSneerLeft": 0.30,
        "eyeSquintLeft": 0.30,
        "browDownLeft": 0.20,
    },
    "fatigue": {
        "eyeBlink": 0.55,
        "browInnerUp": 0.30,
        "browDown": 0.20,
        "mouthFrown": 0.25,
        "cheekSquint": 0.15,
        "jawOpen": 0.08,
    },
}


# Where the eye sockets give up. Judged off closeup renders the way the mood
# weights were judged off faces: at 15 the pupils pinned to the corners and
# read as too much; 25 was the owner's pick from a 15/25/35 line-up, checked
# from four camera angles. A gaze past it clamps; eyes do not leave their
# sockets for a target behind the head.
EYE_MAX_DEG = 25.0


def gaze_angles(
    head: tuple[float, float, float],
    eyes_mid: tuple[float, float, float],
    target: tuple[float, float, float],
) -> tuple[float, float]:
    """The yaw and pitch of a target off a head's forward, in degrees.

    The forward is the horizontal line from the head bone to the eyes'
    midpoint — the eyes sit in front of the head, so that line is where the
    face points. Positive yaw is to the person's own left, positive pitch is
    up: the convention `gaze_channels` consumes. Pure, so the sign that
    decides which side is "left" is tested with numbers, like `yaw_towards`.
    """
    fx, fy = eyes_mid[0] - head[0], eyes_mid[1] - head[1]
    norm = math.hypot(fx, fy)
    if norm < 1e-6:
        raise ValueError("the eyes sit exactly over the head bone; no forward to aim from")
    fx, fy = fx / norm, fy / norm
    tx, ty, tz = (
        target[0] - eyes_mid[0],
        target[1] - eyes_mid[1],
        target[2] - eyes_mid[2],
    )
    yaw = math.degrees(math.atan2(tx * -fy + ty * fx, tx * fx + ty * fy))
    pitch = math.degrees(math.atan2(tz, math.hypot(tx, ty)))
    return yaw, pitch


def gaze_channels(yaw_deg: float, pitch_deg: float) -> dict[str, float]:
    """ARKit weights for a gaze this far off the head's forward.

    Positive yaw is to the person's own left, positive pitch is up. Looking
    left turns the left eye out (toward its temple) and the right eye in
    (toward the nose); up and down move both together. Zero angles are the
    resting gaze and move nothing.
    """
    channels: dict[str, float] = {}
    w = min(abs(yaw_deg), EYE_MAX_DEG) / EYE_MAX_DEG
    if w:
        out, inward = ("Left", "Right") if yaw_deg > 0 else ("Right", "Left")
        channels[f"eyeLookOut{out}"] = w
        channels[f"eyeLookIn{inward}"] = w
    w = min(abs(pitch_deg), EYE_MAX_DEG) / EYE_MAX_DEG
    if w:
        way = "Up" if pitch_deg > 0 else "Down"
        channels[f"eyeLook{way}Left"] = w
        channels[f"eyeLook{way}Right"] = w
    return channels


def expand(channels: dict[str, float]) -> dict[str, float]:
    """Turn each symmetric channel into its Left/Right pair."""
    out: dict[str, float] = {}
    for name, weight in channels.items():
        for target in (f"{name}Left", f"{name}Right") if name in SYMMETRIC else (name,):
            out[target] = weight
    return out
