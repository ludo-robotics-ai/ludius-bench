"""The holds: reading what the grip bake published.

The grasp bake solves where every pickable kind sits in each hand and publishes
the table to `<scratch>/grasp/grips.json` — the holding-things and
pickup-and-place notes record how. This module reads it back and checks it
whole: every published kind must carry a row for both hands and both carry
poses, because a kind that can be seen but not held is a crash at load, not a
surprise at the first pickup. Nothing here opens a `.blend`.
"""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ludius.component import scratch_root
from ludius.scene.vocabulary import HANDS, Hand
from ludius.things import load_thing_kinds

# The two arm carries the bake drew and verified: held out, and hanging.
POSES = ("forearm_forward", "arm_down")

Row4 = tuple[float, float, float, float]


class Grip(BaseModel):
    """One hold, as the renderer will wear it: where the object sits against
    the palm, where the fingers stop on it, and the carry arm as verified."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    palm_from_object: tuple[Row4, Row4, Row4, Row4]
    # (joint name, radians), sorted — the same shape `RobotInScene.joints` has,
    # so a consumer overrides an arm without reshaping anything. `fingers` is
    # the hand closed on the thing; `arm` is the carry the bake verified, wrist
    # included, which is what keeps an upright kind level — the bake searched
    # for it against posed geometry, so no renderer can re-derive it.
    fingers: tuple[tuple[str, float], ...] = Field(min_length=1)
    # Exactly the arm's seven joints, the way `pose_arm` verified them — a bake
    # regression that lost the wrist would otherwise pass silently and only
    # surface as a subtly tilted render.
    arm: tuple[tuple[str, float], ...] = Field(min_length=7, max_length=7)

    @model_validator(mode="after")
    def _is_a_rigid_transform_shape(self) -> Grip:
        """The bottom row of an affine transform is fixed; anything else here
        means the bake wrote the matrix transposed or truncated.

        Exact equality on purpose, not an oversight: the bake writes this row
        literally and IEEE composition preserves it bit-for-bit — the bottom
        row of `A @ B` is `[0, 0, 0, 1] @ B`, and `0.0 * x`, `1.0 * x` and
        sums of exact zeros carry no rounding. Noise here is therefore not
        float fuzz to tolerate but a non-affine matrix to crash on; a writer
        that ever smears the row normalises before publishing."""
        if self.palm_from_object[3] != (0.0, 0.0, 0.0, 1.0):
            raise ValueError(
                f"palm_from_object bottom row is {self.palm_from_object[3]}, not (0, 0, 0, 1)"
            )
        return self


def load_grips(scratch: Path | None = None) -> dict[tuple[str, Hand, str], Grip]:
    """Every published hold, keyed (kind, hand, pose) — validated whole.

    The kinds the coverage is checked against come off the object indexes in
    the same scratch, so the two publishes cannot be read from different roots.
    """
    table = scratch_root(scratch) / "grasp" / "grips.json"
    if not table.is_file():
        raise FileNotFoundError(f"{table} is not there; install the week with tools/fetch.py week")
    rows = json.loads(table.read_text())
    if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
        raise ValueError(f"{table} is not a list of rows — a bad publish, not a bake")

    kinds = load_thing_kinds(scratch)
    grips: dict[tuple[str, Hand, str], Grip] = {}
    for row in rows:
        missing_fields = [
            f
            for f in ("object", "side", "pose", "palm_from_object", "fingers", "arm")
            if f not in row
        ]
        if missing_fields:
            raise ValueError(f"a grips row is missing {missing_fields} — re-run the bake")
        key = (row["object"], row["side"], row["pose"])
        for field in ("fingers", "arm"):
            if not isinstance(row[field], dict):
                raise ValueError(
                    f"{key} carries {field} as {type(row[field]).__name__}, not a "
                    "joint-name-to-radians mapping — re-run the bake"
                )
        if row["side"] not in HANDS or row["pose"] not in POSES:
            raise ValueError(f"{key} names a hand or pose this code does not know")
        if key in grips:
            raise ValueError(f"{key} is in the table twice — one hold per kind, hand and pose")
        if row["object"] not in kinds:
            raise ValueError(
                f"{key} is a hold for a kind the object indexes do not publish — "
                "the table and the indexes disagree; re-run the bake"
            )
        strangers = sorted(
            n for n in (*row["fingers"], *row["arm"]) if not n.startswith(f"{row['side']}_")
        )
        if strangers:
            raise ValueError(f"{key} moves joints on the other arm: {strangers}")
        # The two override disjoint joints: fingers are the hand, arm is the
        # rest. One name in both would make the carried pose depend on update
        # order, which is a picture nobody could reproduce.
        crossed = sorted(set(row["fingers"]) & set(row["arm"]))
        if crossed:
            raise ValueError(f"{key} names {crossed} as both finger and arm — re-run the bake")
        if not (
            isinstance(row["palm_from_object"], list)
            and all(isinstance(r, list) for r in row["palm_from_object"])
        ):
            raise ValueError(
                f"{key} carries palm_from_object as something other than a list of rows — "
                "re-run the bake"
            )
        grips[key] = Grip(
            palm_from_object=tuple(tuple(r) for r in row["palm_from_object"]),
            fingers=tuple(sorted(row["fingers"].items())),
            arm=tuple(sorted(row["arm"].items())),
        )

    unheld = sorted(
        (kind, hand, pose)
        for kind in kinds
        for hand in HANDS
        for pose in POSES
        if (kind, hand, pose) not in grips
    )
    if unheld:
        raise ValueError(
            f"{len(unheld)} published kinds have no hold, first {unheld[0]} — "
            "every kind a scene can show must be holdable in both hands; re-run the grip bake"
        )
    return grips
