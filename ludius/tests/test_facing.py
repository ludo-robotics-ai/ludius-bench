"""The yaw really points the forward at the target.

Its own file because importing the renderer loads `bpy`, which costs a second
the rest of the suite has no use for — the same reason `test_bake_reasons.py`
stands alone.

The identity under test: `pose()` turns the base by the yaw, and the camera's
forward comes out as `(cos yaw, sin yaw)` in world x-y. At pi/2 that is +Y,
which is what the old fixed `FACING_YAW` pinned every robot to — so the last
case is also the statement that the old behaviour is a special case of the new.
"""

from __future__ import annotations

import math

import pytest

from ludius.simulator.render.equirect import yaw_towards


@pytest.mark.parametrize(
    ("standing", "target"),
    [
        ((1.0, 2.0, 0.14), (4.0, 6.0, 0.14)),  # off-axis, both deltas positive
        ((1.0, 2.0, 0.14), (-2.0, 7.0, 0.14)),  # dx negative
        ((1.0, 2.0, 0.14), (0.0, -5.0, 0.14)),  # both negative
        ((1.0, 2.0, 0.14), (6.0, 0.0, 0.14)),  # dy negative
        ((0.0, 0.0, 0.14), (0.0, 3.0, 0.14)),  # due +Y: the old FACING_YAW case
    ],
)
def test_the_forward_lands_on_the_target(standing, target) -> None:
    yaw = yaw_towards(standing, target)
    forward = (math.cos(yaw), math.sin(yaw))
    dx, dy = target[0] - standing[0], target[1] - standing[1]
    length = math.hypot(dx, dy)
    assert forward[0] == pytest.approx(dx / length, abs=1e-9)
    assert forward[1] == pytest.approx(dy / length, abs=1e-9)


def test_due_north_is_the_old_fixed_yaw() -> None:
    """pi/2 is what falls out when the target is due north (+Y)."""
    assert yaw_towards((0, 0, 0), (0, 1, 0)) == pytest.approx(math.pi / 2)
