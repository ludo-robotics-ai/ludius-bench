"""The bake's sight rays, on hand-built geometry.

Its own file because `mathutils` only imports after `bpy` has loaded, which
costs a second the rest of the suite has no use for — `test_facing.py`'s own
arrangement. No `.blend` is opened; the trees are built from polygons here.
"""

from __future__ import annotations

import bpy  # noqa: F401  — loads the Blender runtime mathutils needs
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from ludius.house.bake.sight import SIGHT_EPS_M, Rays


class _Named:
    """The sliver of a Blender object `Rays` reads: its name."""

    def __init__(self, name: str) -> None:
        self.name = name


def wall_at_x(x: float, name: str = "wall"):
    """A floor-to-ceiling quad in the x=`x` plane, spanning y in [-1, 1]."""
    tree = BVHTree.FromPolygons(
        [(x, -1.0, 0.0), (x, 1.0, 0.0), (x, 1.0, 3.0), (x, -1.0, 3.0)],
        [(0, 1, 2, 3)],
    )
    return (_Named(name), tree, (Vector((x, -1.0, 0.0)), Vector((x, 1.0, 3.0))))


def test_a_wall_between_eye_and_target_blocks() -> None:
    rays = Rays([wall_at_x(1.0)])
    assert not rays.clear((0.0, 0.0, 1.5), (2.0, 0.0, 1.5))


def test_open_air_is_clear() -> None:
    rays = Rays([wall_at_x(5.0)])  # present, but nowhere near the segment
    assert rays.clear((0.0, 0.0, 1.5), (2.0, 0.0, 1.5))


def test_a_wall_beside_the_segment_is_pruned_not_hit() -> None:
    # The box straddles the segment's x range but sits entirely at y > 2: the
    # slab test's flat-axis branch (the segment never moves in y) must reject
    # it by the eye being outside the slab, not crash or cast.
    tree = BVHTree.FromPolygons(
        [(1.0, 2.0, 0.0), (1.0, 3.0, 0.0), (1.0, 3.0, 3.0), (1.0, 2.0, 3.0)],
        [(0, 1, 2, 3)],
    )
    beside = (_Named("beside"), tree, (Vector((1.0, 2.0, 0.0)), Vector((1.0, 3.0, 3.0))))
    rays = Rays([beside])
    assert rays.clear((0.0, 0.0, 1.5), (2.0, 0.0, 1.5))


def test_skip_exempts_the_named_object_only() -> None:
    rays = Rays([wall_at_x(1.0, "own-counter")])
    assert rays.clear((0.0, 0.0, 1.5), (2.0, 0.0, 1.5), frozenset({"own-counter"}))
    assert not rays.clear((0.0, 0.0, 1.5), (2.0, 0.0, 1.5), frozenset({"other"}))


def test_a_vertical_ray_still_prunes_and_casts() -> None:
    # Straight up: x and y are both flat axes. A ceiling quad above the eye
    # blocks; the same quad shifted aside does not.
    ceiling = BVHTree.FromPolygons(
        [(-1.0, -1.0, 2.0), (1.0, -1.0, 2.0), (1.0, 1.0, 2.0), (-1.0, 1.0, 2.0)],
        [(0, 1, 2, 3)],
    )
    over = (_Named("over"), ceiling, (Vector((-1.0, -1.0, 2.0)), Vector((1.0, 1.0, 2.0))))
    rays = Rays([over])
    assert not rays.clear((0.0, 0.0, 1.5), (0.0, 0.0, 2.5))
    assert rays.clear((5.0, 5.0, 1.5), (5.0, 5.0, 2.5))


def test_a_target_within_the_epsilon_is_trivially_seen() -> None:
    rays = Rays([wall_at_x(0.001)])
    a = (0.0, 0.0, 1.5)
    b = (SIGHT_EPS_M / 2, 0.0, 1.5)
    assert rays.clear(a, b)


def test_the_epsilon_spares_the_targets_own_lip() -> None:
    # The wall sits just short of the aim point — inside the epsilon — so the
    # cast, shortened by SIGHT_EPS_M, must not count it.
    rays = Rays([wall_at_x(1.98)])
    assert rays.clear((0.0, 0.0, 1.5), (2.0, 0.0, 1.5))
