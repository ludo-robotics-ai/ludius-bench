"""Reading a URDF and doing its arithmetic, with no Blender in the room.

Everything here runs against `g1_fixture`, not the real robot: the G1 is a 30 MB
download, and a suite that needs a download is not a suite. What
the downloaded robot has to be — 43 revolute joints, 54 links, where its head
geometry sits — is asserted by `tools/maintainer/fetch_hub.py assets` at the moment it
arrives, which is the only moment that can be checked.

The fixture is built to be the shape that makes the real one hard, so what is
tested here is the arithmetic and every refusal, not one vendor's file.
"""

from __future__ import annotations

import math

import g1_fixture
import numpy as np
import pytest

from ludius.urdf import Urdf


@pytest.fixture
def urdf(tmp_path) -> Urdf:
    path, _meshes = g1_fixture.files(tmp_path)
    return Urdf.load(path)


def test_the_tree_is_read_and_its_root_found(urdf: Urdf) -> None:
    assert urdf.base == "base_link"
    assert len(urdf.links) == 4
    assert urdf.revolute == ("waist_joint", "ankle_joint")
    assert urdf.fixed == ("neck_joint",)


def test_the_revolute_joints_keep_the_files_order(urdf: Urdf) -> None:
    """A vector from a simulator arrives in some order, and ours has to be the
    file's so that a mismatch is a mismatch rather than a silent transpose."""
    assert urdf.revolute == tuple(urdf.limits)


def test_a_links_frame_can_sit_on_its_parents(urdf: Urdf) -> None:
    """The trap the real robot sets: read `head_link`'s frame for a head height
    and you get the torso's origin. Anything wanting a height off a body has to
    measure the geometry."""
    at_rest = urdf.fk({})
    assert at_rest["head_link"][2, 3] == pytest.approx(at_rest["torso_link"][2, 3])
    assert at_rest["head_link"][2, 3] == pytest.approx(0.0)


def test_a_joint_origin_places_its_child(urdf: Urdf) -> None:
    assert urdf.fk({})["foot_link"][2, 3] == pytest.approx(-g1_fixture.ANKLE_DROP)


def test_a_rotation_tilts_the_frame_it_turns(urdf: Urdf) -> None:
    """Which is why a camera offset is expressed in the link's frame: the origin
    may not move at all, and the offset swings with the rotation."""
    at_rest = urdf.fk({})
    bent = urdf.fk({"waist_joint": 0.3})

    moved = bent["head_link"][:3, 3] - at_rest["head_link"][:3, 3]
    assert np.linalg.norm(moved) < 1e-9, "this frame's origin is on the axis"

    up = bent["head_link"][:3, 2]
    assert math.acos(float(np.clip(up[2], -1.0, 1.0))) == pytest.approx(0.3, abs=1e-9)


def test_a_rotation_reaches_only_its_own_chain(urdf: Urdf) -> None:
    at_rest = urdf.fk({})
    bent = urdf.fk({"waist_joint": 0.4})
    assert bent["foot_link"][2, 3] == pytest.approx(at_rest["foot_link"][2, 3], abs=1e-12)


def test_a_joint_this_robot_does_not_have_is_refused(urdf: Urdf) -> None:
    with pytest.raises(KeyError, match="elbow_joint"):
        urdf.fk({"elbow_joint": 0.1})


def test_a_fixed_joint_cannot_be_given_a_value(urdf: Urdf) -> None:
    """It is in the file, so a lookup would find it and then do nothing at all."""
    with pytest.raises(KeyError, match="neck_joint"):
        urdf.fk({"neck_joint": 0.1})


def test_a_value_past_the_declared_limit_is_refused(urdf: Urdf) -> None:
    lo, hi = urdf.limits["waist_joint"]
    assert (lo, hi) == (-g1_fixture.LIMIT, g1_fixture.LIMIT)
    with pytest.raises(ValueError, match="waist_joint"):
        urdf.fk({"waist_joint": hi + 0.01})
    with pytest.raises(ValueError, match="waist_joint"):
        urdf.fk({"waist_joint": lo - 0.01})


def test_the_visuals_carry_their_mesh_and_colour(urdf: Urdf) -> None:
    assert urdf.mesh_names == ("foot.stl", "head.stl", "torso.stl")
    assert urdf.materials["shell"] == pytest.approx((0.7, 0.7, 0.7, 1.0))
    assert urdf.materials["lens"] == pytest.approx((0.2, 0.2, 0.2, 1.0))
    by_material = [v.material for v in urdf.visuals]
    assert by_material.count("shell") == 2, "one name, two visuals"


def test_every_visual_belongs_to_a_link_the_tree_reaches(urdf: Urdf) -> None:
    """A visual on a link FK never places would be geometry left at the origin."""
    assert {v.link for v in urdf.visuals} <= set(urdf.fk({}))


def test_a_joint_type_this_module_cannot_pose_is_refused(tmp_path) -> None:
    """Prismatic and continuous are posable and neither is built. Guessing at one
    would place geometry silently."""
    path = tmp_path / "slider.urdf"
    path.write_text(
        g1_fixture.URDF.replace('name="ankle_joint" type="revolute"', 'name="a" type="prismatic"')
    )
    with pytest.raises(ValueError, match="prismatic"):
        Urdf.load(path)
