"""Putting an articulated body into Blender, and hanging a camera off its head.

Everything here is built in the test — `g1_fixture` writes a four-link URDF and
three boxes to a temp directory. **Nothing reaches the real G1**: it is a 30 MB
download, and what it has to be is asserted by
`tools/maintainer/fetch_hub.py assets` at the moment it arrives.

The fixture reproduces the one thing that makes this hard on the real robot:
**the head link's frame sits at the torso's, and its geometry is up inside the
mesh.** A mount measured off the link frame would land at the hip and render a
plausible wrong picture, so the fixture is built to catch that.
"""

from __future__ import annotations

import math

import bpy
import g1_fixture
import numpy as np
import pytest
from mathutils import Vector

from ludius.simulator.render.robot import (
    RobotBody,
    Shading,
    g1_shading,
)
from ludius.urdf import Urdf, Visual

# How far above the head mesh the fixture's camera sits. The real robot's is
# `robot.CAMERA_ABOVE_HEAD_M`; this one only has to be a number the arithmetic
# can be checked against.
ABOVE = 0.15


def _paint(visual) -> Shading:
    """Two finishes, so the fixture has one shared by two visuals and one not."""
    if visual.material == "lens":
        return Shading("glass", (0.1, 0.1, 0.1, 1.0), metallic=0.0, roughness=0.9)
    return Shading("body", (0.5, 0.6, 0.7, 1.0), metallic=0.8, roughness=0.2)


@pytest.fixture
def body(tmp_path):
    """A bare Blender and one fixture body loaded into it."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    urdf, meshes = g1_fixture.files(tmp_path)
    return RobotBody(
        Urdf.load(urdf), meshes, camera_link="head_link", camera_above_m=ABOVE, shading=_paint
    )


def _lowest_vertex_z() -> float:
    return min(
        (obj.matrix_world @ vertex.co).z
        for obj in bpy.data.objects
        if obj.type == "MESH"
        for vertex in obj.data.vertices
    )


def _lift() -> float:
    """How far the base is raised so the lowest point rests on the floor."""
    return -(g1_fixture.FOOT_Z[0] - g1_fixture.ANKLE_DROP)


def test_every_visual_arrives_as_one_object(body) -> None:
    assert len([o for o in bpy.data.objects if o.type == "MESH"]) == 3


def test_one_material_per_finish_the_shading_asks_for(body) -> None:
    """Two visuals come back with the same finish, so three visuals are two
    materials rather than three."""
    assert {m.name for m in bpy.data.materials} == {"body", "glass"}


def test_the_finish_is_written_onto_the_material(body) -> None:
    """A URDF colour carries no metallic and no roughness, so the finish is what
    decides whether a shell reads as painted plastic or as metal."""
    shell = bpy.data.materials["body"]
    bsdf = next(n for n in shell.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    assert tuple(bsdf.inputs["Base Color"].default_value) == pytest.approx((0.5, 0.6, 0.7, 1.0))
    assert bsdf.inputs["Metallic"].default_value == pytest.approx(0.8)
    assert bsdf.inputs["Roughness"].default_value == pytest.approx(0.2)


def test_one_finish_name_cannot_mean_two_finishes(tmp_path) -> None:
    """Otherwise the appearance would depend on which visual was imported last."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    urdf, meshes = g1_fixture.files(tmp_path)
    shades = iter(
        [
            Shading("body", (1.0, 0.0, 0.0, 1.0), metallic=0.0, roughness=0.1),
            Shading("body", (0.0, 1.0, 0.0, 1.0), metallic=0.0, roughness=0.1),
        ]
    )
    with pytest.raises(ValueError, match="body"):
        RobotBody(
            Urdf.load(urdf),
            meshes,
            camera_link="head_link",
            camera_above_m=ABOVE,
            shading=lambda _visual: next(shades),
        )


def _visual(link: str, material: str) -> Visual:
    """A visual with nothing in it but what `g1_shading` reads."""
    return Visual(link=link, mesh=f"{link}.stl", origin=np.eye(4), material=material)


def test_a_hand_link_is_black_however_the_urdf_declares_it() -> None:
    """The rule that is not in the description. The machine's hands are black and
    every Dex3 hand link is declared `white` in the file, so the link name is
    what decides — and that is the whole reason this rule exists."""
    for link in (
        "left_hand_palm_link",
        "right_hand_palm_link",
        "left_hand_thumb_2_link",
        "right_hand_index_1_link",
    ):
        assert g1_shading(_visual(link, "white")).name == "hand"


def test_the_shell_is_the_metal_one_and_the_hands_are_not() -> None:
    shell = g1_shading(_visual("left_elbow_link", "white"))
    hand = g1_shading(_visual("left_hand_palm_link", "white"))
    assert shell.name == "shell"
    assert max(hand.rgba[:3]) < 0.1, "the hands are black"
    assert min(shell.rgba[:3]) > 0.5, "the shell is not"
    assert shell.metallic > hand.metallic, "the shell is the metal one"


def test_a_link_the_urdf_calls_dark_stays_dark() -> None:
    assert g1_shading(_visual("head_link", "dark")).name == "dark"
    assert g1_shading(_visual("pelvis", "dark")).name == "dark"


def test_a_urdf_material_this_robot_does_not_have_is_refused() -> None:
    """Adding a colour upstream has to be a decision here, not a KeyError deep
    inside an import loop."""
    with pytest.raises(KeyError, match="chrome"):
        g1_shading(_visual("left_elbow_link", "chrome"))


def test_a_hand_link_does_not_get_to_skip_that() -> None:
    """The hand rule overrides the colour; it does not excuse the description
    from having one this robot knows. Otherwise a renamed material would be
    silently ignored on sixteen links and refused on the other thirty-three."""
    with pytest.raises(KeyError, match="chrome"):
        g1_shading(_visual("left_hand_palm_link", "chrome"))


def test_the_camera_is_above_the_head_mesh_not_above_its_frame(body) -> None:
    """The trap, in one assertion.

    `head_link`'s frame origin is the torso's, so a mount read off the frame
    would sit at 0.15 above the floor. The geometry tops out at 0.60, so the
    mount is 0.75 above the base and 1.30 above the floor.
    """
    placed = body.pose({}, floor_z=0.0, at_xy=(0.0, 0.0))
    assert placed.camera.translation.z == pytest.approx(_lift() + g1_fixture.HEAD_Z[1] + ABOVE)
    assert placed.height_m == pytest.approx(_lift() + g1_fixture.HEAD_Z[1] + ABOVE)


def test_the_soles_land_on_the_floor_they_are_given(body) -> None:
    body.pose({}, floor_z=2.5, at_xy=(0.0, 0.0))
    assert _lowest_vertex_z() == pytest.approx(2.5, abs=1e-6)


def test_the_body_stands_where_it_is_put(body) -> None:
    placed = body.pose({}, floor_z=0.0, at_xy=(3.0, -1.5))
    assert placed.camera.translation.x == pytest.approx(3.0)
    assert placed.camera.translation.y == pytest.approx(-1.5)


def test_a_bent_ankle_still_puts_the_lowest_point_on_the_floor(body) -> None:
    """The lift is a consequence of the pose, not a constant read once."""
    body.pose({"ankle_joint": 0.6}, floor_z=0.0, at_xy=(0.0, 0.0))
    assert _lowest_vertex_z() == pytest.approx(0.0, abs=1e-6)


def test_a_bent_leg_changes_the_camera_height(body) -> None:
    """Which way it moves is the real robot's geometry, and is checked there."""
    upright = body.pose({}, floor_z=0.0, at_xy=(0.0, 0.0))
    bent = body.pose({"ankle_joint": 0.6}, floor_z=0.0, at_xy=(0.0, 0.0))
    assert abs(bent.height_m - upright.height_m) > 0.01


def test_a_bent_waist_leans_the_camera_with_the_head(body) -> None:
    upright = body.pose({}, floor_z=0.0, at_xy=(0.0, 0.0))
    bent = body.pose({"waist_joint": 0.3}, floor_z=0.0, at_xy=(0.0, 0.0))
    assert abs(bent.camera.translation.x - upright.camera.translation.x) > 0.15
    leaned = (bent.camera.to_3x3() @ Vector((0.0, 0.0, 1.0))).normalized()
    assert math.acos(min(1.0, max(-1.0, leaned.z))) == pytest.approx(0.3, abs=1e-6)


def test_posing_the_same_joints_twice_writes_the_same_matrices(body) -> None:
    """Blender holds no kinematic state, so this is true by construction."""
    first = body.pose({"waist_joint": 0.2}, floor_z=0.0, at_xy=(1.0, 1.0))
    matrices = {o.name: o.matrix_world.copy() for o in bpy.data.objects if o.type == "MESH"}
    second = body.pose({"waist_joint": 0.2}, floor_z=0.0, at_xy=(1.0, 1.0))
    assert first.camera == second.camera
    for obj in (o for o in bpy.data.objects if o.type == "MESH"):
        assert obj.matrix_world == matrices[obj.name]


def test_a_joint_this_body_does_not_have_is_refused(body) -> None:
    with pytest.raises(KeyError, match="elbow_joint"):
        body.pose({"elbow_joint": 0.1}, floor_z=0.0, at_xy=(0.0, 0.0))


def test_a_mesh_the_urdf_names_and_the_directory_lacks_says_which(tmp_path) -> None:
    """The one that is missing, not the first one it happened to look for."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    urdf, meshes = g1_fixture.files(tmp_path)
    (meshes / "head.stl").unlink()
    with pytest.raises(FileNotFoundError, match=r"head\.stl.*fetch\.py week"):
        RobotBody(
            Urdf.load(urdf), meshes, camera_link="head_link", camera_above_m=ABOVE, shading=_paint
        )


def test_a_camera_link_the_body_does_not_have_is_refused(tmp_path) -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    urdf, meshes = g1_fixture.files(tmp_path)
    with pytest.raises(KeyError, match="mast_link"):
        RobotBody(
            Urdf.load(urdf),
            meshes,
            camera_link="mast_link",
            camera_above_m=ABOVE,
            shading=_paint,
        )


def test_a_yawed_body_turns_without_moving_the_camera_off_the_head(body) -> None:
    """The mount sits on the link's own z axis, so turning the body spins the
    frame without sliding the camera sideways."""
    facing_y = body.pose({}, floor_z=0.0, at_xy=(0.0, 0.0), yaw=math.pi / 2)
    facing_x = body.pose({}, floor_z=0.0, at_xy=(0.0, 0.0), yaw=0.0)
    assert facing_y.camera.translation == facing_x.camera.translation

    forward = (facing_y.camera.to_3x3() @ Vector((1.0, 0.0, 0.0))).normalized()
    assert forward.x == pytest.approx(0.0, abs=1e-9)
    assert forward.y == pytest.approx(1.0)


def test_a_yaw_turns_the_geometry_too(body) -> None:
    """Otherwise the camera would face one way and the shoulders another."""
    body.pose({}, floor_z=0.0, at_xy=(0.0, 0.0), yaw=0.0)
    straight = {o.name: o.matrix_world.copy() for o in bpy.data.objects if o.type == "MESH"}
    body.pose({}, floor_z=0.0, at_xy=(0.0, 0.0), yaw=math.pi / 2)
    turned = [o for o in bpy.data.objects if o.type == "MESH"]
    assert any(o.matrix_world != straight[o.name] for o in turned)


def test_the_avatars_live_beside_the_robot(tmp_path) -> None:
    """One fetched tree: `tools/maintainer/fetch_hub.py assets` fills `assets/`, and both the
    robot and the avatars read from it."""
    from ludius import component
    from ludius.people.avatars import avatar_fbx
    from ludius.simulator.render.robot import G1_ASSETS

    assert G1_ASSETS.parent == component.ASSETS

    # And the layout under any root is the fetched one, upstream structure kept.
    fbx = (
        tmp_path
        / "rocketbox/Assets/Avatars/Adults/Female_Adult_01/Export/Female_Adult_01_facial.fbx"
    )
    fbx.parent.mkdir(parents=True)
    fbx.write_bytes(b"x")
    assert avatar_fbx(tmp_path, "Female_Adult_01") == fbx
