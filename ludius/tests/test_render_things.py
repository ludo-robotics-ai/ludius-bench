"""The renderer's things: the import twin, and a yaw that is the spot's alone.

`import_thing` is exercised against a `.blend` authored right here, the way
the bake authors its own — the test owns both ends, so a broken append is a
failure naming this seam and not a flake naming the scratch.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import bpy
import numpy as np
import pytest
from mathutils import Matrix, Vector

from ludius.scene.model import spot_yaw
from ludius.simulator.render import RenderError
from ludius.simulator.render.robot_poses import ALONGSIDE
from ludius.simulator.render.things import (
    EYE_HELD_MAX_M,
    carried,
    eye_scales,
    import_thing,
    palm_world,
)
from ludius.things.grips import Grip
from ludius.things.kinds import ThingKind

IDENTITY4 = ((1.0, 0.0, 0.0, 0.0), (0.0, 1.0, 0.0, 0.0), (0.0, 0.0, 1.0, 0.0), (0.0, 0.0, 0.0, 1.0))


def grip(hand: str) -> Grip:
    return Grip(
        palm_from_object=IDENTITY4,
        fingers=((f"{hand}_hand_thumb_0_joint", 0.1),),
        arm=tuple(
            (f"{hand}_{joint}", value)
            for joint, value in (
                ("shoulder_pitch_joint", 0.2),
                ("shoulder_roll_joint", 0.1),
                ("shoulder_yaw_joint", 0.0),
                ("elbow_joint", 1.1),
                ("wrist_roll_joint", 0.0),
                ("wrist_pitch_joint", -0.1),
                ("wrist_yaw_joint", 0.0),
            )
        ),
    )


def test_carried_merges_the_grips_joints_and_names_the_riders() -> None:
    right = grip("right")
    held, overrides = carried(
        (("right", "cup-0", "cup"),),
        (("waist_yaw_joint", 0.2),),
        lambda kind, hand: right,
        None,
        None,
    )
    assert held == [("right", "cup-0", "cup", right)]
    assert len(overrides) == 8  # the seven arm joints and the finger
    assert overrides["right_hand_thumb_0_joint"] == 0.1
    assert overrides["right_elbow_joint"] == 1.1


def test_two_things_in_one_hand_are_refused() -> None:
    with pytest.raises(RenderError, match="both held in the right hand"):
        carried(
            (("right", "cup-0", "cup"), ("right", "pan-0", "pan")),
            (),
            lambda kind, hand: grip("right"),
            None,
            None,
        )


def test_a_scene_posing_the_holding_arm_is_refused() -> None:
    with pytest.raises(RenderError, match="two writers for one arm"):
        carried(
            (("right", "cup-0", "cup"),),
            (("right_elbow_joint", 0.5),),
            lambda kind, hand: grip("right"),
            None,
            None,
        )


def test_a_two_handed_offer_holds_the_free_arm_out_beside_it() -> None:
    _held, overrides = carried(
        (("right", "cup-0", "cup"),), (), lambda kind, hand: grip("right"), "both", None
    )
    assert {k: v for k, v in overrides.items() if k.startswith("left")} == ALONGSIDE["left"]
    assert overrides["right_elbow_joint"] == 1.1


def test_a_two_handed_offer_with_both_hands_full_is_refused() -> None:
    with pytest.raises(RenderError, match="it needs one free"):
        carried(
            (("right", "cup-0", "cup"), ("left", "pan-0", "pan")),
            (),
            lambda kind, hand: grip(hand),
            "both",
            None,
        )


def test_a_scene_posing_the_free_arm_of_a_two_handed_offer_is_refused() -> None:
    with pytest.raises(RenderError, match="two writers for one arm"):
        carried(
            (("right", "cup-0", "cup"),),
            (("left_elbow_joint", 0.5),),
            lambda kind, hand: grip("right"),
            "both",
            None,
        )


def test_palm_world_reads_the_palm_off_the_posed_piece() -> None:
    obj = bpy.data.objects.new("palm-probe", None)
    try:
        obj.matrix_world = Matrix.Translation((1.0, 2.0, 3.0))
        # The piece was measured half a metre up its link's own Z, so the palm
        # sits that far back down: world @ local^-1.
        local = np.eye(4)
        local[2, 3] = 0.5
        body = SimpleNamespace(
            pieces=[SimpleNamespace(link="left_hand_palm_link", obj=obj, local=local)]
        )
        palm = palm_world(body, "left")
        assert palm.translation == Vector((1.0, 2.0, 2.5))
    finally:
        bpy.data.objects.remove(obj, do_unlink=True)


def test_a_robot_without_the_palm_is_refused() -> None:
    with pytest.raises(RenderError, match="right_hand_palm_link"):
        palm_world(SimpleNamespace(pieces=[]), "right")


def test_spot_yaw_is_fixed_by_the_spot_alone() -> None:
    assert spot_yaw("living-room", "surface-0") == spot_yaw("living-room", "surface-0")
    assert spot_yaw("living-room", "surface-0") != spot_yaw("living-room", "surface-1")
    assert spot_yaw("living-room", "surface-0") != spot_yaw("kitchen", "surface-0")
    assert 0.0 <= spot_yaw("kitchen", "surface-2") < math.tau


def cup_blend(tmp_path, rotation_mode: str = "XYZ"):
    mesh = bpy.data.meshes.new("cup")
    mesh.from_pydata([(0, 0, 0), (0.1, 0, 0), (0, 0.1, 0)], [], [(0, 1, 2)])
    obj = bpy.data.objects.new("cup", mesh)
    obj.rotation_mode = rotation_mode
    bpy.data.libraries.write(str(tmp_path / "cup.blend"), {obj}, fake_user=True)
    bpy.data.objects.remove(obj, do_unlink=True)
    # The mesh too: the suite shares one bpy session, and a leaked data-block
    # renames the next test's "cup" to "cup.001" without saying so.
    bpy.data.meshes.remove(mesh)
    return tmp_path


def test_import_thing_brings_one_object_named_by_its_id(tmp_path) -> None:
    obj = import_thing(cup_blend(tmp_path), "cup", "cup-0")
    try:
        assert obj.name == "cup-0"
        assert obj.name in bpy.context.scene.collection.objects
    finally:
        bpy.data.objects.remove(obj, do_unlink=True)


def test_a_thing_off_a_robot_palm_comes_upright_when_a_person_takes_it(tmp_path) -> None:
    # The authored bake publishes quaternion-mode objects; a palm's tilt set
    # through `matrix_world` must not outlive `person_grips.hold`'s reset.
    obj = import_thing(cup_blend(tmp_path, "QUATERNION"), "cup", "cup-0")
    try:
        obj.matrix_world = Matrix.Rotation(1.2, 4, "Y") @ Matrix.Rotation(0.7, 4, "X")
        obj.rotation_euler = (0.0, 0.0, 0.0)
        bpy.context.view_layer.update()
        assert np.allclose(np.array(obj.matrix_world.to_3x3()), np.eye(3), atol=1e-6)
    finally:
        bpy.data.objects.remove(obj, do_unlink=True)


def test_a_kind_never_baked_names_the_bake(tmp_path) -> None:
    with pytest.raises(RenderError, match="object bakes"):
        import_thing(tmp_path, "ghost", "ghost-0")


def test_a_blend_holding_the_wrong_object_is_named(tmp_path) -> None:
    cup_blend(tmp_path)
    (tmp_path / "pan.blend").write_bytes((tmp_path / "cup.blend").read_bytes())
    with pytest.raises(RenderError, match="not 'pan'"):
        import_thing(tmp_path, "pan", "pan-0")


def test_a_receive_reaches_out_each_empty_hand_it_takes_with() -> None:
    _held, overrides = carried((), (), lambda kind, hand: grip(hand), None, "both")
    assert overrides == {**ALONGSIDE["right"], **ALONGSIDE["left"]}
    _held, overrides = carried(
        (("right", "cup-0", "cup"),), (), lambda kind, hand: grip(hand), None, "left"
    )
    assert {k: v for k, v in overrides.items() if k.startswith("left")} == ALONGSIDE["left"]
    with pytest.raises(RenderError, match="reaches out the right hand"):
        carried((("right", "cup-0", "cup"),), (), lambda kind, hand: grip(hand), None, "right")


def test_the_eye_shrinks_a_large_held_thing_to_the_cap_and_leaves_a_small_one() -> None:
    sizes = {
        "cup": ThingKind(footprint_m=(0.08, 0.08), height_m=0.1),
        "blanket": ThingKind(footprint_m=(0.6, 1.02), height_m=0.2),
    }
    holding = (("left", "cup-0", "cup"), ("right", "blanket-0", "blanket"))
    scales = eye_scales(holding, sizes.__getitem__)
    assert scales["cup-0"] == 1.0
    assert scales["blanket-0"] < 1.0
    assert scales["blanket-0"] * 1.02 == pytest.approx(EYE_HELD_MAX_M)
    assert eye_scales((), sizes.__getitem__) == {}
