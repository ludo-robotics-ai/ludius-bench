"""The person-hold style table, and placement by box rather than origin.

The completeness check runs against the real publish — a style table that
covers the fixture and not the scratch is exactly the drift it exists to
catch — and the placement math against a mesh authored here with its origin
deliberately nowhere near its box, the mistake that stranded the first bag
render below an empty fist.
"""

from __future__ import annotations

import bpy
import pytest
from baked import grasp_publish
from mathutils import Vector

from ludius.simulator.render import RenderError, person_grips
from ludius.simulator.render.person_grips import (
    FINGERS_M,
    RIM_INSET_M,
    STYLES,
    _bbox_world,
    _move_bbox,
    assert_covers,
)
from ludius.things import ThingKind, load_thing_kinds

A_SIZE = ThingKind(footprint_m=(0.1, 0.1), height_m=0.1)


def test_every_published_kind_has_a_person_hold() -> None:
    grasp_publish()
    assert_covers(load_thing_kinds())


def test_a_kind_without_a_hold_is_refused() -> None:
    with pytest.raises(RenderError, match="ghost"):
        assert_covers({**{k: A_SIZE for k in STYLES}, "ghost": A_SIZE})


@pytest.mark.parametrize(
    "published",
    [
        ("book", "coke_can", "pepsi_can", "blue_box", "folded_laundry"),
        ("pan", "bowl", "cup"),
    ],
)
def test_independent_baker_publishes_allow_unused_hold_styles(published) -> None:
    assert_covers({kind: A_SIZE for kind in published})


def test_things_are_placed_by_their_box_and_not_their_origin() -> None:
    # A triangle authored a metre away from its own origin — Infinigen does
    # this — must still land where the box was sent.
    mesh = bpy.data.meshes.new("askew")
    mesh.from_pydata([(1.0, 1.0, 1.0), (1.2, 1.0, 1.0), (1.0, 1.2, 1.4)], [], [(0, 1, 2)])
    obj = bpy.data.objects.new("askew", mesh)
    # Linked, or `matrix_world` never learns about `location` and the box
    # reads back wherever it was authored.
    bpy.context.scene.collection.objects.link(obj)
    try:
        _move_bbox(obj, Vector((0.0, 0.0, 0.0)), bottom=2.0)
        lo, hi = _bbox_world(obj)
        assert abs((lo.x + hi.x) / 2) < 1e-6 and abs((lo.y + hi.y) / 2) < 1e-6
        assert abs(lo.z - 2.0) < 1e-6
        _move_bbox(obj, Vector((1.0, -1.0, 0.0)), top=0.5)
        lo, hi = _bbox_world(obj)
        assert abs(hi.z - 0.5) < 1e-6 and abs((lo.x + hi.x) / 2 - 1.0) < 1e-6
    finally:
        bpy.data.objects.remove(obj, do_unlink=True)
        bpy.data.meshes.remove(mesh)


@pytest.mark.parametrize(
    ("style", "footprint", "height"),
    [(("fist", 0.5, None), 0.144, 0.203), (("rim",), 0.292, 0.17)],
    ids=["wide-cup", "deep-bowl"],
)
def test_a_wide_or_deep_thing_stands_clear_of_the_curled_fingers(
    monkeypatch, style, footprint, height
) -> None:
    # The emily-mina 14 cm cup and 17 cm bowl were drawn with the closed
    # fist inside them; their near face now starts past the fingers.
    grip, out = Vector((0.0, 0.0, 1.0)), Vector((1.0, 0.0, 0.0))
    monkeypatch.setattr(person_grips, "grip_frame", lambda _rig, _side: (grip, out))
    w, h = footprint, height
    corners = [(x, y, z) for x in (0, w) for y in (0, w) for z in (0, h)]
    mesh = bpy.data.meshes.new("wide")
    mesh.from_pydata(corners, [], [(0, 1, 3, 2), (4, 5, 7, 6)])
    obj = bpy.data.objects.new("wide", mesh)
    bpy.context.scene.collection.objects.link(obj)
    dims = ThingKind(footprint_m=(w, w), height_m=h, person_hold=style)
    try:
        person_grips.hold(None, obj, "R", "wide", dims, out)
        lo, _hi = _bbox_world(obj)
        assert abs(lo.x - FINGERS_M) < 1e-6
    finally:
        bpy.data.objects.remove(obj, do_unlink=True)
        bpy.data.meshes.remove(mesh)


def test_a_long_flat_rim_thing_lies_across_the_fist_with_its_short_side_out(monkeypatch) -> None:
    # sun-0960-scene-05 r30: Mina's 0.37 x 0.20 m open notebook, unturned and
    # pushed by its long half, floated clear of her fist and reached under the
    # robot's eye. Its near edge now sits under the fingers and it reaches out
    # of the palm only by its short side, whichever way the palm points.
    grip, out = Vector((5.049, 7.671, 1.434)), Vector((0.333, -0.943, 0.0)).normalized()
    monkeypatch.setattr(person_grips, "grip_frame", lambda _rig, _side: (grip, out))
    long, short, h = 0.365, 0.2, 0.018
    corners = [(x, y, z) for x in (0, long) for y in (0, short) for z in (0, h)]
    mesh = bpy.data.meshes.new("notebook")
    mesh.from_pydata(corners, [], [(0, 1, 3, 2), (4, 5, 7, 6)])
    obj = bpy.data.objects.new("notebook", mesh)
    bpy.context.scene.collection.objects.link(obj)
    dims = ThingKind(footprint_m=(long, short), height_m=h, person_hold=("rim",))
    try:
        person_grips.hold(None, obj, "R", "notebook", dims, out)
        bpy.context.view_layer.update()
        world = [obj.matrix_world @ Vector(c) for c in corners]
        along = [(p - grip).dot(out) for p in world]
        assert abs(min(along) + RIM_INSET_M) < 1e-6
        assert abs(max(along) - (short - RIM_INSET_M)) < 1e-6
        assert abs(max(p.z for p in world) - (grip.z + RIM_INSET_M)) < 1e-6
    finally:
        bpy.data.objects.remove(obj, do_unlink=True)
        bpy.data.meshes.remove(mesh)


def test_published_custom_hold_is_loaded_without_registering_an_asset_in_code(tmp_path):
    import json

    root = tmp_path / "grasp" / "objects"
    root.mkdir(parents=True)
    (root / "authored.json").write_text(
        json.dumps([{"name": "custom_box", "dims": [0.3, 0.2, 0.1], "person_hold": ["rim"]}])
    )
    kinds = load_thing_kinds(tmp_path)
    assert kinds["custom_box"].person_hold == ("rim",)
    assert_covers(kinds)
    (root / "authored.json").write_text(
        json.dumps([{"name": "custom_box", "dims": [0.3, 0.2, 0.1], "person_hold": ["unknown"]}])
    )
    with pytest.raises(ValueError):
        load_thing_kinds(tmp_path)
