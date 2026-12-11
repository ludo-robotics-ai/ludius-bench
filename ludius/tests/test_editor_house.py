"""An editor house is named by its published bytes and measured from its draft."""

from __future__ import annotations

import argparse

import pytest
from pydantic import TypeAdapter

from ludius.house.bake import editor
from ludius.house.spec import (
    AnyHouseSpec,
    EditorHouseSpec,
    HouseSpec,
    add_house_flags,
    house_from_args,
)

SHA = "95548782af45be34d7cf26f49b61fcb0c24739bbf1ee5de84f4b2bf1168bf11b"
EMILY = EditorHouseSpec(
    collection="ten-homes-editor-20260913", name="emily-house", scene_sha256=SHA
)


def test_the_key_is_the_spec_and_the_bytes_are_part_of_it() -> None:
    same = EditorHouseSpec(
        collection="ten-homes-editor-20260913", name="emily-house", scene_sha256=SHA
    )
    other_bytes = EMILY.model_copy(update={"scene_sha256": "0" * 64})
    assert EMILY.key == same.key
    assert EMILY.key != other_bytes.key
    assert EMILY.key != HouseSpec(version="1.19.0", seed=0, variant="fullhouse").key


def test_a_scenario_names_either_kind_of_house_by_its_generator() -> None:
    adapter = TypeAdapter(AnyHouseSpec)
    editor_house = adapter.validate_python(
        {"generator": "lutopia-editor", "collection": "c", "name": "h", "scene_sha256": SHA}
    )
    infinigen = adapter.validate_python(
        {"generator": "infinigen-indoors", "version": "1.19.0", "seed": 0, "variant": "fullhouse"}
    )
    assert isinstance(editor_house, EditorHouseSpec)
    assert isinstance(infinigen, HouseSpec)
    with pytest.raises(ValueError):
        adapter.validate_python({"generator": "lutopia-editor", "version": "1.19.0"})


def test_every_shipped_scenario_says_which_generator_made_its_house() -> None:
    """`generator` is required in the file (the union dispatches on it before
    any default applies), so the shipped scenarios have to write it — and do."""
    import yaml

    from ludius.component import SCENARIOS

    files = sorted(SCENARIOS.glob("*/scenario.yaml"))
    assert files
    for path in files:
        house = yaml.safe_load(path.read_text())["house"]
        assert "generator" in house, f"{path} names no generator"
        TypeAdapter(AnyHouseSpec).validate_python(house)


def _parse(argv: list[str]) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    add_house_flags(ap)
    return ap.parse_args(argv)


def test_the_flags_round_trip_through_cli_flags() -> None:
    assert house_from_args(_parse(EMILY.cli_flags.split())) == EMILY
    infinigen = HouseSpec(version="1.19.0", seed=3, variant="twobed")
    assert house_from_args(_parse(infinigen.cli_flags.split())) == infinigen


@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["--seed", "0", "--variant", "twobed"],
        ["--editor", "c/h"],
        ["--editor", "c/h", "--scene-sha256", SHA, "--seed", "0"],
        ["--editor", "no-slash", "--scene-sha256", SHA],
        ["--editor", "c/h", "--scene-sha256", "nothex"],
    ],
)
def test_an_incomplete_or_mixed_naming_is_refused(argv) -> None:
    with pytest.raises(SystemExit):
        house_from_args(_parse(argv))


@pytest.mark.parametrize(
    ("argv", "says"),
    [
        (["--seed", "0", "--variant", "twobed"], "also needs --version"),
        (["--editor", "c/h"], "also needs --scene-sha256"),
        (["--editor", "c/h", "--scene-sha256", SHA, "--seed", "0"], "one set, not both"),
        ([], "name the house with"),
    ],
)
def test_the_refusal_says_what_is_missing_or_mixed(argv, says) -> None:
    with pytest.raises(SystemExit) as stopped:
        house_from_args(_parse(argv))
    assert says in str(stopped.value)


@pytest.mark.parametrize(
    ("argv", "flag"),
    [
        (["--editor", "c/Bad Name", "--scene-sha256", SHA], "--editor 'Bad Name'"),
        (["--editor", "c/h", "--scene-sha256", "nothex"], "--scene-sha256 'nothex'"),
        (["--seed", "0", "--variant", "twobed", "--version", "x"], "--version 'x'"),
    ],
)
def test_a_bad_value_is_one_line_naming_the_flag_it_came_through(argv, flag) -> None:
    with pytest.raises(SystemExit) as stopped:
        house_from_args(_parse(argv))
    message = str(stopped.value)
    assert message.startswith(f"ERROR: {flag}: ") and "\n" not in message


DRAFT = {
    "schema": editor.DRAFT_SCHEMA,
    "floor_plan": {
        "floor_z": 0.14,
        "rooms": [
            {"name": "living-room", "bounds": [[0, 0, 0], [4, 4, 0]]},
            {"name": "kitchen", "bounds": [[4, 0, 0], [6, 4, 0]]},
        ],
        "doors": [
            {"at": [1.0, 2.0], "rooms": ["kitchen", "living-room"]},
            {"at": [5.0, 6.0], "rooms": ["living-room"]},
        ],
    },
}


def test_the_front_door_is_the_doorway_that_opens_to_the_outside() -> None:
    assert editor.entrance_point(DRAFT) == (5.0, 6.0, 0.14)
    inner_only = {
        **DRAFT,
        "floor_plan": {**DRAFT["floor_plan"], "doors": DRAFT["floor_plan"]["doors"][:1]},
    }
    with pytest.raises(ValueError, match="exactly one doorway"):
        editor.entrance_point(inner_only)


def test_a_draft_of_another_schema_is_refused(tmp_path) -> None:
    (tmp_path / "draft.json").write_text('{"schema": "lutopia.house-draft.v2"}')
    with pytest.raises(ValueError, match="schema"):
        editor.load_draft(tmp_path)
    with pytest.raises(FileNotFoundError):
        editor.load_draft(tmp_path / "elsewhere")


def bpy_has(name: str) -> bool:
    import bpy

    return name in bpy.data.objects


def _mesh_object(name: str, verts=None, faces=None):
    import bpy

    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(
        verts or [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [], faces or [(0, 1, 2, 3)]
    )
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj


def _draft(doors=()) -> dict:
    """A two-room floor plan: the hall (y 0..4) south of the den (y 4..8),
    the doorway between them on the wall y=4. Each room's floor is a mesh
    named for it, as the editor exports them."""
    for name, y0, y1 in (("hall", 0.0, 4.0), ("den", 4.0, 8.0)):
        if bpy_has(name):
            continue
        _mesh_object(name, [(0, y0, 0.1), (6, y0, 0.1), (6, y1, 0.1), (0, y1, 0.1)])
    return {
        "floor_plan": {
            "floor_z": 0.1,
            "rooms": [
                {"name": "hall", "bounds": [[0.0, 0.0, 0.1], [6.0, 4.0, 0.1]]},
                {"name": "den", "bounds": [[0.0, 4.0, 0.1], [6.0, 8.0, 0.1]]},
            ],
            "doors": list(doors),
        }
    }


def _placeholder_leaf(name: str, at):
    """An Infinigen-shaped leaf the way the editor leaves it: width along
    local y with the hinge at +y, thickness along x, standing on z=0 — scaled
    unevenly and dropped near the doorway with its origin off the hinge."""
    x, z = 0.04, 2.26  # thickness half-extent, height; width 0.98 from y -0.91 to 0.07
    verts = [
        (-x, -0.91, 0.0),
        (x, -0.91, 0.0),
        (x, 0.07, 0.0),
        (-x, 0.07, 0.0),
        (-x, -0.91, z),
        (x, -0.91, z),
        (x, 0.07, z),
        (-x, 0.07, z),
    ]
    faces = [(0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (2, 3, 7, 6), (1, 2, 6, 5), (0, 3, 7, 4)]
    leaf = _mesh_object(name, verts, faces)
    leaf.location = at
    leaf.rotation_euler = (0.0, 0.0, 1.5708)
    leaf.scale = (0.38, 1.17, 0.93)
    leaf.hide_render = True
    return leaf


def test_the_scene_is_read_by_the_editors_names_and_bounds() -> None:
    import bpy

    made = [
        _mesh_object("living-room", [(0, 0, 0), (4, 0, 0), (4, 4, 0), (0, 4, 0)]),
        _mesh_object("kitchen", [(4, 0, 0), (6, 0, 0), (6, 4, 0), (4, 4, 0)]),
        _mesh_object("Full wall"),
        _mesh_object("Cutaway wall"),
        _mesh_object("SofaFactory(2).spawn_asset(0)"),
        _mesh_object("cabinet_frame"),
        _mesh_object("home-0-living-room-television-0:on"),
        _mesh_object("PanelDoorFactory(2).spawn_asset(0)"),
        _mesh_object("SinkFactory(1).spawn_asset(0)"),
    ]
    made[3].hide_render = True
    for obj, entity in zip(made[4:], ("sofa", "wardrobe", "tv", "door", "sink"), strict=True):
        obj["lutopia_entity_id"] = entity
    made[6].hide_render = True  # the unlit variant the editor keeps out of render
    try:
        assert [name for name, _obj in editor.floors(DRAFT)] == ["living-room", "kitchen"]
        assert [o.name for o in editor.walls()] == ["Full wall"]
        # Furniture is what carries an entity id and renders: the door leaf is
        # out, the hidden variant is out, the unnamed wardrobe part is in.
        assert sorted(o.name for o in editor.furniture()) == [
            "SinkFactory(1).spawn_asset(0)",
            "SofaFactory(2).spawn_asset(0)",
            "cabinet_frame",
        ]
        for obj in made[4:]:
            obj.hide_render = True
        with pytest.raises(ValueError, match="nothing is furniture"):
            editor.furniture()
        missing_room = {
            **DRAFT,
            "floor_plan": {
                **DRAFT["floor_plan"],
                "rooms": [{"name": "attic", "bounds": [[9, 9, 0], [10, 10, 0]]}],
            },
        }
        with pytest.raises(ValueError, match="attic"):
            editor.floors(missing_room)
    finally:
        for obj in made:
            mesh = obj.data
            bpy.data.objects.remove(obj, do_unlink=True)
            bpy.data.meshes.remove(mesh)


def test_a_pieces_word_comes_from_the_first_name_the_editor_wrote() -> None:
    from ludius.house.bake.cards import FACTORY_NAME

    draft = {
        "entities": [
            {"id": "bed", "asset_id": "seed:BedFactory:1", "furnishing_role": "bed"},
            {"id": "wardrobe", "asset_id": "seed:CabinetFactory:2", "furnishing_role": "storage"},
            {"id": "window", "asset_id": "window-flower:x", "furnishing_role": "curtained_window"},
            {"id": "odd", "asset_id": "window-flower:y", "furnishing_role": "planter"},
            {"id": "new", "asset_id": "seed:HammockFactory:3", "furnishing_role": "hammock"},
        ],
        "asset_references": {
            "seed:BedFactory:1": {"factory": "BedFactory"},
            "seed:CabinetFactory:2": {"factory": "CabinetFactory"},
            "seed:HammockFactory:3": {"factory": "HammockFactory"},
            "window-flower:x": {"producer_sha256": {}},
            "window-flower:y": {"producer_sha256": {}},
        },
    }
    words = {"PillowFactory": "pillow", "BedFactory": "bed", "CabinetFactory": "cabinet"}
    word = editor.word_of(draft, words, FACTORY_NAME)

    class Mesh(dict):
        def __init__(self, name, entity):
            super().__init__(lutopia_entity_id=entity)
            self.name = name

    assert word(Mesh("PillowFactory(1).spawn_asset(0)", "bed")) == "pillow"
    assert word(Mesh("cabinet_frame", "wardrobe")) == "cabinet"
    assert word(Mesh("curtain_panel", "window")) == "window"
    with pytest.raises(ValueError, match="ROLE_WORDS"):
        word(Mesh("piece_000", "odd"))
    with pytest.raises(ValueError, match="KIND_WORDS"):
        word(Mesh("frame", "new"))
    # The lookup reads the draft once when it is built, so the typo case gets
    # its own lookup over a draft that carries the malformed reference.
    typo = {
        "entities": [{"id": "typo", "asset_id": "seed:typo", "furnishing_role": "x"}],
        "asset_references": {"seed:typo": {"factory": "not-a-factory-name"}},
    }
    with pytest.raises(ValueError, match="does not start with <SomethingFactory>"):
        editor.word_of(typo, words, FACTORY_NAME)(Mesh("part", "typo"))
    with pytest.raises(ValueError, match="names no entity in the draft"):
        word(Mesh("orphan", "not-in-draft"))
    twice = {
        "entities": [{"id": "x", "asset_id": "a"}, {"id": "x", "asset_id": "b"}],
        "asset_references": {},
    }
    with pytest.raises(ValueError, match="names an entity twice"):
        editor.word_of(twice, words, FACTORY_NAME)
    no_asset = {"entities": [{"id": "bare", "furnishing_role": "x"}], "asset_references": {}}
    with pytest.raises(ValueError, match="names no asset_id"):
        editor.word_of(no_asset, words, FACTORY_NAME)(Mesh("part", "bare"))


def _television(binding: str):
    """The editor's pair: an off set wearing a dark screen face, and a second,
    smaller on model — the one the bake replaces."""
    import bpy

    dark = bpy.data.materials.new(f"{binding}:screen:off")
    lit = bpy.data.materials.new(f"{binding}:screen:on")
    body = bpy.data.materials.new("shader_metal")
    off = _mesh_object(f"{binding}:off")
    off.data.materials.append(body)
    off.data.materials.append(dark)
    off.location = (4.0, 8.0, 0.7)
    on = _mesh_object(f"{binding}:on")
    on.data.materials.append(lit)
    on.location = (4.0, 8.0, 0.5)
    for obj, state in ((off, "off"), (on, "on")):
        obj["lutopia_visual_id"] = binding
        obj["lutopia_visual_kind"] = "television"
        obj["lutopia_visual_state"] = state
    return off


def test_preparing_derives_the_on_television_from_the_off_one(tmp_path) -> None:
    import bpy

    bpy.ops.wm.read_factory_settings(use_empty=True)
    world = bpy.data.worlds.new("editor-world")
    world.use_nodes = True
    bpy.context.scene.world = world
    _television("home-0-living-room-television-0")
    blend = tmp_path / "scene.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend))
    try:
        assert editor.open_prepared(blend, _draft()) is True
        on = [
            o
            for o in bpy.data.objects
            if o.get("lutopia_visual_kind") == "television" and o["lutopia_visual_state"] == "on"
        ]
        assert len(on) == 1 and on[0].get(editor.DERIVED_ON) is True
        off = bpy.data.objects["home-0-living-room-television-0:off"]
        # The same meshes in the same place, with the screen lit.
        assert tuple(on[0].location) == tuple(off.location)
        assert len(on[0].data.vertices) == len(off.data.vertices)
        assert [m.name for m in on[0].data.materials] == [
            "shader_metal",
            "home-0-living-room-television-0:screen:on",
        ]
        assert on[0].hide_render is True and on[0].hide_viewport is False
        first = blend.stat().st_mtime_ns
        assert editor.open_prepared(blend, _draft()) is False
        assert blend.stat().st_mtime_ns == first
    finally:
        bpy.ops.wm.read_factory_settings(use_empty=True)


@pytest.mark.parametrize(
    ("break_it", "says"),
    [
        (
            lambda bpy: bpy.data.materials.remove(
                bpy.data.materials["home-0-den-television-0:screen:on"]
            ),
            "has no 'home-0-den-television-0:screen:on' material",
        ),
        (
            lambda bpy: bpy.data.objects.remove(bpy.data.objects["home-0-den-television-0:off"]),
            "no off variant",
        ),
        (
            lambda bpy: bpy.data.objects["home-0-den-television-0:off"].data.materials.pop(index=1),
            "wears no ':screen:off' material",
        ),
        (
            lambda bpy: bpy.data.objects["home-0-den-television-0:off"].data.materials.append(
                bpy.data.materials.new("second:screen:off")
            ),
            r"wears \['home-0-den-television-0:screen:off', 'second:screen:off'\] ':screen:off' material",
        ),
    ],
)
def test_a_television_the_rule_cannot_derive_is_refused_by_name(tmp_path, break_it, says) -> None:
    import bpy

    bpy.ops.wm.read_factory_settings(use_empty=True)
    world = bpy.data.worlds.new("editor-world")
    world.use_nodes = True
    bpy.context.scene.world = world
    _television("home-0-den-television-0")
    break_it(bpy)
    blend = tmp_path / "scene.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend))
    try:
        with pytest.raises(ValueError, match=says):
            editor.open_prepared(blend, _draft())
        # A refusal leaves the editor's on variant where it was, or its
        # absence where that was the fault.
        assert not any(o.get(editor.DERIVED_ON) for o in bpy.data.objects)
    finally:
        bpy.ops.wm.read_factory_settings(use_empty=True)


DOORWAY = {"at": [3.0, 4.0], "width": 1.2, "axis": 1, "rooms": ["hall", "den"]}


def test_preparing_installs_one_sky_hangs_the_leaves_and_is_idempotent(tmp_path) -> None:
    import math

    import bpy
    from mathutils import Vector

    bpy.ops.wm.read_factory_settings(use_empty=True)
    world = bpy.data.worlds.new("editor-world")
    world.use_nodes = True
    bpy.context.scene.world = world
    sun = bpy.data.objects.new(editor.SUN_OBJECT, bpy.data.lights.new("sun", "SUN"))
    bpy.context.collection.objects.link(sun)
    door = "PanelDoorFactory(2).spawn_asset(0)"
    _placeholder_leaf(door, (2.6, 4.0, 0.1))
    draft = _draft([DOORWAY])  # builds the two floors before the save
    blend = tmp_path / "scene.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend))
    try:
        # Opening the file replaces every datablock, so the door is looked up
        # by name and never through the handle made before the save.
        assert editor.open_prepared(blend, draft) is True
        skies = [n for n in bpy.context.scene.world.node_tree.nodes if n.type == "TEX_SKY"]
        assert len(skies) == 1
        assert bpy.data.objects.get(editor.SUN_OBJECT) is None
        leaf = bpy.data.objects[door]
        # Hung: rendered, uniformly scaled to the doorway's width and the
        # standard height, the hinge on the doorway's lower end, shut along
        # the wall and swung open into the den.
        assert leaf.hide_render is False and leaf.get(editor.FITTED_LEAF) is True
        assert tuple(round(v, 3) for v in leaf.location) == (2.4, 4.0, 0.1)
        assert leaf.scale.x == pytest.approx(leaf.scale.y)
        assert leaf.dimensions.z == pytest.approx(editor.DOOR_HEIGHT_M)
        assert leaf["lutopia_closed_angle"] == pytest.approx(math.pi / 2)
        assert leaf.rotation_euler.z in (pytest.approx(0.0), pytest.approx(math.pi))
        bpy.context.view_layer.update()
        corners = [leaf.matrix_world @ Vector(c) for c in leaf.bound_box]
        assert all(c.y > 4.0 - 0.05 for c in corners)  # open into the den, not the hall
        leaf.rotation_euler.z = leaf["lutopia_closed_angle"]
        bpy.context.view_layer.update()
        corners = [leaf.matrix_world @ Vector(c) for c in leaf.bound_box]
        assert min(c.x for c in corners) == pytest.approx(2.4, abs=0.02)
        assert max(c.x for c in corners) == pytest.approx(3.6, abs=0.02)
        # Nothing but the blend is left behind: no Blender backup, no staging file.
        assert sorted(p.name for p in tmp_path.iterdir()) == ["scene.blend"]
        first = blend.stat().st_mtime_ns
        assert editor.open_prepared(blend, draft) is False
        assert blend.stat().st_mtime_ns == first
        assert len([n for n in bpy.context.scene.world.node_tree.nodes if n.type == "TEX_SKY"]) == 1
    finally:
        bpy.ops.wm.read_factory_settings(use_empty=True)


@pytest.mark.parametrize(
    ("door", "says"),
    [
        (
            {**DOORWAY, "rooms": ["hall", "attic"]},
            "names rooms \\['attic'\\] the draft does not list",
        ),
        ({**DOORWAY, "axis": 2}, "has axis 2, expected 0 or 1"),
    ],
)
def test_a_malformed_doorway_is_refused_by_name(tmp_path, door, says) -> None:
    import bpy

    bpy.ops.wm.read_factory_settings(use_empty=True)
    world = bpy.data.worlds.new("editor-world")
    world.use_nodes = True
    bpy.context.scene.world = world
    _placeholder_leaf("PanelDoorFactory(2).spawn_asset(0)", (2.6, 4.0, 0.1))
    draft = _draft([door])
    blend = tmp_path / "scene.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend))
    try:
        with pytest.raises(ValueError, match=says):
            editor.open_prepared(blend, draft)
    finally:
        bpy.ops.wm.read_factory_settings(use_empty=True)


def test_a_doorway_with_no_leaf_near_it_is_refused(tmp_path) -> None:
    import bpy

    bpy.ops.wm.read_factory_settings(use_empty=True)
    world = bpy.data.worlds.new("editor-world")
    world.use_nodes = True
    bpy.context.scene.world = world
    _placeholder_leaf("PanelDoorFactory(2).spawn_asset(0)", (0.0, 0.0, 0.1))
    draft = _draft([DOORWAY])
    blend = tmp_path / "scene.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend))
    try:
        with pytest.raises(ValueError, match="no door leaf within"):
            editor.open_prepared(blend, draft)
    finally:
        bpy.ops.wm.read_factory_settings(use_empty=True)
