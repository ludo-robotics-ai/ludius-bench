"""One renderer draws every episode of a run, and an episode may dress a person in
another body (`PersonSetup.avatar`): still in outdoor shoes at the door in one, in
slippers in the next."""

from __future__ import annotations

from types import SimpleNamespace

from ludius.simulator.render.equirect import Renderer


def bare_renderer(monkeypatch):
    """A renderer with no house, whose bodies are stand-ins: the import is recorded,
    and what Blender would delete is collected."""
    from mathutils import Matrix

    import ludius.simulator.render.equirect as rendering

    removed = []
    monkeypatch.setattr(
        rendering,
        "bpy",
        SimpleNamespace(data=SimpleNamespace(objects=SimpleNamespace(remove=removed.append))),
    )
    renderer = object.__new__(Renderer)
    renderer._placed, renderer._assets = {}, {}
    renderer._base_rig_matrices, renderer._base_bone_matrices = {}, {}
    imported = []

    def import_avatar(name, asset):
        imported.append(asset)
        rig = SimpleNamespace(matrix_world=Matrix.Identity(4), pose=SimpleNamespace(bones=[]))
        return rig, SimpleNamespace(name=f"{name}_mesh")

    renderer._import_avatar = import_avatar
    return renderer, imported, removed


def test_the_same_body_is_loaded_once(monkeypatch):
    renderer, imported, removed = bare_renderer(monkeypatch)
    first = renderer._ensure_avatar("Sara", "Sara_Shoes")
    assert renderer._ensure_avatar("Sara", "Sara_Shoes") is first
    assert imported == ["Sara_Shoes"]
    assert removed == []


def test_another_body_in_a_later_view_replaces_the_first(monkeypatch):
    renderer, imported, removed = bare_renderer(monkeypatch)
    first = renderer._ensure_avatar("Sara", "Sara_Shoes")
    second = renderer._ensure_avatar("Sara", "Sara_Slippers")
    assert second is not first
    assert imported == ["Sara_Shoes", "Sara_Slippers"]
    assert removed == list(first)
    assert renderer._assets["Sara"] == "Sara_Slippers"
    assert renderer._ensure_avatar("Sara", "Sara_Shoes") is not second
    assert imported[-1] == "Sara_Shoes"
