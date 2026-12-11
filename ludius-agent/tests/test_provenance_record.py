"""Provenance records the executing bytes independently of a served checkout."""

from environment_connection.clock_world import at
from test_evaluation import config

from ludius_agent.binding import default_render
from ludius_agent.environment.robot_tools import TOOLS
from ludius_agent.environment.toolset import load
from ludius_agent.runner.records import provenance

RENDER = default_render(environment_context="Public test environment.")


def test_revision_is_executing_content_and_face_boxes_are_named(tmp_path):
    values = provenance(config(tmp_path, face_boxes=False), at(7200), render=RENDER, tools=TOOLS)
    assert len(values["agent_revision"]["content_sha256"]) == 64
    assert values["agent_revision"]["package_version"] == "0.1.0"
    assert values["face_boxes"] is False
    assert values["memory"] is None and "identity_extractor" not in values
    kernel = values["kernel_revision"]
    assert {"session.py", "adapters/model.py", "providers/base.py"} <= set(kernel["sha256"])
    assert all(len(digest) == 64 for digest in kernel["sha256"].values())


def test_source_hashes_reject_zip_and_empty_filesystem(monkeypatch, tmp_path):
    import zipfile

    import pytest

    from ludius_agent import sources
    from ludius_agent.runner import records

    archive = tmp_path / "source.zip"
    with zipfile.ZipFile(archive, "w") as output:
        output.writestr("package/__init__.py", "")
    with zipfile.ZipFile(archive) as source:
        monkeypatch.setattr(sources, "files", lambda name: zipfile.Path(source, "package/"))
        with pytest.raises((TypeError, ValueError)):
            records.provenance(config(tmp_path), at(7200), render=RENDER, tools=TOOLS)
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setattr(sources, "files", lambda name: empty)
    with pytest.raises(ValueError):
        records.provenance(config(tmp_path), at(7200), render=RENDER, tools=TOOLS)


def test_the_ablation_switches_are_named(tmp_path):
    values = provenance(
        config(tmp_path, history_in_prompt=True, tools=load("served"), plain_context=True),
        at(7200),
        render=RENDER,
        tools=TOOLS[:1],
    )
    assert (values["history_in_prompt"], values["toolset"], values["plain_context"]) == (
        True,
        {"builtin": "served"},
        True,
    )
    assert values["face_boxes"] is False
    context = values["context"]
    assert (context["image_budget"], context["image_format"], context["compaction"]) == (
        30,
        "jpeg",
        False,
    )
    assert [tool["name"] for tool in values["tools"]] == [TOOLS[0].name]
