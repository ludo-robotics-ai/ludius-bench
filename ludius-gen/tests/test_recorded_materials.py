"""Historical replay inputs stay pinned while runtime vocabulary can evolve."""

import shutil
from unittest.mock import patch

import pytest
import recorded_schema
import seed0
from seed0 import recorded_materials, week

from ludius_gen import materials


def test_recorded_week_does_not_read_current_materials():
    with patch.object(materials, "document", side_effect=AssertionError("live materials")):
        _, episodes = week()
        assert episodes
        with pytest.raises(AssertionError, match="live materials"):
            materials.document()


def test_changed_prompt_still_refuses_recorded_response():
    from seed0 import client

    reader = client()
    with pytest.raises(RuntimeError, match="no record"):
        reader.json_call("A changed prompt", "A changed input")


def test_tampered_materials_fail_before_replay(tmp_path, monkeypatch):
    shutil.copytree(seed0.FIXTURE / "materials", tmp_path / "materials")
    (tmp_path / "materials/triggers.json").write_text("{}")
    monkeypatch.setattr(seed0, "FIXTURE", tmp_path)
    with pytest.raises(ValueError, match="pinned digest"):
        recorded_materials()


def test_tampered_recorded_schema_fails_before_replay(tmp_path, monkeypatch):
    shutil.copytree(recorded_schema.FIXTURE, tmp_path / "schema")
    (tmp_path / "schema/header.json").write_text("{}")
    monkeypatch.setattr(recorded_schema, "FIXTURE", tmp_path / "schema")
    with pytest.raises(ValueError, match="Recorded seed schema digest"):
        recorded_schema.seed_schema()
