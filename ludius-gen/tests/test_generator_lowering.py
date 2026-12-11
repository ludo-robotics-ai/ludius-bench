"""Generation prepares content without exposing a partially validated scenario."""

import json

import pytest
from ludius.component import CATALOGUES
from ludius.scenarios import Scenario
from seed0 import surfaces, synthetic_doors, week

from ludius_gen.emit import write
from ludius_gen.runtime.lower import lower_scenario


def prepared():
    w, specs = week()
    return lower_scenario("sample", w, specs, surfaces(), synthetic_doors())


def test_lowering_has_no_filesystem_dependency_and_roundtrips(tmp_path):
    content = prepared()
    assert not list(tmp_path.iterdir())
    target = tmp_path / "sample"
    write.write_lowered(target, content)
    loaded = Scenario.load(target, CATALOGUES)
    assert set(loaded.episodes) == set(content.episodes)
    assert json.loads((target / "grading.json").read_text())["scenario"] == "sample"


def test_publication_failure_never_exposes_a_scenario(tmp_path):
    content = prepared()
    target = tmp_path / "sample"

    def reject(path):
        Scenario.load(path, CATALOGUES)
        raise ValueError("placement rejected")

    with pytest.raises(ValueError, match="placement rejected"):
        write.publish_scenario(target, content, validate=reject)
    assert not target.exists()
    assert not list(tmp_path.iterdir())


def test_published_content_cannot_be_overwritten(tmp_path):
    content = prepared()
    target = tmp_path / "sample"
    write.publish_scenario(target, content, validate=lambda p: Scenario.load(p, CATALOGUES))
    original = (target / "scenario.yaml").read_bytes()
    with pytest.raises(FileExistsError):
        write.publish_scenario(target, content, validate=lambda p: None)
    assert (target / "scenario.yaml").read_bytes() == original
