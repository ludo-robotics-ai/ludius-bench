"""The house store holds a house to its manifest."""

from __future__ import annotations

from pathlib import Path

import pytest
from store_fixtures import a_house

from ludius.house import measuring
from ludius.house.spec import HouseSpec
from ludius.house.store import HouseStore
from ludius.manifest import MANIFEST, read_manifest


def test_the_store_reads_a_house_measured_by_other_code_as_it_reads_its_own(tmp_path) -> None:
    """The stand-in house's files are not real measurements, so both loads stop
    at the same schema error: the recorded digest changes nothing."""
    spec = HouseSpec(version="1.19.0", seed=0, variant="fullhouse")

    def failure(scratch: Path, measured_by: str) -> str:
        d = a_house(scratch, spec.key)
        manifest = read_manifest(d).model_copy(update={"depends_on": {"measuring": measured_by}})
        (d / MANIFEST).write_text(manifest.model_dump_json(indent=2))
        with pytest.raises(ValueError) as stopped:
            HouseStore(scratch=scratch).load(spec)
        return str(stopped.value).replace(str(scratch), "")

    own = failure(tmp_path / "own", measuring.digest())
    assert "pre-versioning" in own
    assert failure(tmp_path / "older", "0" * 64) == own


def test_the_store_refuses_a_house_whose_files_differ_from_its_manifest(tmp_path) -> None:
    spec = HouseSpec(version="1.19.0", seed=0, variant="fullhouse")
    d = a_house(tmp_path, spec.key)
    (d / "places.json").write_text((d / "places.json").read_text() + " ")
    with pytest.raises(ValueError, match="other bytes than the manifest names"):
        HouseStore(scratch=tmp_path).load(spec)


def test_the_store_refuses_a_half_written_manifest(tmp_path) -> None:
    spec = HouseSpec(version="1.19.0", seed=0, variant="fullhouse")
    d = a_house(tmp_path, spec.key)
    (d / MANIFEST).write_text('{"kind": "house", "files": {')
    with pytest.raises(ValueError, match=r"manifest\.json is unreadable"):
        HouseStore(scratch=tmp_path).load(spec)
