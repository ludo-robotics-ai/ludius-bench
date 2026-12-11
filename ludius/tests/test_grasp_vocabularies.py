"""A scenario that puts out things boots only against a grasp publish that has them."""

from __future__ import annotations

import json

import pytest

from ludius.capabilities.build import grasp_vocabularies
from ludius.things.looks import KIND_LOOKS_SCHEMA


def _publish(scratch, sizes: tuple[str, ...], looks: tuple[str, ...]) -> None:
    objects = scratch / "grasp" / "objects"
    objects.mkdir(parents=True)
    (objects / "authored.json").write_text(
        json.dumps([{"name": kind, "dims": [0.1, 0.1, 0.1]} for kind in sizes])
    )
    (scratch / "grasp" / "thing_looks.json").write_text(
        json.dumps(
            {
                "schema_version": KIND_LOOKS_SCHEMA,
                "looks_model": "m",
                "looks_prompt": 1,
                "kinds": {kind: {"label": kind, "looks": f"a {kind}"} for kind in looks},
            }
        )
    )


def test_a_scenario_without_things_reads_no_grasp_file(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("LUDIUS_SCRATCH", str(tmp_path))
    assert grasp_vocabularies(frozenset()) == ({}, {})


def test_a_scenario_with_things_needs_the_publish(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("LUDIUS_SCRATCH", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="no object indexes"):
        grasp_vocabularies(frozenset({"cup"}))


@pytest.mark.parametrize(
    ("sizes", "looks", "missing"),
    [((), ("cup",), "sizes"), (("cup",), (), "looks")],
)
def test_every_kind_needs_a_size_and_a_look(tmp_path, monkeypatch, sizes, looks, missing) -> None:
    monkeypatch.setenv("LUDIUS_SCRATCH", str(tmp_path))
    _publish(tmp_path, ("mug", *sizes), ("mug", *looks))
    with pytest.raises(ValueError, match=f"no {missing} for \\['cup'\\]"):
        grasp_vocabularies(frozenset({"cup", "mug"}))


def test_the_published_kinds_come_back(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("LUDIUS_SCRATCH", str(tmp_path))
    _publish(tmp_path, ("cup",), ("cup",))
    sizes, looks = grasp_vocabularies(frozenset({"cup"}))
    assert set(sizes) == set(looks) == {"cup"}
