"""Why the bake measures again — one answer per run, and each one true.

Its own file because importing `bake` pulls in `bpy`, which costs a second and
which the rest of the suite has no use for.

The messages are the subject, not a detail: deriving the reason twice from what
had been read printed a corrupt file's line and then, contradicting it, an
old-schema one — and a forced `--remeasure` on a current file read as a schema
mismatch that was not there.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ludius.house.bake.house import remeasure_because
from ludius.house.devices import DEVICES_SCHEMA
from ludius.house.nav import NAV_SCHEMA
from ludius.house.objects import OBJECTS_SCHEMA
from ludius.house.places import PLACES_SCHEMA

CURRENT_PLACES = json.dumps({"schema_version": PLACES_SCHEMA, "rooms": [{"name": "entrance"}]})
CURRENT_NAV = json.dumps({"schema_version": NAV_SCHEMA})
CURRENT_OBJECTS = json.dumps({"schema_version": OBJECTS_SCHEMA})


def ask(
    tmp_path: Path,
    places: str | None,
    nav: str | None,
    objects: str | None = CURRENT_OBJECTS,
    *,
    forced: bool = False,
):
    (tmp_path / "doors.json").write_text('{"schema_version": 1}')
    (tmp_path / "devices.json").write_text(json.dumps({"schema_version": DEVICES_SCHEMA}))
    places_path = tmp_path / "places.json"
    nav_path = tmp_path / "nav.json"
    objects_path = tmp_path / "objects.json"
    if places is not None:
        places_path.write_text(places)
    if nav is not None:
        nav_path.write_text(nav)
    if objects is not None:
        objects_path.write_text(objects)
    return remeasure_because(places_path, nav_path, objects_path, remeasure=forced)


@pytest.mark.parametrize(
    ("wrote", "forced", "expected"),
    [
        (None, False, "there is no places file"),
        ('{"schema_version": 2, "house', False, "places file will not parse"),
        ("null", False, "NoneType, not an object"),
        ("[]", False, "list, not an object"),
        ("42", False, "int, not an object"),
        ('{"schema_version": 1}', False, "places file is schema 1"),
        ('{"house_key": "x"}', False, "pre-versioning"),
        (CURRENT_PLACES, True, "--remeasure was asked for"),
    ],
)
def test_each_places_reason_is_given_once_and_is_the_right_one(
    tmp_path: Path, wrote: str | None, forced: bool, expected: str
) -> None:
    why = ask(tmp_path, wrote, CURRENT_NAV, forced=forced)
    assert why is not None and expected in why


@pytest.mark.parametrize(
    ("wrote", "expected"),
    [
        (None, "there is no nav file"),
        ('{"schema_version"', "nav file will not parse"),
        ("[]", "nav file is list, not an object"),
        ('{"schema_version": 0}', "nav file is schema 0"),
    ],
)
def test_a_stale_nav_file_alone_forces_the_measure(
    tmp_path: Path, wrote: str | None, expected: str
) -> None:
    """The two files are written together, so either being stale redoes both."""
    why = ask(tmp_path, CURRENT_PLACES, wrote)
    assert why is not None and expected in why


def test_a_missing_objects_file_alone_forces_the_measure(tmp_path: Path) -> None:
    why = ask(tmp_path, CURRENT_PLACES, CURRENT_NAV, None)
    assert why is not None and "there is no objects file" in why


def test_current_files_are_left_alone(tmp_path: Path) -> None:
    assert ask(tmp_path, CURRENT_PLACES, CURRENT_NAV) is None
