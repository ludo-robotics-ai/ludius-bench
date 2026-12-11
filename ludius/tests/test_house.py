"""Which house, where it is kept, and what draws it — the settings, not the geometry."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
from pydantic import ValidationError

from ludius.house import HouseSpec, HouseStore, split_spot, spot_name
from ludius.house.bake.anchors import ANCHOR_GAP_M
from ludius.house.body import (
    BODY_R_M,
    FACE_HALF_W_M,
    face_px,
    legible_within,
    straight_line_to_face,
)
from ludius.house.places import PLACES_SCHEMA, Anchor, Room
from ludius.simulator.render.config import RenderConfig, default_device

SPEC = HouseSpec(version="1.19.0", seed=0, variant="singleroom")


def test_the_key_is_the_spec_and_only_the_spec() -> None:
    assert len(SPEC.key) == 16
    assert SPEC.key == HouseSpec(version="1.19.0", seed=0, variant="singleroom").key
    assert SPEC.key != HouseSpec(version="1.19.0", seed=1, variant="singleroom").key
    assert SPEC.key != HouseSpec(version="1.19.1", seed=0, variant="singleroom").key


def test_a_spot_splits_back_into_the_room_and_anchor_that_named_it() -> None:
    assert split_spot(spot_name("living-room", "floor-12")) == ("living-room", "floor-12")
    for not_a_spot in ("living-room", "living-room/sofa", "a/b/floor-1"):
        with pytest.raises(ValueError, match="is not <room>/<kind>-<n>"):
            split_spot(not_a_spot)


def test_an_explicit_scratch_beats_the_environment(tmp_path, monkeypatch) -> None:
    """Otherwise a test that passes a temp directory writes to the real one."""
    monkeypatch.setenv("LUDIUS_SCRATCH", "/somewhere/else")
    assert HouseStore(scratch=tmp_path).root == tmp_path / "houses"


def test_the_environment_is_used_when_nothing_is_passed(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("LUDIUS_SCRATCH", str(tmp_path))
    assert HouseStore().root == tmp_path / "houses"


def test_a_house_that_was_never_baked_says_how_to_get_one(tmp_path) -> None:
    # Both ways in, the week first: a published house comes with its week, and
    # baking is for a spec nobody published, with the spec's three flags.
    with pytest.raises(FileNotFoundError, match=r"fetch\.py week <week>") as raised:
        HouseStore(scratch=tmp_path).load(SPEC)
    assert "house.bake" in str(raised.value)
    assert f"--seed {SPEC.seed} --variant {SPEC.variant} --version {SPEC.version}" in str(
        raised.value
    )


def test_places_that_belong_to_another_house_are_refused(tmp_path) -> None:
    store = HouseStore(scratch=tmp_path)
    d = store.dir_for(SPEC)
    d.mkdir(parents=True)
    (d / "scene.blend").write_bytes(b"not really a blend")
    (d / "places.json").write_text(
        json.dumps(
            {
                "schema_version": PLACES_SCHEMA,
                "house_key": "0000000000000000",
                "rooms": [{"name": "living-room", "floor_area_m2": 1, "anchors": []}],
            }
        )
    )
    with pytest.raises(ValueError, match="sits under"):
        store.load(SPEC)


def test_places_from_older_code_say_to_bake_again(tmp_path) -> None:
    """A house keeps its key when the file format changes, so the stale file sits
    at exactly the right path. Without this it fails as a pydantic error about a
    field nobody has heard of."""
    store = HouseStore(scratch=tmp_path)
    d = store.dir_for(SPEC)
    d.mkdir(parents=True)
    (d / "scene.blend").write_bytes(b"not really a blend")
    (d / "places.json").write_text(
        json.dumps(
            {
                "house_key": SPEC.key,
                "rooms": [{"name": "living-room", "stand": [0, 0, 0], "floor_area_m2": 1}],
            }
        )
    )
    with pytest.raises(ValueError, match="Bake it again"):
        store.load(SPEC)


def test_the_render_device_is_named_rather_than_guessed(monkeypatch) -> None:
    monkeypatch.setenv("LUDIUS_RENDER_DEVICE", "CPU")
    assert default_device() == "CPU"
    assert RenderConfig().device == "CPU"


def test_a_device_that_is_not_a_cycles_device_is_refused(monkeypatch) -> None:
    monkeypatch.setenv("LUDIUS_RENDER_DEVICE", "TPU")
    with pytest.raises(ValueError, match="TPU"):
        default_device()


def test_a_bad_device_passed_by_hand_is_refused_too(monkeypatch) -> None:
    """Not only the default factory checks this: an explicit device is
    refused too, rather than failing deep inside Blender."""
    monkeypatch.setenv("LUDIUS_RENDER_DEVICE", "CPU")
    with pytest.raises(ValidationError, match="TPU"):
        RenderConfig(device="TPU")


def test_off_macos_there_is_no_guess(monkeypatch) -> None:
    """Guessing CPU would turn a missing GPU into a run forty times slower and silent."""
    monkeypatch.delenv("LUDIUS_RENDER_DEVICE", raising=False)
    monkeypatch.setattr("sys.platform", "linux")
    with pytest.raises(RuntimeError, match="LUDIUS_RENDER_DEVICE"):
        default_device()


def test_an_odd_width_is_refused_rather_than_truncated() -> None:
    """1921 would give 960 and a frame that is not 2:1, quietly."""
    with pytest.raises(ValidationError):
        RenderConfig(width=1921, device="CPU")


def test_a_frame_is_always_two_to_one() -> None:
    # The device is named rather than defaulted: this test does not care which,
    # and leaving it out would make it raise off macOS.
    assert RenderConfig(width=1920, device="CPU").height == 960
    assert RenderConfig(width=1024, samples=128, device="CPU").key() == "w1024-s128"
    # The sample default is spelled out rather than left implicit: it is the
    # render identity, so moving it has to break a test instead of quietly
    # refiling every cached frame under a name that means something else.
    assert RenderConfig(width=1024, device="CPU").key() == "w1024-s16"


def test_a_face_is_the_measured_number_of_pixels_wide() -> None:
    """The formula against the cells the study actually measured.

    Both rows are at a nominal 1.5 m, which is a *standing* distance; the face
    is `FACE_RISE_M` higher than the camera, so the light travels slightly
    further than that. `straight_line_to_face` is the conversion, and the point
    of testing it here is that a regression in the trigonometry would move
    placement silently — `choose_anchor` refuses on this and nothing else.
    """
    at_1p5 = straight_line_to_face(1.5)
    assert face_px(at_1p5, 1920) == pytest.approx(38, abs=0.5)  # measured: 38
    assert face_px(at_1p5, 1024) == pytest.approx(21, abs=0.5)  # measured: 21, 3 of 6 moods
    # Twice the pixels across is twice the pixels of face.
    assert face_px(at_1p5, 4096) == pytest.approx(2 * face_px(at_1p5, 2048), rel=1e-9)


def test_the_bound_is_where_a_face_stops_being_legible() -> None:
    """`legible_within` inverts `face_px`, so standing exactly that far away puts
    a face exactly on the floor the study set."""
    for width in (1024, 1920, 4096):
        gap = legible_within(width)
        assert face_px(straight_line_to_face(gap), width) == pytest.approx(38.0, abs=1e-6)

    # And it is a horizontal distance, so it is shorter than the straight line
    # by the rise. Comparing a floor distance against the straight-line bound is
    # what this exists to stop, and it was permissive by 0.2 px of face.
    assert legible_within(1920) == pytest.approx(1.518, abs=0.005)
    assert legible_within(1920) < FACE_HALF_W_M / math.tan(38.0 * math.pi / 1920)

    # Wider frame, further away — the bound moves with the picture.
    assert legible_within(4096) > legible_within(1920) > legible_within(1024)


def test_device_is_left_out_of_the_key_on_purpose() -> None:
    """The cache says its key is the view plus the render settings, and `device`
    is the one setting deliberately not in it: two Cycles devices draw the same
    frame, and the cache never leaves one run's directory.

    Where a body stands is scene state, so it is in the *view* half of the
    key, which `test_scene.py` holds.
    """
    # Both named, so this holds off macOS too, where there is no default device.
    assert (
        RenderConfig(width=1024, device="CPU").key()
        == RenderConfig(width=1024, device="CUDA").key()
    )
    assert RenderConfig(width=1024, device="CPU").key() != RenderConfig(width=2048).key()


def test_the_shipped_house_has_five_rooms_and_an_entrance() -> None:
    """Skipped where the house has not been baked; this is scratch, not a fixture."""
    store = HouseStore()
    if not store.is_baked(SPEC):
        pytest.skip(f"house {SPEC.key} is not baked on this machine")
    places = store.load(SPEC).places
    assert set(places.names()) == {
        "entrance",
        "bathroom",
        "bedroom",
        "dining-room",
        "kitchen",
        "living-room",
    }
    assert len({r.stand for r in places.rooms}) == 6
    assert all(r.floor_area_m2 > 0 for r in places.rooms)
    assert Path(store.load(SPEC).blend).is_file()


def test_the_shipped_houses_anchors_are_somewhere_a_body_fits() -> None:
    """What the bake promises about anchors, read back off the file it wrote.

    The old `stand` was measured from the floor polygon alone and never looked at
    what was on the floor: in this house it landed 8.8 cm from the furniture, and
    the robot stood in a sofa in every frame. These are the properties that stop
    that being possible.
    """
    store = HouseStore()
    if not store.is_baked(SPEC):
        pytest.skip(f"house {SPEC.key} is not baked on this machine")
    places = store.load(SPEC).places
    assert places.schema_version == PLACES_SCHEMA

    for room in places.rooms:
        floors = room.of_kind("floor")
        assert floors, f"{room.name} has nowhere to stand"
        # Named in order, so a name means the same spot on every machine.
        assert [a.name for a in floors] == [f"floor-{i}" for i in range(len(floors))]
        # Ranked by how open they are, which is what `anchors[0]` claims to be.
        assert [a.clear_m for a in floors] == sorted((a.clear_m for a in floors), reverse=True)
        assert room.stand == floors[0].at
        # Every one of them is somewhere a body actually fits...
        assert all(a.clear_m >= BODY_R_M for a in floors)
        # ...and no two are the same place.
        for i, a in enumerate(floors):
            for b in floors[i + 1 :]:
                gap = math.dist(a.at[:2], b.at[:2])
                assert gap >= ANCHOR_GAP_M - 1e-6, f"{a.name} and {b.name} are {gap:.3f} m apart"

    living = places.room("living-room")
    assert len(living.of_kind("seat")) == 1, "the shipped living room has one sofa"


def test_anchors_out_of_order_are_refused_rather_than_believed() -> None:
    """`stand` takes the first floor anchor, so the order is a contract.

    The bake sorts them, and `Room` checks rather than believes it. Unchecked,
    a hand-edited `places.json` would hand back somewhere that is not the most
    open spot, with nothing raised.
    """
    ordered = (
        Anchor(name="floor-0", kind="floor", at=(0, 0, 0), clear_m=0.9),
        Anchor(name="floor-1", kind="floor", at=(2, 0, 0), clear_m=0.3),
    )
    assert Room(name="kitchen", floor_area_m2=9.0, anchors=ordered).stand == (0, 0, 0)

    # Names in order, clearances not: this aims at the ordering check alone,
    # since reversing the tuple trips the naming check first.
    with pytest.raises(ValidationError, match="not ordered by clearance"):
        Room(
            name="kitchen",
            floor_area_m2=9.0,
            anchors=(
                Anchor(name="floor-0", kind="floor", at=(0, 0, 0), clear_m=0.3),
                Anchor(name="floor-1", kind="floor", at=(2, 0, 0), clear_m=0.9),
            ),
        )


def test_anchor_names_have_to_be_the_numbering_they_claim() -> None:
    """A name is how an episode points at a spot, so a gap in the numbering means
    two houses disagree about what `floor-1` is."""
    with pytest.raises(ValidationError, match="expected"):
        Room(
            name="kitchen",
            floor_area_m2=9.0,
            anchors=(
                Anchor(name="floor-0", kind="floor", at=(0, 0, 0), clear_m=0.9),
                Anchor(name="floor-2", kind="floor", at=(2, 0, 0), clear_m=0.3),
            ),
        )


def test_a_places_file_that_is_not_an_object_says_to_bake_again(tmp_path) -> None:
    """`null`, `[]` and a bare number all parse.

    Asking one of them for a key is an `AttributeError`, which is the opaque
    crash the guard beside this exists to replace — so it has to be the same
    answer, not a different failure.
    """
    store = HouseStore(scratch=tmp_path)
    d = store.dir_for(SPEC)
    d.mkdir(parents=True)
    (d / "scene.blend").write_bytes(b"not really a blend")
    for root in ("null", "[]", "42"):
        (d / "places.json").write_text(root)
        with pytest.raises(ValueError, match="Bake it again"):
            store.load(SPEC)


def test_a_half_written_places_file_says_to_bake_again(tmp_path) -> None:
    """A bake killed mid-write leaves this, and a raw JSONDecodeError names
    neither the file's job nor the way out of it."""
    store = HouseStore(scratch=tmp_path)
    d = store.dir_for(SPEC)
    d.mkdir(parents=True)
    (d / "scene.blend").write_bytes(b"not really a blend")
    (d / "places.json").write_text('{"schema_version": 2, "house_key": "c334')
    with pytest.raises(ValueError, match="Bake it again"):
        store.load(SPEC)


def test_an_anchor_that_is_not_there_is_named_in_the_error() -> None:
    room = Room(
        name="kitchen",
        floor_area_m2=4.0,
        anchors=(Anchor(name="floor-0", kind="floor", at=(0, 0, 0), clear_m=0.4),),
    )
    assert room.anchor("floor-0").clear_m == 0.4
    with pytest.raises(KeyError, match="floor-9"):
        room.anchor("floor-9")


def test_a_seat_knows_its_facing_and_its_furniture() -> None:
    """`facing` and `source` exactly when the kind is seat.

    A seat without them cannot seat anybody — the sitter's orientation and the
    cushion to settle against both come from the bake — and a floor spot with
    them would claim an orientation nothing reads.
    """
    with pytest.raises(ValidationError, match="needs both facing and source"):
        Anchor(name="seat-0", kind="seat", at=(0, 0, 0.5), clear_m=0.0)
    with pytest.raises(ValidationError, match="carries another kind's fields"):
        Anchor(name="floor-0", kind="floor", at=(0, 0, 0), clear_m=0.5, facing=(0.0, 1.0))
    # And a facing has to be a direction: everything downstream treats it as a
    # unit vector without renormalising.
    with pytest.raises(ValidationError, match="not a unit direction"):
        Anchor(
            name="seat-0",
            kind="seat",
            at=(0, 0, 0.5),
            clear_m=0.0,
            facing=(0.0, -2.0),
            source="SofaFactory(1).spawn_asset(1)",
        )


def test_a_room_with_nowhere_to_stand_refuses_to_answer() -> None:
    """Better than handing back a seat, or the first anchor of any kind."""
    room = Room(
        name="cupboard",
        floor_area_m2=1.0,
        anchors=(
            Anchor(
                name="seat-0",
                kind="seat",
                at=(0, 0, 0.5),
                clear_m=0.0,
                facing=(0.0, -1.0),
                source="SofaFactory(1).spawn_asset(1)",
            ),
        ),
    )
    with pytest.raises(KeyError, match="nowhere to stand"):
        _ = room.stand


def test_a_surface_knows_its_furniture_and_imposes_no_facing() -> None:
    """`source` and never `facing`: a thing sits on a surface, it is not seated."""
    with pytest.raises(ValidationError, match="needs source"):
        Anchor(name="surface-0", kind="surface", at=(0, 0, 0.8), clear_m=0.1)
    with pytest.raises(ValidationError, match="no facing"):
        Anchor(
            name="surface-0",
            kind="surface",
            at=(0, 0, 0.8),
            clear_m=0.1,
            facing=(0.0, 1.0),
            source="SimpleDeskFactory(1).spawn_asset(1)",
        )
    Anchor(
        name="surface-0",
        kind="surface",
        at=(0, 0, 0.8),
        clear_m=0.1,
        source="SimpleDeskFactory(1).spawn_asset(1)",
    )


def test_surface_anchors_are_numbered_and_ordered_like_the_rest() -> None:
    with pytest.raises(ValidationError, match="surface anchors are named"):
        Room(
            name="kitchen",
            floor_area_m2=10.0,
            anchors=(
                Anchor(name="floor-0", kind="floor", at=(0, 0, 0), clear_m=0.9),
                Anchor(
                    name="surface-1",
                    kind="surface",
                    at=(1, 0, 0.9),
                    clear_m=0.2,
                    source="KitchenCabinetFactory(1).spawn_asset(1)",
                ),
            ),
        )
