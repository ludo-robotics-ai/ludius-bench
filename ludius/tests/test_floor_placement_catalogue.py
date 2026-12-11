import pytest
from pydantic import ValidationError

from ludius.house.floor_placements import FloorPlacement, FloorPlacements, digest_file
from ludius.simulator.render import recipe


def placement():
    return FloorPlacement(
        key="room/fall-0",
        room="room",
        start_anchor="floor-0",
        avatar="avatar",
        rig_matrix=((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)),
        bounds_min=(0, 0, 0),
        bounds_max=(2, 1, 0.3),
        head=(1.8, 0.5, 0.2),
        body_points=((1, 0.5, 0.2),),
        floor_z=0,
        contact_vertices=3,
        minimum_gap_m=0,
    )


def catalogue():
    p = placement()
    return FloorPlacements(
        house_key="h",
        house_digest="a",
        places_digest="b",
        pose_digest="c",
        avatar_digests={"avatar": "d"},
        placements=(p,),
        points={p.key: p.head},
        visibility={},
        body_samples={},
        door_bounds={},
    )


def test_lookup_refuses_wrong_actor_anchor_and_unknown():
    c = catalogue()
    assert (
        c.require("room/fall-0", avatar="avatar", room="room", start_anchor="floor-0")
        == placement()
    )
    for kwargs in (
        {"avatar": "other", "room": "room", "start_anchor": "floor-0"},
        {"avatar": "avatar", "room": "room", "start_anchor": "floor-1"},
    ):
        with pytest.raises(ValueError, match="does not match"):
            c.require("room/fall-0", **kwargs)
    with pytest.raises(ValueError, match="unknown"):
        c.get("room/fall-2")


@pytest.mark.parametrize("old_schema", [0, 1])
def test_old_schema_rejected(old_schema):
    data = catalogue().model_dump()
    data["schema_version"] = old_schema
    with pytest.raises(ValidationError):
        FloorPlacements.model_validate(data)


def test_stale_assets_rejected(tmp_path):
    path = tmp_path / "asset"
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="stale"):
        catalogue().validate_assets(house=path, places=path, avatars={"avatar": path})


def test_a_recipe_change_is_stale_too(tmp_path):
    path = tmp_path / "asset"
    path.write_bytes(b"same")
    same = catalogue().model_copy(
        update={
            "house_digest": digest_file(path),
            "places_digest": digest_file(path),
            "avatar_digests": {"avatar": digest_file(path)},
        }
    )
    same.validate_assets(house=path, places=path, avatars={"avatar": path})
    same.validate_recipe("c")
    with pytest.raises(ValueError, match="measuring code"):
        same.validate_recipe("d")


def test_body_visibility_retains_individual_sample_bits():
    c = catalogue().model_copy(update={"body_samples": {"observer|room/fall-0": 2}})
    assert c.visible("observer", "room/fall-0", body=True)
    assert not (c.body_samples["observer|room/fall-0"] & 1)
    assert c.body_samples["observer|room/fall-0"] & 2
    with pytest.raises(ValueError, match="no body visibility recorded"):
        c.visible("room/fall-0", "observer", body=True)


def test_the_recipe_names_every_geometry_source_and_each_exists():
    names = {path.name for path in recipe.sources()}
    assert names == {
        "__init__.py",
        "bake_floor_placements.py",
        "bed.py",
        "body.py",
        "doors.py",
        "face.py",
        "floor_placements.py",
        "floor_pose.py",
        "gesture.py",
        "hands.py",
        "mesh.py",
        "nav.py",
        "places.py",
        "seat.py",
    }
    assert all(path.is_file() for path in recipe.sources())
    assert len(recipe.digest()) == 64
