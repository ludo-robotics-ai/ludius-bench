from pathlib import Path

import pytest

from ludius.people.avatars import avatar_category, avatar_fbx, avatar_pool


def test_age_boundary_and_identity_do_not_force_adult_bodies_on_children():
    for gender in ("female", "male", "nonbinary"):
        assert all(avatar_category(a) == "Children" for a in avatar_pool(17, gender))
        assert all(avatar_category(a) == "Adults" for a in avatar_pool(18, gender))
    assert len(avatar_pool(8, "nonbinary")) == 4
    assert len(avatar_pool(49, "nonbinary")) == 40


def test_child_resolution_requires_actual_child_asset(tmp_path: Path):
    name = "Female_Child_01"
    with pytest.raises(FileNotFoundError, match=r"tools/fetch\.py week"):
        avatar_fbx(tmp_path, name)
    path = tmp_path / "rocketbox/Assets/Avatars/Children" / name / "Export" / f"{name}_facial.fbx"
    path.parent.mkdir(parents=True)
    path.touch()
    assert avatar_fbx(tmp_path, name) == path
    with pytest.raises(ValueError, match="Unknown"):
        avatar_fbx(tmp_path, "../../Male_Adult_01")


def test_a_preschooler_resolves_to_its_bake_and_is_never_drawn(tmp_path: Path):
    """Rocketbox has no child under about eight; the baked one lives apart and is opt-in."""
    name = "Female_Preschooler_01"
    assert avatar_category(name) == "Children"
    assert all(
        name not in avatar_pool(age, g) for age in (2, 4, 6) for g in ("female", "nonbinary")
    )
    with pytest.raises(FileNotFoundError, match=r"tools/fetch\.py week"):
        avatar_fbx(tmp_path, name)
    path = tmp_path / "mpfb" / name / "Export" / f"{name}_facial.fbx"
    path.parent.mkdir(parents=True)
    path.touch()
    assert avatar_fbx(tmp_path, name) == path
