"""Pinned body vocabulary shared by generation and rendering.

Most bodies are Microsoft Rocketbox models. Rocketbox has no child younger than
about eight, and none of its elders, women or children reads as East Asian, so
those are baked in-house and published with the assets: MPFB2 humans (CC0)
bound to a Rocketbox skeleton, so the renderer poses them like any other. Asset
labels describe the source models' age, not nationality or gender identity.
"""

from pathlib import Path

ADULT_AVATARS = {
    "female": (
        *(f"Female_Adult_{n:02}" for n in range(1, 18)),
        "Female_Party_01",
        "Female_Party_02",
    ),
    "male": tuple(f"Male_Adult_{n:02}" for n in range(1, 22)),
}
CHILD_AVATARS = {
    "female": ("Female_Child_01", "Female_Child_02"),
    "male": ("Male_Child_01", "Male_Child_02"),
}
# Baked in-house, under `mpfb/` in the assets. An episode may name these;
# `avatar_pool` never draws them, so no generated cast changes body because
# they exist.
BAKED_AVATARS = {
    "adult": {
        "female": (
            "Female_Senior_01",
            "Female_Senior_01_Hanbok",
            "Female_Midlife_01",
            "Female_Midlife_01_Shoes",
            "Female_Midlife_01_Shoes_Hanbok",
            "Female_Midlife_02",
            "Female_Midlife_03",
            "Female_Midlife_03_Shoes",
            "Female_Midlife_03_Slippers",
            "Female_Midlife_03_Slippers_Hanbok",
        ),
        "male": (
            "Male_Senior_01",
            "Male_Senior_01_Hanbok",
            "Male_Midlife_01",
            "Male_Midlife_01_Hanbok",
        ),
    },
    "child": {
        "female": (
            "Female_Schoolchild_01",
            "Female_Schoolchild_01_Hanbok",
        ),
        "male": ("Male_Schoolchild_01", "Male_Schoolchild_01_Hanbok", "Male_Schoolchild_01_Shoes"),
    },
    "preschool": {"female": ("Female_Preschooler_01",), "male": ()},
}


_AVATAR_CATEGORIES = {
    name: category
    for category, pools in (
        ("Adults", (ADULT_AVATARS, BAKED_AVATARS["adult"])),
        ("Children", (CHILD_AVATARS, BAKED_AVATARS["child"], BAKED_AVATARS["preschool"])),
    )
    for pool in pools
    for names in pool.values()
    for name in names
}
_BAKED = frozenset(n for group in BAKED_AVATARS.values() for names in group.values() for n in names)


def avatars() -> dict[str, dict]:
    """Every avatar a cast member may wear, by age group and gender."""
    return {"adult": ADULT_AVATARS, "child": CHILD_AVATARS, "baked": BAKED_AVATARS}


def avatar_pool(age: int, gender: str) -> tuple[str, ...]:
    if age < 0 or gender not in {"female", "male", "nonbinary"}:
        raise ValueError(f"Invalid avatar selection: {age=}, {gender=}")
    pool = CHILD_AVATARS if age < 18 else ADULT_AVATARS
    return sum(pool.values(), ()) if gender == "nonbinary" else pool[gender]


def avatar_category(name: str) -> str:
    if name not in _AVATAR_CATEGORIES:
        raise ValueError(f"Unknown avatar: {name!r}")
    return _AVATAR_CATEGORIES[name]


def avatar_fbx(asset_root: Path, name: str) -> Path:
    """The facial FBX, with its `Textures/` folder beside its `Export/` folder."""
    category = avatar_category(name)
    if name in _BAKED:
        home = asset_root / "mpfb" / name
    else:
        home = asset_root / "rocketbox" / "Assets" / "Avatars" / category / name
    path = home / "Export" / f"{name}_facial.fbx"
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing avatar {name!r}: {path}; install a week with tools/fetch.py week, "
            "which brings the assets it runs with"
        )
    return path
