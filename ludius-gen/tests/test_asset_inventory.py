from ludius.things.kinds import ThingKind

from ludius_gen import assets


def test_inventory_size_carries_the_width_staging_reads(monkeypatch, tmp_path):
    monkeypatch.setattr(
        assets,
        "load_thing_kinds",
        lambda _: {"cup": ThingKind(footprint_m=(0.1, 0.3), height_m=0.2)},
    )
    monkeypatch.setattr(assets, "objects_dir", lambda _: tmp_path)
    (tmp_path / "cup.blend").touch()
    cup = next(row for row in assets.asset_inventory() if row["kind"] == "cup")
    assert cup["size"]["width_m"] == 0.3
    assert cup["size"]["footprint_m"] == (0.1, 0.3)
