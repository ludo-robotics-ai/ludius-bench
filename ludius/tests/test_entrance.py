"""Entry extraction preserves the measured coordinates and navigation labels."""

from ludius.house.bake.entrance import partition_entrance, rename_navigation
from ludius.house.places import Anchor, Places, Room


def test_entry_is_a_partition_not_a_second_copy_of_floor_positions():
    anchors = tuple(
        Anchor(name=f"floor-{i}", kind="floor", at=(float(i % 6), float(i // 6), 0), clear_m=1)
        for i in range(24)
    )
    places = Places(
        house_key="example", rooms=(Room(name="living-room", floor_area_m2=30, anchors=anchors),)
    )
    changed, renames = partition_entrance(places, (0, 0, 1))
    positions = [a.at for r in changed.rooms for a in r.anchors]
    assert len(positions) == len(set(positions)) == len(anchors)
    assert set(positions) == {a.at for a in anchors}
    assert sum(r.floor_area_m2 for r in changed.rooms) == 30
    old = {f"living-room/{a.name}" for a in anchors}
    new = {f"{r.name}/{a.name}" for r in changed.rooms for a in r.anchors}
    assert set(renames) == old and set(renames.values()) == new
    table = {
        "sights": {n: "deadbeef" for n in old},
        "sight_targets": sorted(old),
        "edges": [{"a": sorted(old)[0], "b": sorted(old)[1], "d_m": 1}],
    }
    remapped = rename_navigation(table, renames)
    assert set(remapped["sights"]) == new
    assert set(remapped["sights"].values()) == {"deadbeef"}
    assert remapped["sight_targets"] == [renames[n] for n in sorted(old)]
