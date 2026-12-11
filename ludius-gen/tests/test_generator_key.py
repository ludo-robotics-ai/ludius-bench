"""Scenario keys sample coherent identities before any scene is authored."""

from dataclasses import asdict

import pytest
from ludius.house import HouseStore
from ludius.house.devices import Devices, RoomDevices
from ludius.house.places import Places, Room
from ludius.people.avatars import avatar_pool

from ludius_gen.key.housepool import house_pool, select_house
from ludius_gen.key.roles import view_house
from ludius_gen.key.world import DRINKS, build_world


def test_key_samples_identities_relationships_ages_and_distinct_baked_avatars() -> None:
    worlds = [build_world(seed) for seed in range(128)]
    assert asdict(worlds[0].residents[worlds[0].a]) == asdict(build_world(0).residents[worlds[0].a])
    assert len({world.cast_names() for world in worlds}) > 1
    gender_sets = {tuple(person.gender for person in world.residents.values()) for world in worlds}
    assert ("female", "female", "female") in gender_sets
    assert ("male", "male", "male") in gender_sets
    assert any(world.residents[world.visitor].age < 18 for world in worlds)
    assert any(world.residents[world.visitor].age >= 65 for world in worlds)
    assert len({world.residents[world.a].occupation for world in worlds}) > 1
    assert len({world.residents[world.a].relationships[world.b] for world in worlds}) == 4
    for world in worlds:
        assert len(world.residents) == 3
        resident_a, resident_b = world.residents[world.a], world.residents[world.b]
        assert len(world.room_use[world.private_room()]) == 1
        assert resident_a.context["usual_kind"] in DRINKS
        assert resident_b.context["usual_kind"] in DRINKS
        assert DRINKS[resident_a.context["usual_kind"]] in resident_a.preferences["drink"]
        assert "caffeine-free" not in DRINKS["pepsi_can"]
        for resident in (resident_a, resident_b):
            assert resident.context["daily"] in resident.preferences["drink"]
        relation = resident_a.relationships[world.b]
        if relation == "parent":
            assert resident_b.relationships[world.a] == "child"
            assert 8 <= resident_b.age <= 50
            assert 20 <= resident_a.age - resident_b.age <= 40
        elif relation == "older sibling":
            assert resident_b.relationships[world.a] == "younger sibling"
            assert resident_a.age > resident_b.age >= 8
        else:
            assert all(18 <= p.age <= 90 for p in (resident_a, resident_b))
        assert len({p.avatar for p in world.residents.values()}) == 3
        for person in world.residents.values():
            assert person.avatar in avatar_pool(person.age, person.gender)
            assert str(person.age) in person.identity
            assert person.nationality in person.identity
            assert "Age-group" in person.avatar_note
    assert any(p.gender == "nonbinary" for w in worlds for p in w.residents.values())
    assert len({p.nationality for w in worlds for p in w.residents.values()}) > 5
    assert any(p.age < 18 for w in worlds for p in (w.residents[w.a], w.residents[w.b]))
    assert any(w.residents[w.b].bedroom is None for w in worlds)
    assert any(w.residents[w.a].bedroom == w.residents[w.b].bedroom for w in worlds)


def test_fixed_avatar_age_groups_match_sampled_personas() -> None:
    avatar_pairs = (
        ("Female_Adult_01", "Female_Adult_05"),
        ("Female_Adult_01", "Male_Child_01"),
        ("Female_Child_01", "Male_Adult_01"),
        ("Female_Child_01", "Male_Child_01"),
    )
    for avatars in avatar_pairs:
        for seed in range(16):
            world = build_world(seed, resident_avatars=avatars)
            for name, avatar in zip((world.a, world.b), avatars, strict=True):
                person = world.residents[name]
                assert person.avatar == avatar
                assert (person.age >= 18) == ("_Adult_" in avatar)
                assert person.avatar in avatar_pool(person.age, person.gender)


def test_caffeine_revision_supersedes_the_earlier_brand_preference() -> None:
    world = build_world(0)
    resident = world.residents[world.a]
    assert "initially prefers Pepsi" in resident.preferences["drink"]
    assert "superseded" in resident.preferences["drink"]
    assert "caffeine-free cola only" in resident.preferences["caffeine"]
    assert "later caffeine restriction supersedes it" in resident.context["usual_timeline"]


def test_room_assignment_rejects_duplicate_resident_names() -> None:
    places = Places(
        house_key="example",
        rooms=tuple(
            Room(name=name, floor_area_m2=9)
            for name in ("bedroom-1", "bedroom-2", "kitchen", "living-room")
        ),
    )
    bare = Devices.bare("example", places.names())
    with pytest.raises(ValueError, match="resident names must be distinct"):
        view_house(places, ["alex", "alex"], devices=bare)
    view = view_house(places, ["alex", "robin"], devices=bare)
    assert view.dining is None
    assert "living-room: common room (living room)" in view.describe()
    assert "devices=lights, climate and speaker only" in view.describe()
    # A room's devices come from the catalogue and the prompt names them.
    with_tv = Devices(
        house_key="example",
        rooms={**bare.rooms, "living-room": RoomDevices(curtains=("w",), television=("tv",))},
    )
    lit = view_house(places, ["alex", "robin"], devices=with_tv)
    assert lit.room("living-room").television and lit.room("living-room").curtains
    assert not lit.room("kitchen").television
    assert (
        "living-room: common room (living room); standing-only; surfaces=[]; devices=curtains, television"
        in lit.describe()
    )
    assert view.resident_rooms == {
        "alex": "bedroom-1",
        "robin": "bedroom-2",
    }

    with_dining = Places(
        house_key="example",
        rooms=(*places.rooms, Room(name="dining-room", floor_area_m2=9)),
    )
    assert (
        view_house(
            with_dining, ["alex", "robin"], devices=Devices.bare("example", with_dining.names())
        ).dining
        == "dining-room"
    )


def test_house_selection_covers_only_baked_seeds_in_stable_order(monkeypatch) -> None:
    monkeypatch.setattr(HouseStore, "is_baked", lambda self, spec: spec.seed in {5, 1})
    assert [spec.seed for spec in house_pool()] == [1, 5]
    assert [select_house(seed).seed for seed in range(6)] == [1, 5, 1, 5, 1, 5]


def test_empty_house_pool_explains_how_to_bake_the_required_house(monkeypatch) -> None:
    monkeypatch.setattr(HouseStore, "is_baked", lambda self, spec: False)
    with pytest.raises(FileNotFoundError, match="no baked two-bedroom house") as error:
        select_house(0)
    assert "python -m ludius.house.bake --seed 0 --variant twobed --version 1.19.0" in str(
        error.value
    )
