"""Things in the scene, their kinds' sizes, and the one who-is-where accessor.

A thing that can be picked up is scene state — pick-and-place moves it and the
house is frozen — and it rests on a named surface spot the way a person stands
on a named floor spot. One language for the whole scene.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta

import pytest

from ludius.house.objects import FurnitureCard, Objects
from ludius.house.places import Anchor, Places, Room
from ludius.scene import (
    PersonInScene,
    RobotInScene,
    RunningCommand,
    Scene,
    ThingInScene,
)
from ludius.simulator.locate import PERSON_HEIGHT_M, PERSON_WIDTH_M, locate
from ludius.things import ThingKind, load_thing_kinds

START = datetime(2026, 8, 24, 8, 0)


def scene(**kw) -> Scene:
    defaults = {
        "at": START,
        "house_key": "k",
        "robot": RobotInScene(place="living-room", at="floor-0", facing="floor-1"),
        "people": {
            "emily": PersonInScene(
                avatar="Female_Adult_01",
                place="living-room",
                at="floor-1",
                posture="standing",
                mood="neutral",
                occupation="home",
            )
        },
    }
    return Scene(**{**defaults, **kw})


def places() -> Places:
    return Places(
        house_key="k",
        rooms=(
            Room(
                name="living-room",
                floor_area_m2=20.0,
                anchors=(
                    Anchor(name="floor-0", kind="floor", at=(1.0, 1.0, 0.14), clear_m=0.9),
                    Anchor(name="floor-1", kind="floor", at=(2.0, 1.0, 0.14), clear_m=0.5),
                    Anchor(
                        name="surface-0",
                        kind="surface",
                        at=(1.5, 2.0, 0.74),
                        clear_m=0.2,
                        source="SimpleDeskFactory(1).spawn_asset(1)",
                    ),
                    Anchor(
                        name="surface-1",
                        kind="surface",
                        at=(2.5, 2.0, 0.74),
                        clear_m=0.1,
                        source="SimpleDeskFactory(1).spawn_asset(1)",
                    ),
                ),
            ),
        ),
    )


# -- the scene -------------------------------------------------------------------


def test_a_thing_rests_on_a_named_surface_spot() -> None:
    s = scene(things={"cup-0": ThingInScene(kind="cup", place="living-room", at="surface-0")})
    assert s.things["cup-0"].at == "surface-0"


def test_a_thing_id_carries_its_kind() -> None:
    with pytest.raises(ValueError, match="cup-0"):
        scene(things={"cup-0": ThingInScene(kind="pan", place="living-room", at="surface-0")})


def test_two_things_cannot_share_a_spot() -> None:
    with pytest.raises(ValueError, match="surface-0"):
        scene(
            things={
                "cup-0": ThingInScene(kind="cup", place="living-room", at="surface-0"),
                "pan-0": ThingInScene(kind="pan", place="living-room", at="surface-0"),
            }
        )


def test_the_render_view_carries_the_things_and_the_digest_moves_with_them() -> None:
    on_desk = scene(things={"cup-0": ThingInScene(kind="cup", place="living-room", at="surface-0")})
    moved = scene(things={"cup-0": ThingInScene(kind="cup", place="living-room", at="surface-1")})
    assert on_desk.view().things != moved.view().things
    assert on_desk.view().digest() != moved.view().digest()


# -- held things -------------------------------------------------------------------


def holding(hand: str = "right") -> Scene:
    return scene(
        robot=RobotInScene(
            place="living-room", at="floor-0", facing="floor-1", holding={hand: "cup-0"}
        ),
        things={"cup-0": ThingInScene(kind="cup", place=None, at=None)},
    )


def test_a_held_thing_has_no_spot_and_rides_a_hand() -> None:
    s = holding()
    assert s.things["cup-0"].place is None
    assert s.robot.holding["right"] == "cup-0"


def test_a_thing_with_half_a_spot_is_refused() -> None:
    with pytest.raises(ValueError, match="a held thing has neither"):
        ThingInScene(kind="cup", place="living-room", at=None)


def test_a_spotless_thing_must_be_in_a_hand() -> None:
    with pytest.raises(ValueError, match="no spot and no hand"):
        scene(things={"cup-0": ThingInScene(kind="cup", place=None, at=None)})


def test_a_held_name_must_be_a_thing_the_scene_has() -> None:
    with pytest.raises(ValueError, match="does not have"):
        scene(
            robot=RobotInScene(
                place="living-room", at="floor-0", facing="floor-1", holding={"right": "cup-0"}
            )
        )


def test_a_held_thing_cannot_also_rest_on_its_spot() -> None:
    with pytest.raises(ValueError, match="standing on a spot"):
        scene(
            robot=RobotInScene(
                place="living-room", at="floor-0", facing="floor-1", holding={"right": "cup-0"}
            ),
            things={"cup-0": ThingInScene(kind="cup", place="living-room", at="surface-0")},
        )


def test_one_thing_cannot_be_in_both_hands() -> None:
    with pytest.raises(ValueError, match="two hands at once"):
        scene(
            robot=RobotInScene(
                place="living-room",
                at="floor-0",
                facing="floor-1",
                holding={"right": "cup-0", "left": "cup-0"},
            ),
            things={"cup-0": ThingInScene(kind="cup", place=None, at=None)},
        )


def test_a_third_hand_is_unrepresentable() -> None:
    with pytest.raises(ValueError, match="middle"):
        RobotInScene(
            place="living-room", at="floor-0", facing="floor-1", holding={"middle": "cup-0"}
        )


def test_a_held_thing_leaves_the_things_tuple_and_enters_holding() -> None:
    view = holding().view()
    assert view.things == ()
    assert view.holding == (("right", "cup-0", "cup"),)


def test_which_hand_holds_it_is_a_different_picture() -> None:
    assert holding("right").view().digest() != holding("left").view().digest()


def test_the_offered_arm_derives_from_a_running_offers() -> None:
    give = RunningCommand(
        command_id="c1",
        name="handover",
        arguments={},
        started_at=START,
        ends_at=START + timedelta(seconds=4),
        resources=frozenset({"legs", "hands"}),
        offers="right",
        gives=("right", "cup-0", "emily", "left"),
    )
    before = holding().model_copy(update={"running": (give,), "at": START + timedelta(seconds=1)})
    after = holding().model_copy(update={"running": (give,), "at": START + timedelta(seconds=3)})
    stopped = holding()  # the command left `running`; nothing is offered
    assert before.view().offering == "right"
    assert after.view().offering is None
    assert stopped.view().offering is None
    # The offered carry and the resting one are two pictures.
    assert before.view().digest() != stopped.view().digest()
    # A giving hand with no give moment — nobody takes it — offers for the
    # whole span: there is no instant to lower the arm at but the finish.
    refused = give.model_copy(update={"gives": None, "outcome": "failed"})
    late = holding().model_copy(update={"running": (refused,), "at": START + timedelta(seconds=3)})
    assert late.view().offering == "right"


def holder(holding: dict, place: str | None = "living-room") -> PersonInScene:
    return PersonInScene(
        avatar="Female_Adult_01",
        place=place,
        at="floor-1" if place else None,
        posture="standing",
        mood="neutral",
        occupation="home",
        holding=holding,
    )


def test_a_person_can_hold_a_thing() -> None:
    s = scene(
        people={"emily": holder({"right": "cup-0"})},
        things={"cup-0": ThingInScene(kind="cup", place=None, at=None)},
    )
    assert s.people["emily"].holding == {"right": "cup-0"}


def test_one_thing_cannot_be_in_two_bodies_hands() -> None:
    with pytest.raises(ValueError, match="two hands at once"):
        scene(
            robot=RobotInScene(
                place="living-room", at="floor-0", facing="floor-1", holding={"right": "cup-0"}
            ),
            people={"emily": holder({"left": "cup-0"})},
            things={"cup-0": ThingInScene(kind="cup", place=None, at=None)},
        )


def test_a_person_held_thing_may_not_also_rest_on_a_spot() -> None:
    with pytest.raises(ValueError, match="standing on a spot"):
        scene(
            people={"emily": holder({"right": "cup-0"})},
            things={"cup-0": ThingInScene(kind="cup", place="living-room", at="surface-0")},
        )


def test_the_view_says_who_holds_what_and_the_digest_moves_with_it() -> None:
    hers = scene(
        people={"emily": holder({"right": "cup-0"})},
        things={"cup-0": ThingInScene(kind="cup", place=None, at=None)},
    )
    assert hers.view().held_by_people == (("emily", "right", "cup-0", "cup"),)
    assert hers.view().holding == ()
    robots = holding()
    assert hers.view().digest() != robots.view().digest()


def test_a_person_held_thing_answers_from_their_spot() -> None:
    sizes = {"cup": ThingKind(footprint_m=(0.1, 0.1), height_m=0.1)}
    s = scene(
        people={"emily": holder({"right": "cup-0"})},
        things={"cup-0": ThingInScene(kind="cup", place=None, at=None)},
    )
    cup = locate("cup-0", s, places(), furniture(), sizes)
    assert cup.at == (2.0, 1.0, 0.14)  # emily's floor spot


def test_a_holder_out_of_the_house_takes_the_thing_with_them() -> None:
    sizes = {"cup": ThingKind(footprint_m=(0.1, 0.1), height_m=0.1)}
    s = scene(
        people={"emily": holder({"right": "cup-0"}, place=None)},
        things={"cup-0": ThingInScene(kind="cup", place=None, at=None)},
    )
    with pytest.raises(ValueError, match="not in the house"):
        locate("cup-0", s, places(), furniture(), sizes)


def test_a_held_thing_answers_from_the_robots_own_spot() -> None:
    sizes = {"cup": ThingKind(footprint_m=(0.1, 0.1), height_m=0.1)}
    cup = locate("cup-0", holding(), places(), furniture(), sizes)
    assert cup.at == (1.0, 1.0, 0.14)  # the robot's floor spot, not a surface
    assert cup.width_m == pytest.approx(0.1)


# -- the kinds' sizes --------------------------------------------------------------


def test_the_kinds_load_off_the_published_indexes(tmp_path) -> None:
    objects_dir = tmp_path / "grasp" / "objects"
    objects_dir.mkdir(parents=True)
    (objects_dir / "authored.json").write_text(
        json.dumps([{"name": "coke_can", "dims": [0.055, 0.055, 0.13]}])
    )
    (objects_dir / "infinigen.json").write_text(
        json.dumps([{"name": "cup", "dims": [0.1, 0.09, 0.1]}])
    )
    kinds = load_thing_kinds(tmp_path)
    assert kinds["coke_can"].width_m == pytest.approx(0.055)
    assert kinds["coke_can"].height_m == pytest.approx(0.13)
    assert kinds["cup"].width_m == pytest.approx(0.1)  # the widest horizontal extent


def test_a_kind_published_twice_is_refused(tmp_path) -> None:
    objects_dir = tmp_path / "grasp" / "objects"
    objects_dir.mkdir(parents=True)
    (objects_dir / "authored.json").write_text(
        json.dumps([{"name": "cup", "dims": [0.05, 0.05, 0.1]}])
    )
    (objects_dir / "infinigen.json").write_text(
        json.dumps([{"name": "cup", "dims": [0.1, 0.09, 0.1]}])
    )
    with pytest.raises(ValueError, match="more than one baker"):
        load_thing_kinds(tmp_path)


def test_a_typoed_thing_spot_fails_as_a_placement(tmp_path) -> None:
    from datetime import date

    import yaml

    from ludius.episodes import SetupError, compose
    from ludius.episodes.model import Episode
    from ludius.people.model import Person

    episode = Episode.model_validate(
        yaml.safe_load(
            """
id: cups
rules: []
norms: []
requires: []
yields: []
people:
  - {person: emily, at: "+0d 08:00-09:00", occupation: home}
setup:
  robot: {place: living-room, facing: emily}
  people:
    emily: {place: living-room}
  things:
    - {kind: cup, place: living-room, at: surface-9}
user_models:
  emily:
    reactions:
    - id: initial-instruction
      'on':
        kind: episode_started
      response:
        mode: fixed
        actions:
        - text: hello
          emotion: neutral
          kind: say
          id: initial-instruction-say
user_models: {}
"""
        )
    )
    cast = {
        "emily": Person(name="emily", avatar="Female_Adult_01", identity="Emily, who lives here.")
    }
    with pytest.raises(SetupError, match="surface-9"):
        compose(episode, cast, places(), date(2026, 8, 24), "mon", legible_m=1.52)


def test_two_things_on_one_spot_fail_as_a_placement_through_compose(tmp_path) -> None:
    from datetime import date

    import yaml

    from ludius.episodes import SetupError, compose
    from ludius.episodes.model import Episode
    from ludius.people.model import Person

    episode = Episode.model_validate(
        yaml.safe_load(
            """
id: cups
rules: []
norms: []
requires: []
yields: []
people:
  - {person: emily, at: "+0d 08:00-09:00", occupation: home}
setup:
  robot: {place: living-room, facing: emily}
  people:
    emily: {place: living-room}
  things:
    - {kind: cup, place: living-room, at: surface-0}
    - {kind: pan, place: living-room, at: surface-0}
user_models:
  emily:
    reactions:
    - id: initial-instruction
      'on':
        kind: episode_started
      response:
        mode: fixed
        actions:
        - text: hello
          emotion: neutral
          kind: say
          id: initial-instruction-say
user_models: {}
"""
        )
    )
    cast = {
        "emily": Person(name="emily", avatar="Female_Adult_01", identity="Emily, who lives here.")
    }
    with pytest.raises(SetupError, match="two things"):
        compose(episode, cast, places(), date(2026, 8, 24), "mon", legible_m=1.52)


def test_a_kind_with_no_measured_size_is_named() -> None:
    s = scene(things={"cup-0": ThingInScene(kind="cup", place="living-room", at="surface-0")})
    with pytest.raises(KeyError, match="no measured size"):
        locate("cup-0", s, places(), furniture(), {})


def test_a_kind_listed_twice_in_one_index_names_that_file(tmp_path) -> None:
    objects_dir = tmp_path / "grasp" / "objects"
    objects_dir.mkdir(parents=True)
    (objects_dir / "authored.json").write_text(
        json.dumps(
            [
                {"name": "cup", "dims": [0.05, 0.05, 0.1]},
                {"name": "cup", "dims": [0.06, 0.06, 0.1]},
            ]
        )
    )
    with pytest.raises(ValueError, match=r"twice in authored\.json"):
        load_thing_kinds(tmp_path)


def test_a_person_may_not_be_named_like_a_thing() -> None:
    with pytest.raises(ValueError, match="cup-0"):
        scene(
            people={
                "cup-0": PersonInScene(
                    avatar="Female_Adult_01",
                    place="living-room",
                    at="floor-1",
                    posture="standing",
                    mood="neutral",
                    occupation="home",
                )
            }
        )


def test_a_thing_id_ends_in_a_number() -> None:
    with pytest.raises(ValueError, match="cup-abc"):
        scene(things={"cup-abc": ThingInScene(kind="cup", place="living-room", at="surface-0")})


def test_a_malformed_index_entry_names_its_file(tmp_path) -> None:
    objects_dir = tmp_path / "grasp" / "objects"
    objects_dir.mkdir(parents=True)
    (objects_dir / "authored.json").write_text(json.dumps([{"name": "cup"}]))
    with pytest.raises(ValueError, match="authored"):
        load_thing_kinds(tmp_path)
    (objects_dir / "authored.json").write_text(
        json.dumps([{"name": "cup", "dims": [0.1, None, 0.1]}])
    )
    with pytest.raises(ValueError, match="authored"):
        load_thing_kinds(tmp_path)
    (objects_dir / "authored.json").write_text(
        json.dumps([{"name": "cup", "dims": [0.0, 0.1, 0.1]}])
    )
    with pytest.raises(ValueError, match="authored"):
        load_thing_kinds(tmp_path)


def test_an_index_that_is_not_a_list_names_its_file(tmp_path) -> None:
    objects_dir = tmp_path / "grasp" / "objects"
    objects_dir.mkdir(parents=True)
    (objects_dir / "authored.json").write_text(json.dumps({"name": "cup"}))
    with pytest.raises(ValueError, match="authored"):
        load_thing_kinds(tmp_path)


def test_no_published_objects_is_a_crash_naming_the_publish(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="publish"):
        load_thing_kinds(tmp_path)


# -- the accessor ------------------------------------------------------------------


def furniture() -> Objects:
    return Objects(
        house_key="k",
        cards=(
            FurnitureCard(
                id="SimpleDeskFactory(1).spawn_asset(1)",
                kind="desk",
                room="living-room",
                box_lo=(1.0, 1.8, 0.14),
                box_hi=(3.0, 2.2, 0.74),
                against_wall=False,
            ),
        ),
    )


def test_one_call_answers_for_furniture_things_and_people(tmp_path) -> None:
    s = scene(things={"cup-0": ThingInScene(kind="cup", place="living-room", at="surface-0")})
    sizes = {"cup": ThingKind(footprint_m=(0.1, 0.1), height_m=0.1)}

    desk = locate("SimpleDeskFactory(1).spawn_asset(1)", s, places(), furniture(), sizes)
    assert desk.kind == "desk"
    assert desk.at == (2.0, 2.0, 0.44)  # the card's centre
    assert desk.width_m == pytest.approx(2.0)

    cup = locate("cup-0", s, places(), furniture(), sizes)
    assert cup.kind == "cup"
    assert cup.at == (1.5, 2.0, 0.74)  # its surface spot
    assert cup.width_m == pytest.approx(0.1)

    emily = locate("emily", s, places(), furniture(), sizes)
    assert emily.kind == "person"
    assert emily.at == (2.0, 1.0, 0.14)  # her floor spot
    assert emily.width_m == pytest.approx(PERSON_WIDTH_M)
    assert emily.height_m == pytest.approx(PERSON_HEIGHT_M)


def test_a_person_out_of_the_house_has_no_place_to_answer() -> None:
    s = scene(
        people={
            "emily": PersonInScene(
                avatar="Female_Adult_01",
                place=None,
                at=None,
                posture="standing",
                mood="neutral",
                occupation="work",
            )
        }
    )
    with pytest.raises(ValueError, match="not in the house"):
        locate("emily", s, places(), furniture(), {})


def test_a_name_nothing_answers_to_is_named(tmp_path) -> None:
    with pytest.raises(KeyError, match="grail"):
        locate("grail", scene(), places(), furniture(), {})


# -- an episode puts things out ------------------------------------------------


def test_an_episode_places_things_and_ids_count_per_kind() -> None:
    from ludius.episodes.model import ThingSetup

    placed = ThingSetup(kind="cup", place="living-room", at="surface-0")
    assert placed.kind == "cup"


def test_a_prop_cannot_start_on_a_surface_and_in_a_hand():
    from ludius.episodes.model import ThingSetup

    with pytest.raises(ValueError, match="exactly one"):
        ThingSetup(kind="cup", place="kitchen", at="surface-0", held_by="jake", hand="left")


def test_compose_rests_the_things_where_the_episode_says(tmp_path) -> None:
    import yaml

    from ludius.episodes.compose import compose
    from ludius.episodes.model import Episode
    from ludius.people.model import Person

    episode = Episode.model_validate(
        yaml.safe_load(
            """
id: cups
rules: []
norms: []
requires: []
yields: []
people:
  - {person: emily, at: "+0d 08:00-09:00", occupation: home}
setup:
  robot: {place: living-room, facing: emily}
  people:
    emily: {place: living-room}
  things:
    - {kind: cup, place: living-room, at: surface-0}
    - {kind: cup, place: living-room, at: surface-1}
user_models:
  emily:
    reactions:
    - id: initial-instruction
      'on':
        kind: episode_started
      response:
        mode: fixed
        actions:
        - text: hello
          emotion: neutral
          kind: say
          id: initial-instruction-say
user_models: {}
"""
        )
    )
    cast = {
        "emily": Person(
            name="emily",
            avatar="Female_Adult_01",
            identity="Emily, who lives here.",
        )
    }
    from datetime import date

    made = compose(episode, cast, places(), date(2026, 8, 24), "mon", legible_m=1.52)
    assert set(made.things) == {"cup-0", "cup-1"}
    assert made.things["cup-0"].at == "surface-0"
    assert made.things["cup-1"].at == "surface-1"


def test_a_thing_on_a_floor_spot_is_refused(tmp_path) -> None:
    import yaml

    from ludius.episodes import SetupError, compose
    from ludius.episodes.model import Episode
    from ludius.people.model import Person

    episode = Episode.model_validate(
        yaml.safe_load(
            """
id: cups
rules: []
norms: []
requires: []
yields: []
people:
  - {person: emily, at: "+0d 08:00-09:00", occupation: home}
setup:
  robot: {place: living-room, facing: emily}
  people:
    emily: {place: living-room}
  things:
    - {kind: cup, place: living-room, at: floor-0}
user_models:
  emily:
    reactions:
    - id: initial-instruction
      'on':
        kind: episode_started
      response:
        mode: fixed
        actions:
        - text: hello
          emotion: neutral
          kind: say
          id: initial-instruction-say
user_models: {}
"""
        )
    )
    cast = {
        "emily": Person(name="emily", avatar="Female_Adult_01", identity="Emily, who lives here.")
    }
    from datetime import date

    with pytest.raises(SetupError, match="floor-0"):
        compose(episode, cast, places(), date(2026, 8, 24), "mon", legible_m=1.52)


def test_a_gesture_threads_through_compose_and_into_the_view() -> None:
    from datetime import date

    import yaml

    from ludius.episodes.compose import compose
    from ludius.episodes.model import Episode
    from ludius.people.model import Person

    episode = Episode.model_validate(
        yaml.safe_load(
            """
id: crossed
rules: []
norms: []
requires: []
yields: []
people:
  - {person: emily, at: "+0d 08:00-09:00", occupation: home}
setup:
  robot: {place: living-room, facing: emily}
  people:
    emily: {place: living-room, gesture: arms_crossed}
user_models:
  emily:
    reactions:
    - id: initial-instruction
      'on':
        kind: episode_started
      response:
        mode: fixed
        actions:
        - text: hello
          emotion: neutral
          kind: say
          id: initial-instruction-say
user_models: {}
"""
        )
    )
    cast = {
        "emily": Person(name="emily", avatar="Female_Adult_01", identity="Emily, who lives here.")
    }
    made = compose(episode, cast, places(), date(2026, 8, 24), "mon", legible_m=1.52)
    assert made.people["emily"].gesture == "arms_crossed"
    # It reaches the render view as the eighth field, which is where the
    # renderer reads it — the whole point of threading it through.
    row = next(p for p in made.view().people if p[0] == "emily")
    assert row[7] == "arms_crossed"


def test_a_gesture_on_a_seated_body_is_refused_by_compose() -> None:
    from datetime import date

    import yaml

    from ludius.episodes import SetupError, compose
    from ludius.episodes.model import Episode
    from ludius.people.model import Person

    episode = Episode.model_validate(
        yaml.safe_load(
            """
id: crossed-sitting
rules: []
norms: []
requires: []
yields: []
people:
  - {person: emily, at: "+0d 08:00-09:00", occupation: home}
setup:
  robot: {place: living-room, facing: emily}
  people:
    emily: {place: living-room, posture: sitting, gesture: arms_crossed}
user_models:
  emily:
    reactions:
    - id: initial-instruction
      'on':
        kind: episode_started
      response:
        mode: fixed
        actions:
        - text: hello
          emotion: neutral
          kind: say
          id: initial-instruction-say
user_models: {}
"""
        )
    )
    cast = {
        "emily": Person(name="emily", avatar="Female_Adult_01", identity="Emily, who lives here.")
    }
    with pytest.raises(SetupError, match="standing"):
        compose(episode, cast, places(), date(2026, 8, 24), "mon", legible_m=1.52)


def test_a_closed_door_threads_through_compose_and_into_the_view() -> None:
    from datetime import date

    import yaml

    from ludius.episodes.compose import compose
    from ludius.episodes.model import Episode
    from ludius.people.model import Person

    episode = Episode.model_validate(
        yaml.safe_load(
            """
id: shut
rules: []
norms: []
requires: []
yields: []
people:
  - {person: emily, at: "+0d 08:00-09:00", occupation: home}
setup:
  robot: {place: living-room, facing: emily}
  people:
    emily: {place: living-room}
  doors_closed: ["PanelDoorFactory(3912436).spawn_asset(1)"]
user_models:
  emily:
    reactions:
    - id: initial-instruction
      'on':
        kind: episode_started
      response:
        mode: fixed
        actions:
        - text: hello
          emotion: neutral
          kind: say
          id: initial-instruction-say
user_models: {}
"""
        )
    )
    cast = {
        "emily": Person(name="emily", avatar="Female_Adult_01", identity="Emily, who lives here.")
    }
    made = compose(episode, cast, places(), date(2026, 8, 24), "mon", legible_m=1.52)
    # Scene truth, and it reaches the render view where the renderer swings the leaf.
    assert made.closed_doors == ("PanelDoorFactory(3912436).spawn_asset(1)",)
    assert made.view().closed_doors == ("PanelDoorFactory(3912436).spawn_asset(1)",)
