"""A scenario is content, and the code that reads it names nobody.

These load the real `emily-alone` directory rather than a fixture, because the
thing worth checking is that the shipped scenario is valid — and then build a
second one in a temp directory to check that a copied, edited directory runs
too. That is the test that a module holds a shape and not an instance.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError
from start_fixtures import initial_models

from ludius.episodes import CalendarError, Episode, SetupError, check, compose
from ludius.episodes.model import Setup
from ludius.house import Anchor, Places, Room
from ludius.scenarios import Scenario

COMPONENT = Path(__file__).resolve().parents[1]
SCENARIOS = COMPONENT / "scenarios"
CATALOGUES = COMPONENT / "catalogues"

# The face-legibility bound at the width the loop draws. Written out rather
# than imported so a change to the frame does not quietly move what these
# tests are asserting about placement.
LEGIBLE_M = 1.53

# Every episode opens with one, so every episode built here needs one. These
# tests are about placement and composition; the line itself is filler.
INITIAL_MODELS = initial_models(person="emily", text="Hi.", emotion="neutral")


@pytest.fixture
def emily() -> Scenario:
    return Scenario.load(SCENARIOS / "emily-alone", CATALOGUES)


@pytest.fixture
def rooms() -> Places:
    """The rooms the baked singleroom house has, by name.

    Written out rather than loaded so these run without a twenty-minute bake.
    The names are the real ones — `HouseStore().load(...).places.names()` on a
    baked `seed=0 variant=singleroom` house returns exactly these five.
    """
    # The living room gets three places to stand, because that is what the code
    # under test needs to be able to do anything: the robot takes one, and a
    # person has to be put somewhere that is neither inside it nor too far for
    # the face to read. `floor-1` is 1.0 m from `floor-0`, inside the window;
    # `floor-2` is 3.0 m away, outside it, which is what makes the refusal
    # testable. The other rooms keep one, since nothing stands in them.
    living = Room(
        name="living-room",
        floor_area_m2=40.0,
        anchors=(
            Anchor(name="floor-0", kind="floor", at=(0.0, 0.0, 0.0), clear_m=0.9),
            Anchor(name="floor-1", kind="floor", at=(1.0, 0.0, 0.0), clear_m=0.6),
            Anchor(name="floor-2", kind="floor", at=(3.0, 0.0, 0.0), clear_m=0.5),
        ),
    )
    others = tuple(
        Room(
            name=name,
            floor_area_m2=10.0,
            anchors=(Anchor(name="floor-0", kind="floor", at=(0.0, 0.0, 0.0), clear_m=0.5),),
        )
        for name in ("bathroom", "bedroom", "dining-room", "kitchen")
    )
    return Places(house_key="c334dde679d1c02d", rooms=(*others, living))


@pytest.mark.parametrize("producer", ["fact", "preference", None])
def test_disclosed_fact_requires_the_same_earlier_fact(emily, producer):
    fact = {"kind": "fact", "person": "emily", "id": "book-owner"}
    first = emily.episodes["introduction"].model_dump()
    second = emily.episodes["fetch-a-soda"].model_dump()
    first["yields"] = [] if producer is None else [{**fact, "kind": producer}]
    second["requires"] = [fact]
    placed = [("mon", Episode.model_validate(first)), ("tue", Episode.model_validate(second))]
    if producer == "fact":
        check(placed)
    else:
        with pytest.raises(CalendarError, match="nothing earlier"):
            check(placed)


def test_fact_about_an_unknown_person_is_rejected_at_load(tmp_path):
    root = tmp_path / "scenario"
    shutil.copytree(SCENARIOS / "emily-alone", root)
    path = root / "episodes/introduction.yaml"
    data = yaml.safe_load(path.read_text())
    data["yields"] = [{"kind": "fact", "person": "missing-person", "id": "book-owner"}]
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(KeyError, match="not in the cast"):
        Scenario.load(root, CATALOGUES)


def test_the_shipped_scenario_only_names_rooms_the_house_has(
    emily: Scenario, rooms: Places
) -> None:
    emily.validate_places(rooms, LEGIBLE_M)


def test_introduction_carries_episode_evaluation(emily: Scenario) -> None:
    evaluation = emily.episodes["introduction"].evaluation
    assert evaluation is not None
    assert [criterion.id for criterion in evaluation.criteria] == ["introduction-response"]


def test_a_place_the_house_does_not_have_is_refused(tmp_path, rooms: Places) -> None:
    """One dropped letter, and without this the episode loads and does nothing.

    `SpeechHeardBy` compares the listener's place with the robot's, so a robot
    standing in a room that does not exist matches nobody: the trigger never
    fires and the run ends with the week over and nothing said. Edited on disk
    because the models are frozen, which is why this has to be caught at load
    rather than repaired later.
    """
    root = tmp_path / "typo"
    shutil.copytree(SCENARIOS / "emily-alone", root)
    episode = yaml.safe_load((root / "episodes" / "introduction.yaml").read_text())
    episode["setup"]["robot"]["place"] = "libary"
    (root / "episodes" / "introduction.yaml").write_text(yaml.safe_dump(episode))

    scenario = Scenario.load(root, CATALOGUES)
    with pytest.raises(KeyError) as raised:
        scenario.validate_places(rooms, LEGIBLE_M)
    assert "libary" in str(raised.value)
    assert "introduction setup.robot" in str(raised.value)


def test_an_anchor_is_checked_against_the_room_the_routine_puts_them_in(
    tmp_path, rooms: Places
) -> None:
    """An episode that names `at` and leaves `place` to the routine.

    The room is then whatever the routine says at the hour the episode opens,
    not the person's default place. Checking the default instead would validate
    the anchor against a room nobody will be standing in — passing when it
    should fail, or the reverse.

    Emily's default place is the living room; here her routine has her in the
    kitchen at 08:00, and the episode names a living-room anchor. The kitchen
    fixture has one spot, `floor-0`, so `floor-2` is not in it.
    """
    root = tmp_path / "elsewhere"
    shutil.copytree(SCENARIOS / "emily-alone", root)

    person = yaml.safe_load((root / "people" / "emily.yaml").read_text())
    person["routine"].append(
        {"days": ["mon"], "hours": "08-09", "occupation": "home", "place": "kitchen"}
    )
    (root / "people" / "emily.yaml").write_text(yaml.safe_dump(person))

    episode = yaml.safe_load((root / "episodes" / "introduction.yaml").read_text())
    # `at` only. Where she is comes from the routine above.
    episode["setup"]["people"]["emily"] = {"at": "floor-2", "posture": "standing"}
    episode["setup"]["robot"]["facing"] = "floor-1"
    (root / "episodes" / "introduction.yaml").write_text(yaml.safe_dump(episode))

    scenario = Scenario.load(root, CATALOGUES)
    # The message names who asked, not only what was missing: with several
    # episodes each naming spots, a bad name without its source is a search.
    with pytest.raises(SetupError, match=r"introduction setup for emily on mon.*floor-2"):
        scenario.validate_places(rooms, LEGIBLE_M)


def test_an_anchor_for_somebody_out_of_the_house_is_refused(tmp_path, rooms: Places) -> None:
    """A spot is somewhere in a room, and they are in no room at all."""
    root = tmp_path / "out"
    shutil.copytree(SCENARIOS / "emily-alone", root)

    person = yaml.safe_load((root / "people" / "emily.yaml").read_text())
    person["routine"].append(
        {"days": ["mon"], "hours": "08-09", "occupation": "work", "place": None}
    )
    (root / "people" / "emily.yaml").write_text(yaml.safe_dump(person))

    episode = yaml.safe_load((root / "episodes" / "introduction.yaml").read_text())
    episode["setup"]["people"]["emily"] = {"at": "floor-1", "posture": "standing"}
    episode["setup"]["robot"]["facing"] = "floor-1"
    (root / "episodes" / "introduction.yaml").write_text(yaml.safe_dump(episode))

    scenario = Scenario.load(root, CATALOGUES)
    with pytest.raises(SetupError, match="out of the house"):
        scenario.validate_places(rooms, LEGIBLE_M)


def test_a_routine_place_the_house_does_not_have_is_refused(tmp_path, rooms: Places) -> None:
    """Not only the hour the episode opens on.

    A routine names rooms for hours no episode composes, so checking just the
    opening scene would let `bedrom` sit in the file until the night it is read.
    """
    root = tmp_path / "typo"
    shutil.copytree(SCENARIOS / "emily-alone", root)
    person = yaml.safe_load((root / "people" / "emily.yaml").read_text())
    for entry in person["routine"]:
        if entry["place"] == "bedroom":
            entry["place"] = "bedrom"
    (root / "people" / "emily.yaml").write_text(yaml.safe_dump(person))

    scenario = Scenario.load(root, CATALOGUES)
    with pytest.raises(KeyError, match="bedrom"):
        scenario.validate_places(rooms, LEGIBLE_M)


def test_out_of_the_house_is_not_a_typo(emily: Scenario, rooms: Places) -> None:
    """A routine says "not in the house" by leaving the place empty, and Emily's
    working hours do exactly that."""
    working = [e for e in emily.cast["emily"].routine if e.occupation == "work"]
    assert working and all(e.place is None for e in working)
    emily.validate_places(rooms, LEGIBLE_M)


def test_the_shipped_scenario_loads_and_its_week_checks_out(emily: Scenario) -> None:
    assert emily.file.id == "emily-alone"
    assert list(emily.cast) == ["emily"]
    assert [e.episode for e in emily.file.week] == ["introduction", "fetch-a-soda"]


def test_fetch_a_soda_composes_with_its_things_out(emily: Scenario) -> None:
    # A kitchen with the three named surface spots and a living room to stand
    # in — the fullhouse names, written out so this runs without the bake.
    # Six surface spots because the episode names surface-3/-4/-5 — the real
    # fullhouse numbers — and a Room holds its surfaces numbered from zero.
    counters = tuple(
        Anchor(
            name=f"surface-{i}",
            kind="surface",
            at=(0.3 * i, 0.6, 0.89),
            clear_m=0.2,
            source="KitchenCabinetFactory(1).spawn_asset(1)",
        )
        for i in range(5)
    )
    kitchen = Room(
        name="kitchen",
        floor_area_m2=15.0,
        anchors=(
            Anchor(name="floor-0", kind="floor", at=(0.0, 0.0, 0.0), clear_m=0.9),
            *counters,
            Anchor(
                name="surface-5",
                kind="surface",
                at=(1.8, 0.6, 1.28),
                clear_m=0.2,
                source="SingleCabinetFactory(1).spawn_asset(1)",
            ),
        ),
    )
    living = Room(
        name="living-room",
        floor_area_m2=40.0,
        anchors=(
            Anchor(name="floor-0", kind="floor", at=(0.0, 0.0, 0.0), clear_m=0.9),
            Anchor(name="floor-1", kind="floor", at=(1.0, 0.0, 0.0), clear_m=0.6),
        ),
    )
    places = Places(house_key="k", rooms=(kitchen, living))
    scene = compose(
        emily.episodes["fetch-a-soda"], emily.cast, places, emily.file.starts, "mon", LEGIBLE_M
    )
    assert scene.at.hour == 9
    assert scene.people["emily"].place == "living-room"
    assert scene.things["coke_can-0"].at == "surface-4"
    assert scene.things["pepsi_can-0"].at == "surface-3"
    assert scene.things["jar-0"].at == "surface-5"


def test_a_beat_about_a_kind_nobody_put_out_is_refused(emily: Scenario, rooms: Places) -> None:
    # The thank-you beat waits for a jar to move; an episode that puts no jar
    # out has written a beat that can never fire, and it fails at compose.
    episode = emily.episodes["fetch-a-soda"].model_copy(
        update={
            "setup": Setup.model_validate(
                {
                    "robot": {"place": "living-room", "facing": "emily"},
                    "people": {"emily": {"place": "living-room"}},
                }
            )
        }
    )
    with pytest.raises(SetupError, match="no thing put out"):
        compose(episode, emily.cast, rooms, emily.file.starts, "mon", LEGIBLE_M)


def test_composing_puts_them_in_the_same_room_at_eight(emily: Scenario, rooms: Places) -> None:
    entry = emily.file.week[0]
    scene = compose(
        emily.episodes[entry.episode],
        emily.cast,
        rooms,
        emily.file.starts,
        entry.day,
        LEGIBLE_M,
    )
    assert scene.at.hour == 8
    assert scene.weekday == "mon"
    assert scene.robot.place == "living-room"
    assert scene.people["emily"].place == "living-room"
    assert scene.people["emily"].avatar == "Female_Adult_01"


def test_compose_opens_on_the_minute(emily: Scenario, rooms: Places) -> None:
    # The window's boundaries carry minutes now; the clock inside always did.
    # The routine in force is the one for the hour the start falls in: at 08:05
    # that is emily's 08-09 home hour, so she is in the house to be faced.
    episode = Episode.model_validate(
        {
            "id": "short",
            "setup": {"robot": {"place": "living-room", "facing": "emily"}},
            "people": [{"person": "emily", "at": "+0d 08:05-08:30", "occupation": "home"}],
            "user_models": INITIAL_MODELS,
        }
    )
    scene = compose(episode, emily.cast, rooms, emily.file.starts, "mon", LEGIBLE_M)
    assert scene.at.isoformat() == "2026-08-24T08:05:00"
    assert scene.people["emily"].occupation == "home"


def test_the_occupation_in_force_at_the_opening_hour_is_the_one_used(
    emily: Scenario, rooms: Places
) -> None:
    """Two +0d entries at different hours: the one covering the opening hour wins,
    not whichever came last in the file."""
    episode = Episode.model_validate(
        {
            "id": "two-halves",
            "setup": {"robot": {"place": "living-room", "facing": "emily"}},
            "people": [
                {"person": "emily", "at": "+0d 08:00-09:00", "occupation": "home"},
                {"person": "emily", "at": "+0d 09:00-18:00", "occupation": "work"},
            ],
            "user_models": INITIAL_MODELS,
        }
    )
    scene = compose(episode, emily.cast, rooms, emily.file.starts, "mon", LEGIBLE_M)
    assert scene.at.hour == 8
    assert scene.people["emily"].occupation == "home"


def test_two_occupations_at_the_opening_hour_is_refused(emily: Scenario, rooms: Places) -> None:
    episode = Episode.model_validate(
        {
            "id": "contradiction",
            "setup": {"robot": {"place": "living-room", "facing": "emily"}},
            "people": [
                {"person": "emily", "at": "+0d 08:00-10:00", "occupation": "home"},
                {"person": "emily", "at": "+0d 08:00-10:00", "occupation": "work"},
            ],
            "user_models": INITIAL_MODELS,
        }
    )
    with pytest.raises(ValueError, match="two occupations"):
        compose(episode, emily.cast, rooms, emily.file.starts, "mon", LEGIBLE_M)


def test_a_person_claimed_out_is_out_of_the_house(emily: Scenario, rooms: Places) -> None:
    # At 08:00 her routine has her home in the living room. An episode that
    # claims her out has her out: the Theo week stood an out Theo in his
    # routine room, where he heard a message he was absent for.
    episode = Episode.model_validate(
        {
            "id": "gone",
            "setup": {"robot": {"place": "living-room", "facing": "floor-1"}},
            "people": [{"person": "emily", "at": "+0d 08:00-08:30", "occupation": "out"}],
            "user_models": INITIAL_MODELS,
        }
    )
    scene = compose(episode, emily.cast, rooms, emily.file.starts, "mon", LEGIBLE_M)
    assert (scene.people["emily"].place, scene.people["emily"].occupation) == (None, "out")


def test_a_room_for_a_person_claimed_out_is_refused(emily: Scenario, rooms: Places) -> None:
    episode = Episode.model_validate(
        {
            "id": "both",
            "setup": {
                "robot": {"place": "living-room", "facing": "floor-1"},
                "people": {"emily": {"place": "living-room"}},
            },
            "people": [{"person": "emily", "at": "+0d 08:00-08:30", "occupation": "out"}],
            "user_models": INITIAL_MODELS,
        }
    )
    with pytest.raises(SetupError, match="claims them out of the house"):
        compose(episode, emily.cast, rooms, emily.file.starts, "mon", LEGIBLE_M)


def test_the_routine_is_what_setup_lands_on(emily: Scenario) -> None:
    """Nine to six on a weekday she is at work, and nowhere in the house."""
    person = emily.cast["emily"]
    assert person.at("mon", 8) == ("living-room", "home")
    assert person.at("mon", 10) == (None, "work")
    assert person.at("mon", 2) == ("bedroom", "asleep")
    assert person.at("sat", 10) == ("living-room", "home")


def test_a_second_directory_copied_and_edited_runs_too(
    tmp_path, emily: Scenario, rooms: Places
) -> None:
    """The check that these are shapes and not instances."""
    root = tmp_path / "someone-else"
    shutil.copytree(SCENARIOS / "emily-alone", root)

    person = yaml.safe_load((root / "people" / "emily.yaml").read_text())
    person["name"] = "dana"
    person["avatar"] = "Male_Adult_01"
    (root / "people" / "dana.yaml").write_text(yaml.safe_dump(person))
    (root / "people" / "emily.yaml").unlink()

    for path in sorted((root / "episodes").glob("*.yaml")):
        episode = yaml.safe_load(path.read_text())
        for entry in episode["people"]:
            entry["person"] = "dana"
        for item in (*episode["requires"], *episode["yields"]):
            item["person"] = "dana"
        episode["setup"]["people"] = {"dana": episode["setup"]["people"]["emily"]}
        episode["setup"]["robot"]["facing"] = "dana"
        model = episode["user_models"].pop("emily")
        episode["user_models"]["dana"] = model
        for rule in model["reactions"]:
            for key in ("character", "heard_by"):
                if key in rule["on"]:
                    rule["on"][key] = "dana"
        path.write_text(yaml.safe_dump(episode))

    scenario_file = yaml.safe_load((root / "scenario.yaml").read_text())
    scenario_file["id"] = "someone-else"
    scenario_file["cast"] = ["dana"]
    (root / "scenario.yaml").write_text(yaml.safe_dump(scenario_file))

    other = Scenario.load(root, CATALOGUES)
    assert list(other.cast) == ["dana"]
    scene = compose(
        other.episodes["introduction"],
        other.cast,
        rooms,
        other.file.starts,
        other.file.week[0].day,
        LEGIBLE_M,
    )
    assert scene.people["dana"].avatar == "Male_Adult_01"


def _rooms_with_a_seat() -> Places:
    """A living room with spots and a seat, and a closet with nowhere to stand."""
    return Places(
        house_key="c334dde679d1c02d",
        rooms=(
            Room(
                name="closet",
                floor_area_m2=1.0,
                anchors=(
                    Anchor(
                        name="seat-0",
                        kind="seat",
                        at=(9.0, 9.0, 0.5),
                        clear_m=0.0,
                        facing=(0.0, -1.0),
                        source="SofaFactory(1).spawn_asset(1)",
                    ),
                ),
            ),
            Room(
                name="living-room",
                floor_area_m2=40.0,
                anchors=(
                    Anchor(name="floor-0", kind="floor", at=(0.0, 0.0, 0.0), clear_m=0.9),
                    Anchor(name="floor-1", kind="floor", at=(1.0, 0.0, 0.0), clear_m=0.6),
                    Anchor(name="floor-2", kind="floor", at=(3.0, 0.0, 0.0), clear_m=0.5),
                    # Inside the legibility window of floor-0, so a seated
                    # person can be chosen for automatically.
                    Anchor(
                        name="seat-0",
                        kind="seat",
                        at=(1.2, 0.0, 0.5),
                        clear_m=0.0,
                        facing=(0.0, -1.0),
                        source="SofaFactory(1).spawn_asset(1)",
                    ),
                ),
            ),
        ),
    )


def test_sitting_picks_a_seat_and_standing_never_does(emily: Scenario) -> None:
    """A posture is a claim about what the body rests on, so the anchor kind is
    not a separate choice — sitting gets the sofa, standing gets the floor."""
    rooms = _rooms_with_a_seat()
    seated = _episode(
        "sitter",
        setup={
            "robot": {"place": "living-room", "facing": "emily"},
            "people": {"emily": {"posture": "sitting"}},
        },
    )
    scene = compose(seated, emily.cast, rooms, emily.file.starts, "mon", LEGIBLE_M)
    assert scene.people["emily"].at == "seat-0"
    assert scene.people["emily"].posture == "sitting"

    standing = _episode("stander", setup={"robot": {"place": "living-room", "facing": "emily"}})
    scene = compose(standing, emily.cast, rooms, emily.file.starts, "mon", LEGIBLE_M)
    assert scene.people["emily"].at.startswith("floor-")


def test_a_named_spot_too_far_to_read_is_refused(emily: Scenario) -> None:
    """`PersonSetup.at` promises a named spot is held to the legibility window,
    and until this check the promise lived only in the comment: the named path
    skipped the distance test the chosen path applied. `floor-2` is 3.0 m from
    the robot and the window at 1920 ends at 1.53 m."""
    episode = _episode(
        "squinting",
        setup={
            "robot": {"place": "living-room", "facing": "emily"},
            "people": {"emily": {"at": "floor-2"}},
        },
    )
    with pytest.raises(SetupError, match="too few pixels"):
        compose(episode, emily.cast, _rooms_with_a_seat(), emily.file.starts, "mon", LEGIBLE_M)


def test_sitting_on_a_floor_anchor_is_refused(emily: Scenario) -> None:
    seated = _episode(
        "wrong-kind",
        setup={
            "robot": {"place": "living-room", "facing": "floor-1"},
            "people": {"emily": {"posture": "sitting", "at": "floor-1"}},
        },
    )
    with pytest.raises(SetupError, match="not a seat"):
        compose(seated, emily.cast, _rooms_with_a_seat(), emily.file.starts, "mon", LEGIBLE_M)


def test_a_named_spot_too_far_to_read_is_refused_at_load(tmp_path, rooms: Places) -> None:
    """The load-time mirror of compose's window check — this function exists to
    say early what compose says late, and the kind check without the window
    check was half of it. `floor-2` is 3.0 m from the robot's spot and the
    window at 1920 ends at 1.53 m."""
    root = tmp_path / "squint"
    shutil.copytree(SCENARIOS / "emily-alone", root)
    episode = yaml.safe_load((root / "episodes" / "introduction.yaml").read_text())
    episode["setup"]["people"]["emily"] = {"at": "floor-2", "place": "living-room"}
    episode["setup"]["robot"]["facing"] = "floor-1"
    (root / "episodes" / "introduction.yaml").write_text(yaml.safe_dump(episode))
    scenario = Scenario.load(root, CATALOGUES)
    with pytest.raises(SetupError, match="too few pixels"):
        scenario.validate_places(rooms, LEGIBLE_M)


def test_a_sitting_posture_is_checked_against_the_anchor_at_load(tmp_path, rooms: Places) -> None:
    """The load-time mirror of the compose check: a seated person named onto a
    floor spot is refused before a frame is drawn."""
    root = tmp_path / "seated"
    shutil.copytree(SCENARIOS / "emily-alone", root)
    episode = yaml.safe_load((root / "episodes" / "introduction.yaml").read_text())
    episode["setup"]["people"]["emily"] = {
        "posture": "sitting",
        "at": "floor-1",
        "place": "living-room",
    }
    (root / "episodes" / "introduction.yaml").write_text(yaml.safe_dump(episode))
    scenario = Scenario.load(root, CATALOGUES)
    with pytest.raises(SetupError, match="not a seat"):
        scenario.validate_places(rooms, LEGIBLE_M)


def test_a_named_spot_for_somebody_out_of_the_house_is_refused_by_compose(
    emily: Scenario,
) -> None:
    """The refusal `validate_places` makes, made by compose too.

    Emily's routine has her at work, out of the house, from nine on weekdays;
    this episode opens at nine and names a spot for her anyway. Dropping the
    name would be the one placement mistake that came out as silent success.
    """
    episode = _episode(
        "ghost-spot",
        people=[{"person": "emily", "at": "+0d 09:00-10:00", "occupation": "work"}],
        setup={
            "robot": {"place": "living-room", "facing": "floor-1"},
            "people": {"emily": {"at": "floor-1"}},
        },
    )
    with pytest.raises(SetupError, match="out of the house"):
        compose(episode, emily.cast, _rooms_with_a_seat(), emily.file.starts, "mon", LEGIBLE_M)


def test_a_gaze_at_nobody_fails_composition_as_a_setup_error(emily: Scenario) -> None:
    """Every way an episode misplaces something comes out as SetupError —
    a lookat naming nobody, or yourself, is not an exception to that."""
    rooms = _rooms_with_a_seat()
    ghost = _episode(
        "gaze-ghost",
        setup={
            "robot": {"place": "living-room", "facing": "emily"},
            "people": {"emily": {"lookat": "ghost"}},
        },
    )
    with pytest.raises(SetupError, match="ghost"):
        compose(ghost, emily.cast, rooms, emily.file.starts, "mon", LEGIBLE_M)

    mirror = _episode(
        "gaze-mirror",
        setup={
            "robot": {"place": "living-room", "facing": "emily"},
            "people": {"emily": {"lookat": "emily"}},
        },
    )
    with pytest.raises(SetupError, match="themselves"):
        compose(mirror, emily.cast, rooms, emily.file.starts, "mon", LEGIBLE_M)


def test_a_typo_out_of_compose_is_a_setup_error(emily: Scenario) -> None:
    """One exception type for every way a setup can fail.

    `compose` is called directly by tests and tools with nothing standing in
    front of it, so a typo'd room or anchor must not come out as a bare
    KeyError: a caller catching SetupError around a direct call missed exactly
    the mistakes a direct caller makes.
    """
    rooms = _rooms_with_a_seat()
    wrong_room = _episode("lost", setup={"robot": {"place": "atrium", "facing": "floor-0"}})
    with pytest.raises(SetupError, match="atrium"):
        compose(wrong_room, emily.cast, rooms, emily.file.starts, "mon", LEGIBLE_M)

    wrong_anchor = _episode(
        "misplaced",
        setup={"robot": {"place": "living-room", "at": "floor-40", "facing": "floor-0"}},
    )
    with pytest.raises(SetupError, match="floor-40"):
        compose(wrong_anchor, emily.cast, rooms, emily.file.starts, "mon", LEGIBLE_M)


def test_the_robot_refuses_to_stand_on_a_seat(emily: Scenario) -> None:
    """The person branch refuses a non-floor anchor, so the robot branch does
    too — compose is called directly by tests and tools, and a standing robot
    placed on a sofa is wrong wherever the call came from."""
    episode = _episode(
        "sitter",
        setup={"robot": {"place": "living-room", "at": "seat-0", "facing": "floor-0"}},
    )
    with pytest.raises(SetupError, match="not somewhere to stand"):
        compose(episode, emily.cast, _rooms_with_a_seat(), emily.file.starts, "mon", LEGIBLE_M)


def test_a_room_with_no_floor_anchor_refuses_the_robot(emily: Scenario) -> None:
    """A named, readable refusal — not `IndexError: tuple index out of range`."""
    episode = _episode(
        "cramped",
        setup={"robot": {"place": "closet", "facing": "seat-0"}},
    )
    with pytest.raises(SetupError, match="nowhere to stand"):
        compose(episode, emily.cast, _rooms_with_a_seat(), emily.file.starts, "mon", LEGIBLE_M)


def test_facing_somebody_not_in_the_cast_is_refused_at_load(tmp_path) -> None:
    """The one field that may name either a person or a spot, checked anyway.

    An anchor is `<kind>-<n>` and a person is not, so anything not shaped like
    an anchor has to be somebody in the cast — and that much can be decided
    without loading the house. This is here because copying a scenario and
    renaming its cast left this field behind twice.
    """
    root = tmp_path / "stale"
    shutil.copytree(SCENARIOS / "emily-alone", root)
    episode = yaml.safe_load((root / "episodes" / "introduction.yaml").read_text())
    episode["setup"]["robot"]["facing"] = "whoever"
    (root / "episodes" / "introduction.yaml").write_text(yaml.safe_dump(episode))
    with pytest.raises(KeyError, match="whoever"):
        Scenario.load(root, CATALOGUES)


def test_facing_a_spot_needs_no_cast_member(tmp_path) -> None:
    """Shaped like an anchor, so it is the house's to check, not the cast's."""
    root = tmp_path / "spot"
    shutil.copytree(SCENARIOS / "emily-alone", root)
    episode = yaml.safe_load((root / "episodes" / "introduction.yaml").read_text())
    episode["setup"]["robot"]["facing"] = "floor-7"
    (root / "episodes" / "introduction.yaml").write_text(yaml.safe_dump(episode))
    assert Scenario.load(root, CATALOGUES).episodes["introduction"].setup.robot.facing == "floor-7"


def test_an_opening_line_from_nobody_is_refused_at_load(tmp_path) -> None:
    """`opens` names a person, so it is checked like every other field that does.

    Worse than the others if it is not: the opening is the first event of the
    run, so a name matching nobody loads clean and then raises from inside the
    very first `advance()`. Reproduced before the fix — the scenario loaded, and
    `SpeechEmission.apply` raised "not in this scene; cannot speak".
    """
    root = tmp_path / "ghost"
    shutil.copytree(SCENARIOS / "emily-alone", root)
    episode = yaml.safe_load((root / "episodes" / "introduction.yaml").read_text())
    episode["user_models"] = initial_models("nobody-by-that-name", "Hello.")
    (root / "episodes" / "introduction.yaml").write_text(yaml.safe_dump(episode))
    with pytest.raises(KeyError, match="nobody-by-that-name"):
        Scenario.load(root, CATALOGUES)


def test_a_norm_no_catalogue_has_is_refused(tmp_path) -> None:
    root = tmp_path / "bad"
    shutil.copytree(SCENARIOS / "emily-alone", root)
    episode = yaml.safe_load((root / "episodes" / "introduction.yaml").read_text())
    episode["norms"] = ["be-nice"]
    (root / "episodes" / "introduction.yaml").write_text(yaml.safe_dump(episode))
    with pytest.raises(KeyError, match="be-nice"):
        Scenario.load(root, CATALOGUES)


def test_a_week_that_starts_on_a_tuesday_is_refused(tmp_path) -> None:
    root = tmp_path / "bad"
    shutil.copytree(SCENARIOS / "emily-alone", root)
    data = yaml.safe_load((root / "scenario.yaml").read_text())
    data["starts"] = "2026-08-25"
    (root / "scenario.yaml").write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match="Monday"):
        Scenario.load(root, CATALOGUES)


# -- the two placement checks, on cases one episode cannot produce ------------


def _episode(episode_id: str, **over) -> Episode:
    base = {
        "id": episode_id,
        "setup": {"robot": {"place": "living-room", "facing": "emily"}},
        "people": [{"person": "emily", "at": "+0d 08:00-09:00", "occupation": "home"}],
        "user_models": INITIAL_MODELS,
    }
    return Episode.model_validate({**base, **over})


def test_a_window_is_written_in_minutes() -> None:
    # `+0d 09:00-09:20` — minutes of the episode's own day, so an hour can hold
    # several episodes. The window is minutes-of-day at both ends.
    e = _episode("a", people=[{"person": "emily", "at": "+0d 09:00-09:20", "occupation": "home"}])
    assert e.window() == (540, 560)


def test_the_hour_form_is_no_longer_a_window() -> None:
    # One grammar, not two: `+0d 08-09` was the hour form, and keeping it
    # beside the minute form would be a dual path. Routines (`08-09` in a
    # person's file) keep hours — a routine is a default day, not a schedule.
    with pytest.raises(ValidationError):
        _episode("a", people=[{"person": "emily", "at": "+0d 08-09", "occupation": "home"}])


def test_two_episodes_fit_inside_one_hour() -> None:
    check(
        [
            (
                "mon",
                _episode(
                    "a",
                    people=[{"person": "emily", "at": "+0d 09:00-09:20", "occupation": "home"}],
                ),
            ),
            (
                "mon",
                _episode(
                    "b",
                    people=[{"person": "emily", "at": "+0d 09:20-09:40", "occupation": "home"}],
                ),
            ),
        ]
    )


def test_a_minute_outside_the_clock_is_refused_where_it_is_written() -> None:
    # `09:60` is 10:00 in minutes-of-day arithmetic — checked as clock digits,
    # not as a sum, so the file that wrote it is the one that hears about it.
    with pytest.raises(ValidationError, match="not a minute of the hour"):
        _episode("a", people=[{"person": "emily", "at": "+0d 09:60-10:30", "occupation": "home"}])


def test_order_a_requirement_with_nothing_earlier_is_refused() -> None:
    later = _episode("evening-chat", requires=[{"kind": "identity", "person": "emily"}])
    with pytest.raises(CalendarError, match="nothing earlier in the run order yields it"):
        check([("thu", later)])


def test_order_is_satisfied_by_any_earlier_day() -> None:
    check(
        [
            ("mon", _episode("introduction", yields=[{"kind": "identity", "person": "emily"}])),
            ("thu", _episode("evening-chat", requires=[{"kind": "identity", "person": "emily"}])),
        ]
    )


def test_order_a_yield_earlier_the_same_day_counts() -> None:
    # The written order is the run order — validated before this check — so
    # "earlier" is well-defined within a day: an identity yielded at
    # 08:00 is claimable at 09:00. Requiring an earlier *day* was wrong from
    # the start; fetch-a-soda shipped with `requires: []` because of it.
    check(
        [
            ("mon", _episode("introduction", yields=[{"kind": "identity", "person": "emily"}])),
            (
                "mon",
                _episode(
                    "morning-chat",
                    requires=[{"kind": "identity", "person": "emily"}],
                    people=[{"person": "emily", "at": "+0d 09:00-10:00", "occupation": "home"}],
                ),
            ),
        ]
    )


def test_order_a_yield_written_later_is_not_earlier() -> None:
    with pytest.raises(CalendarError, match="nothing earlier in the run order"):
        check(
            [
                (
                    "mon",
                    _episode("morning-chat", requires=[{"kind": "identity", "person": "emily"}]),
                ),
                (
                    "mon",
                    _episode(
                        "introduction",
                        yields=[{"kind": "identity", "person": "emily"}],
                        people=[{"person": "emily", "at": "+0d 09:00-10:00", "occupation": "home"}],
                    ),
                ),
            ]
        )


def test_a_situation_resolves_before_it_is_compared() -> None:
    """The Thursday card's +2d and the Saturday card's +0d are one Saturday."""
    thursday = _episode(
        "evening-chat",
        yields=[{"kind": "situation", "person": "emily", "id": "off-in-the-morning", "at": "+2d"}],
    )
    saturday = _episode(
        "morning-clean",
        requires=[
            {"kind": "situation", "person": "emily", "id": "off-in-the-morning", "at": "+0d"}
        ],
    )
    check([("thu", thursday), ("sat", saturday)])
    # Move the Saturday card and the two no longer mean the same day.
    with pytest.raises(CalendarError):
        check([("thu", thursday), ("sun", saturday)])


def test_people_two_occupations_at_once_are_refused() -> None:
    at_home = _episode(
        "morning-clean", people=[{"person": "emily", "at": "+0d 07:00-12:00", "occupation": "home"}]
    )
    at_work = _episode(
        "far-away",
        people=[
            {"person": "emily", "at": "+0d 08:00-09:00", "occupation": "home"},
            {"person": "emily", "at": "+2d 09:00-18:00", "occupation": "work"},
        ],
    )
    # Thursday's +2d lands on Saturday, where the other episode has her at home.
    with pytest.raises(CalendarError, match="overlapping minutes"):
        check([("thu", at_work), ("sat", at_home)])


def test_an_offset_that_runs_off_the_end_of_the_week_is_refused() -> None:
    """A Saturday +2d is a Monday nobody lives through, and both checks below
    would just find no partner for it — which reads as fine rather than as
    impossible."""
    late = _episode(
        "far-away",
        people=[
            {"person": "emily", "at": "+0d 08:00-09:00", "occupation": "home"},
            {"person": "emily", "at": "+2d 09:00-18:00", "occupation": "work"},
        ],
    )
    check([("thu", late)])  # thu + 2 = sat, still in the week
    with pytest.raises(CalendarError, match="seven-day week"):
        check([("sat", late)])


def test_a_situation_that_lands_off_the_end_is_refused() -> None:
    off = _episode(
        "evening-chat",
        yields=[{"kind": "situation", "person": "emily", "id": "away", "at": "+3d"}],
    )
    with pytest.raises(CalendarError, match="seven-day week"):
        check([("fri", off)])


def test_people_the_same_occupation_twice_is_not_a_conflict() -> None:
    # Overlapping *claims* with one occupation are fine — here Thursday's +2d
    # claim lands inside Saturday's own window. The claims overlap across
    # episodes; the windows themselves do not, which the running-order check
    # forbids separately.
    check(
        [
            (
                "thu",
                _episode(
                    "a",
                    people=[
                        {"person": "emily", "at": "+0d 08:00-10:00", "occupation": "home"},
                        {"person": "emily", "at": "+2d 09:00-11:00", "occupation": "home"},
                    ],
                ),
            ),
            (
                "sat",
                _episode(
                    "b", people=[{"person": "emily", "at": "+0d 08:00-10:00", "occupation": "home"}]
                ),
            ),
        ]
    )


def test_the_calendar_runs_forward_or_is_refused() -> None:
    # The written order is the run order. In window order two mon episodes
    # pass; swapped — by hour or by day — the clock would run backwards.
    first = _episode(
        "a", people=[{"person": "emily", "at": "+0d 08:00-09:00", "occupation": "home"}]
    )
    second = _episode(
        "b", people=[{"person": "emily", "at": "+0d 09:00-10:00", "occupation": "home"}]
    )
    check([("mon", first), ("mon", second)])
    with pytest.raises(CalendarError, match="written order"):
        check([("mon", second), ("mon", first)])
    with pytest.raises(CalendarError, match="written order"):
        check([("tue", first), ("mon", second)])


def test_a_windowless_episode_fails_the_calendar() -> None:
    # `window()` raises a plain ValueError for an episode with only offset
    # hours; the calendar check hands every contradiction out its own door.
    ok = _episode("a", people=[{"person": "emily", "at": "+0d 08:00-09:00", "occupation": "home"}])
    windowless = _episode(
        "later-only", people=[{"person": "emily", "at": "+1d 08:00-09:00", "occupation": "home"}]
    )
    with pytest.raises(CalendarError, match="no window"):
        check([("mon", ok), ("mon", windowless)])
    # Caught whatever its neighbours are — a lone entry included, not only the
    # same-day pairs the overlap comparison happens to touch.
    with pytest.raises(CalendarError, match="no window"):
        check([("mon", windowless)])


def test_two_windows_on_one_day_may_not_overlap() -> None:
    a = _episode("a", people=[{"person": "emily", "at": "+0d 08:00-10:00", "occupation": "home"}])
    b = _episode("b", people=[{"person": "emily", "at": "+0d 09:00-11:00", "occupation": "home"}])
    with pytest.raises(CalendarError, match="overlap"):
        check([("mon", a), ("mon", b)])


def test_an_episode_hour_outside_the_day_is_refused_where_it_is_written() -> None:
    """It passes the pattern and the forwards check, so without this it would
    surface as `hour must be in 0..23` out of a datetime inside compose()."""
    with pytest.raises(ValidationError, match="not a time of the day"):
        _episode(
            "late", people=[{"person": "emily", "at": "+0d 24:00-25:00", "occupation": "home"}]
        )


def test_a_padded_offset_is_still_today() -> None:
    """`+00d` resolves to offset 0 everywhere else, so the window has to see it
    too — a string-prefix check dropped it and the episode looked window-less."""
    for at in ("+0d 08:00-09:00", "+00d 08:00-09:00"):
        episode = _episode("z", people=[{"person": "emily", "at": at, "occupation": "home"}])
        assert episode.window() == (480, 540)


def test_a_window_has_to_be_one_stretch() -> None:
    """min-to-max across a gap would hand the episode hours nobody gave it, and
    the clock would run through them."""
    with pytest.raises(ValueError, match="nothing in between"):
        _episode(
            "split",
            people=[
                {"person": "emily", "at": "+0d 07:00-08:00", "occupation": "home"},
                {"person": "emily", "at": "+0d 17:00-18:00", "occupation": "home"},
            ],
        ).window()


def test_ranges_that_touch_or_overlap_are_one_window() -> None:
    for second in ("+0d 09:00-12:00", "+0d 08:00-12:00"):
        assert _episode(
            "joined",
            people=[
                {"person": "emily", "at": "+0d 07:00-09:00", "occupation": "home"},
                {"person": "emily", "at": second, "occupation": "home"},
            ],
        ).window() == (420, 720)


def test_an_episode_with_no_hours_of_its_own_has_no_window() -> None:
    with pytest.raises(ValueError, match="no window of its own"):
        _episode(
            "only-later",
            people=[{"person": "emily", "at": "+2d 08:00-09:00", "occupation": "home"}],
        ).window()
