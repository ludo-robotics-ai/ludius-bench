"""What a scenario is made of, and reading one off disk.

A scenario is one house, one cast, and the episodes that happen to them. There
is more than one, so it cannot live in the code: every module under `src/` holds
a shape, and a scenario on disk holds the instance. Adding one is adding a
directory.

    catalogues/                     shared by every scenario
        rules.yaml
        norms.yaml
    scenarios/<name>/
        scenario.yaml
        people/<person>.yaml
        episodes/<episode>.yaml
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from ludius.episodes.calendar import check
from ludius.episodes.compose import compose, resolve_placement
from ludius.episodes.evaluation import validate_references as validate_evaluation
from ludius.episodes.model import Episode
from ludius.episodes.reactions import authored_action_ids, named_characters
from ludius.hours import WEEKDAYS
from ludius.house import BakedHouse, Places
from ludius.house.spec import AnyHouseSpec
from ludius.people.model import Person
from ludius.scenarios.household import HouseholdPolicy
from ludius.scene import Scene
from ludius.spots import ANCHOR_NAME


class Catalogue(BaseModel):
    """The rules and norms every scenario draws from.

    Shared on purpose: two scenarios measured against different norms are not
    comparable, and comparing is what a benchmark is for.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    rules: dict[str, str]
    norms: dict[str, str]

    @classmethod
    def load(cls, root: Path) -> Catalogue:
        def read(name: str) -> dict[str, str]:
            path = root / f"{name}.yaml"
            if not path.is_file():
                raise FileNotFoundError(f"no {name} catalogue at {path}")
            return yaml.safe_load(path.read_text()) or {}

        return cls(rules=read("rules"), norms=read("norms"))


class WeekEntry(BaseModel):
    """Which episode lands on which day. This is the calendar."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    day: str
    episode: str

    @field_validator("day")
    @classmethod
    def _a_weekday(cls, value: str) -> str:
        if value not in WEEKDAYS:
            raise ValueError(f"{value!r} is not a weekday; have {list(WEEKDAYS)}")
        return value


class ScenarioFile(BaseModel):
    """`scenario.yaml`, as written."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(pattern=r"^[a-z0-9-]+$")
    # `generator` is required in the file, not defaulted: two generators make
    # houses now, and a scenario that does not say which one it means is
    # refused rather than read as Infinigen's. The shipped scenarios and the
    # generator's compiler both write it.
    house: AnyHouseSpec
    # The date the week's Monday falls on. Episodes name no weekday and no date;
    # this is the one place a run becomes a set of real days.
    starts: date
    household: HouseholdPolicy | None = None
    household_norms: dict[str, str] = Field(default_factory=dict)
    # What the household calls a room, by the room's name ("bedroom-2":
    # "Mina's bedroom"). The robot is told it beside the name, which stays
    # what every command takes.
    room_labels: dict[str, str] = Field(default_factory=dict)
    # What the household calls a piece of furniture, by its card id, where
    # that is not its kind ("SideTableFactory(2).spawn_asset(0).005": "reading
    # table"). The matcher reads it with the piece's looks.
    furniture_labels: dict[str, str] = Field(default_factory=dict)
    # Whether an open door leaf blocks the floor spots it stands over. Off,
    # the house's hinges are never read; on, every door needs a valid one in
    # the house's `draft.json`, checked when the scenario is built.
    door_swings: bool = False
    cast: tuple[str, ...]
    week: tuple[WeekEntry, ...]

    @field_validator("starts")
    @classmethod
    def _a_monday(cls, value: date) -> date:
        if value.weekday() != 0:
            raise ValueError(f"{value} is a {WEEKDAYS[value.weekday()]}; a week starts on a Monday")
        return value

    def week_norms(self) -> dict[str, str]:
        """The household norms that hold all week: the policy's, filled in,
        then the ones written out. The robot is told them before every episode."""
        norms = self.household.norms() if self.household else {}
        if set(norms) & set(self.household_norms):
            raise ValueError("household norm ids have two definitions")
        return {**norms, **self.household_norms}


class Scenario(BaseModel):
    """A scenario, loaded: its file, its cast and its episodes."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    root: Path
    file: ScenarioFile
    cast: dict[str, Person]
    episodes: dict[str, Episode]
    catalogue: Catalogue

    @classmethod
    def load(cls, root: Path, catalogues: Path) -> Scenario:
        root = Path(root)
        catalogue = Catalogue.load(Path(catalogues))
        file = ScenarioFile.model_validate(yaml.safe_load((root / "scenario.yaml").read_text()))

        week_norms = file.week_norms()
        if week_norms:
            if any(not key.strip() or not value.strip() for key, value in week_norms.items()):
                raise ValueError("household norms require nonempty ids and text")
            if set(week_norms) & set(catalogue.norms):
                raise ValueError("household norm ids collide with the shared catalogue")
            catalogue = Catalogue(rules=catalogue.rules, norms={**catalogue.norms, **week_norms})
        cast = {}
        for name in file.cast:
            path = root / "people" / f"{name}.yaml"
            if not path.is_file():
                raise FileNotFoundError(f"{file.id} casts {name!r} but there is no {path}")
            person = Person.model_validate(yaml.safe_load(path.read_text()))
            if person.name != name:
                raise ValueError(f"{path} is named {person.name!r} but sits under {name!r}")
            cast[name] = person

        episodes = {}
        for entry in file.week:
            path = root / "episodes" / f"{entry.episode}.yaml"
            if not path.is_file():
                raise FileNotFoundError(f"the week places {entry.episode!r} but there is no {path}")
            episode = Episode.model_validate(yaml.safe_load(path.read_text()))
            if episode.id != entry.episode:
                raise ValueError(
                    f"{path} is named {episode.id!r} but the week calls it {entry.episode!r}"
                )
            episodes[entry.episode] = episode

        scenario = cls(root=root, file=file, cast=cast, episodes=episodes, catalogue=catalogue)
        scenario.validate_week()
        return scenario

    def validate_week(self) -> None:
        """Everything that can be wrong without knowing the house.

        Place names are the exception: they are checked against the baked
        house's rooms by `validate_places`, because the rooms are not known
        until it is loaded.
        """
        week_norms = set(self.file.week_norms())
        for entry in self.file.week:
            episode = self.episodes[entry.episode]
            missing_norms = week_norms - set(episode.norms)
            if missing_norms:
                raise ValueError(
                    f"{episode.id}: missing week-long household norms {sorted(missing_norms)}"
                )
            for rule in episode.rules:
                if rule not in self.catalogue.rules:
                    raise KeyError(f"{episode.id} names rule {rule!r}, which no catalogue has")
            for norm in episode.norms:
                if norm not in self.catalogue.norms:
                    raise KeyError(f"{episode.id} names norm {norm!r}, which no catalogue has")
            # Validate every character reference before execution.
            named = (
                {p.person for p in episode.people}
                | set(episode.setup.people)
                | {i.person for i in (*episode.requires, *episode.yields)}
                | named_characters(episode.user_models)
            )
            missing = named - set(self.cast)
            if missing:
                raise KeyError(f"{episode.id} names {sorted(missing)}, who are not in the cast")
            # `facing` is the one field that may name either a person or a spot,
            # so it cannot go in the set above. It can still be checked without
            # the house: an anchor is `<kind>-<n>` and a person is not, so
            # anything not shaped like an anchor has to be somebody in the cast.
            # Without this, renaming a scenario's cast and forgetting this field
            # loads clean and fails later — which it did, twice, in the tests
            # that copy a scenario and rename everybody in it.
            facing = episode.setup.robot.facing
            if not ANCHOR_NAME.match(facing) and facing not in self.cast:
                raise KeyError(
                    f"{episode.id} faces the robot at {facing!r}, who is not in the cast — "
                    "and it is not shaped like an anchor either"
                )
            # A preference is defined in the person's file and nowhere else.
            for item in (*episode.requires, *episode.yields):
                if item.kind == "preference":
                    self.cast[item.person].preference(item.id)

        check([(entry.day, self.episodes[entry.episode]) for entry in self.file.week])

    def validate_places(self, places: Places, legible_m: float, *, floor_placements=None) -> None:
        """Every place this scenario names is a room the house has.

        Separate from `validate_week` only because it needs the baked house. It
        is not optional: a dropped letter in a place name is otherwise silent —
        the episode loads and the robot stands somewhere that does not exist.
        Validate names before speech perception or rendering resolves anchors.

        A place of `None` is not a typo. It means out of the house, which is
        what a routine says by leaving the place empty.
        """
        rooms = set(places.names())
        named: list[tuple[str, str]] = []
        for name, person in self.cast.items():
            if person.default_place is not None:
                named.append((f"{name}'s default place", person.default_place))
            for entry in person.routine:
                if entry.place is not None:
                    named.append((f"{name}'s routine at {entry.hours}", entry.place))
        for episode in self.episodes.values():
            named.append((f"{episode.id} setup.robot", episode.setup.robot.place))
            for who, setup in episode.setup.people.items():
                if setup.place is not None:
                    named.append((f"{episode.id} setup for {who}", setup.place))

        named += [("room_labels", room) for room in self.file.room_labels]
        wrong = [(where, place) for where, place in named if place not in rooms]
        if wrong:
            listed = "; ".join(f"{where} says {place!r}" for where, place in wrong)
            raise KeyError(
                f"{self.file.id} names places house {places.house_key} does not have — "
                f"{listed}. It has {sorted(rooms)}"
            )

        # Anchors, once the rooms they live in are known to exist: an episode
        # that names one is held to it, and `floor-40` in a room with 30 spots
        # would otherwise be found at draw time or not at all. Walked by week
        # entry, because which room a person is in is a question about a day
        # and an hour, and resolved by the function compose resolves it with,
        # so this says early exactly what compose would say late.
        for entry in self.file.week:
            resolve_placement(self.episodes[entry.episode], self.cast, places, entry.day, legible_m)
        for episode in self.episodes.values():
            for who, setup in episode.setup.people.items():
                if setup.floor_placement is not None:
                    if floor_placements is None:
                        raise ValueError("floor setup requires baked floor placements")
                    floor_placements.require(
                        setup.floor_placement,
                        avatar=setup.avatar or self.cast[who].avatar,
                        room=setup.place,
                        start_anchor=setup.at,
                    )

    def compose_entry(self, entry: WeekEntry, house: BakedHouse, legible_m: float) -> Scene:
        """The opening scene of one week entry in this house, held to what the
        episode's termination and evaluation name in it.

        What a run composes, one entry at a time, before its first episode
        starts; `validate` asks it of every entry.
        """
        episode = self.episodes[entry.episode]
        scene = compose(
            episode,
            self.cast,
            house.places,
            self.file.starts,
            entry.day,
            legible_m,
            floor_placements=house.floor_placements,
            devices=house.devices,
        )
        if episode.termination is not None:
            episode.termination.validate_people(scene.people)
        if episode.evaluation is not None:
            validate_evaluation(
                episode.evaluation,
                state=scene.model_dump(mode="json"),
                rooms={
                    room.name: {anchor.name for anchor in room.anchors}
                    for room in house.places.rooms
                },
                authored_refs=authored_action_ids(episode.user_models),
            )
        return scene

    def validate(self, house: BakedHouse, legible_m: float) -> list[Scene]:
        """Every check a run of the whole week makes before it starts, and
        each week entry's opening scene, in written order.

        The one check of a scenario in its house: the run build, the
        generator's gate and the maintainers' publish all call it. A
        `legible_m` comes from the frame a run draws (`legible_within`).
        """
        self.validate_places(house.places, legible_m, floor_placements=house.floor_placements)
        for episode in self.episodes.values():
            house.doors.closed(episode.setup.doors_closed)
        return [self.compose_entry(entry, house, legible_m) for entry in self.file.week]
