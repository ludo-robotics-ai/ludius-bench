"""Putting one together: a scenario name in, a `Benchmark` out.

A run without a renderer is the normal thing for a test:
observations still hand out a view URL, and only fetching one needs Blender.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ludius import chat, component
from ludius.capabilities.api import Benchmark
from ludius.episodes.reactions import action_groups
from ludius.history import record
from ludius.house import BakedHouse, HouseStore, Objects, legible_within, load_door_swings
from ludius.scenarios import Scenario
from ludius.simulator.matcher import HOUSEHOLD_NAME
from ludius.simulator.people_prompts import HUMAN_MODEL
from ludius.simulator.render.config import RenderConfig
from ludius.simulator.world import World
from ludius.things import ThingKind, load_thing_kinds
from ludius.things.looks import KindLook, load_kind_looks


def parse_human_model(name: str) -> str:
    """A model a run may name to play the people (`human_model`): one the
    world knows how to ask (`chat.shaped_model`). An argparse `type`: the
    refusal is an ArgumentTypeError, the one error argparse prints as written.
    The matcher's model is not a choice."""
    try:
        return chat.shaped_model(name)
    except ValueError as refused:
        raise argparse.ArgumentTypeError(str(refused)) from refused


def _scenario_dir(name: str) -> Path:
    """A scenario is a name under the one root, `scenarios/<name>`: shipped
    ones tracked, generated and fetched ones untracked, all read the same way.
    A name the generator would reuse is refused by its emit, which never
    writes over a directory that exists.

    The refusal is a `LookupError` — `str()` prints it as written, where
    `KeyError` would repr-wrap the message — a load-time operator error whose
    remedy is in the message.
    """
    found = component.SCENARIOS / name
    if found.is_dir():
        return found
    raise LookupError(f"no scenario named {name!r} in {component.SCENARIOS}")


def scenario_dirs() -> dict[str, Path]:
    """Every scenario the resolver can be asked for, by name.

    Lives beside `_scenario_dir` so a tool that lists what can run walks the
    same root the resolver reads, and skips the same dot-named staging dirs
    the generator's emit leaves behind.
    """
    return {
        child.name: child
        for child in sorted(component.SCENARIOS.iterdir())
        if not child.name.startswith(".") and (child / "scenario.yaml").is_file()
    }


def load_house(scenario: Scenario, asset_root: Path = component.ASSETS) -> BakedHouse:
    """The scenario's house as a run reads it: with its floor placements, held
    to the avatars they were measured with, when an episode puts someone on
    the floor."""
    needs_floor = any(
        setup.floor_placement is not None
        for episode in scenario.episodes.values()
        for setup in episode.setup.people.values()
    ) or any(
        action.kind == "fall"
        for episode in scenario.episodes.values()
        for model in episode.user_models.values()
        for rule in model.reactions
        for group in action_groups(rule.response)
        for action in group.actions
    )
    store = HouseStore()
    if needs_floor:
        return store.load(scenario.file.house, floor_assets=asset_root)
    return store.load(scenario.file.house)


def validate_scenario(
    scenario: Scenario, config: RenderConfig | None = None, asset_root: Path = component.ASSETS
) -> None:
    """Hold a scenario to `Scenario.validate`, in its house as a run loads it
    and at the frame a run draws (`RenderConfig`'s width unless `config` names
    another)."""
    width = (config or RenderConfig()).width
    scenario.validate(load_house(scenario, asset_root), legible_within(width))


def load_scenario(name: str) -> Scenario:
    """The files of one scenario, resolved and read — no run assembled.

    For readers of the week's structure; the same resolution and the same
    `LookupError`s as `build`, without a caller assembling catalogue paths.
    """
    return Scenario.load(_scenario_dir(name), component.CATALOGUES)


def named(objects: Objects, labels: dict[str, str]) -> Objects:
    """The house's cards with what the household calls each piece `labels`
    names (by card id, the scenario's `furniture_labels`) put before its looks,
    which is what the matcher reads: a side table the household calls the
    reading table is found by that name. Kept out of the house's own code,
    whose digest says which code measured a baked house."""
    for id_ in labels:
        if objects.card(id_).looks is None:
            raise ValueError(f"{id_} has no looks to name; bake the house's looks first")
    return objects.model_copy(
        update={
            "cards": tuple(
                c.model_copy(update={"looks": f"{HOUSEHOLD_NAME.format(labels[c.id])} {c.looks}"})
                if c.id in labels
                else c
                for c in objects.cards
            )
        }
    )


def door_swings(enabled: bool, house, house_dir: Path) -> dict[str, tuple[str, ...]]:
    """The scenario's `door_swings`: off, no leaf blocks a spot and the hinges
    are never read; on, every leaf's hinge is read now, before any episode."""
    return load_door_swings(house_dir, house.doors, house.places) if enabled else {}


def kinds_put_out(scenario: Scenario) -> frozenset[str]:
    """Every thing kind the scenario's episodes put out."""
    return frozenset(
        wanted.kind for episode in scenario.episodes.values() for wanted in episode.setup.things
    )


def grasp_vocabularies(kinds: frozenset[str]) -> tuple[dict[str, ThingKind], dict[str, KindLook]]:
    """The sizes and looks of the kinds a scenario puts out, off the grasp publish.

    A scenario that puts out no thing reads neither grasp file and gets empty
    vocabularies. One that does reads both and needs every kind it uses in
    each, so a missing publish stops the boot instead of an episode.
    """
    if not kinds:
        return {}, {}
    thing_kinds = load_thing_kinds()
    kind_looks = load_kind_looks(component.scratch_root() / "grasp" / "thing_looks.json").kinds
    for vocabulary, published in (("sizes", thing_kinds), ("looks", kind_looks)):
        if missing := sorted(kinds - published.keys()):
            raise ValueError(f"the grasp publish has no {vocabulary} for {missing}")
    return thing_kinds, kind_looks


def _world(
    house,
    house_dir: Path,
    run_dir: Path,
    matcher_post,
    labels: dict[str, str],
    rooms: dict[str, str],
    swings: bool,
    kinds: frozenset[str],
) -> World:
    """What the walks plan against, off this house's bake and the grasp publish."""
    thing_kinds, kind_looks = grasp_vocabularies(kinds)
    return World(
        places=house.places,
        floor_placements=house.floor_placements,
        doors=house.doors,
        door_swings=door_swings(swings, house, house_dir),
        nav=house.nav,
        objects=named(house.objects, labels),
        thing_kinds=thing_kinds,
        kind_looks=kind_looks,
        room_names=rooms,
        resolutions_path=Path(run_dir) / "resolutions.json",
        post=matcher_post,
    )


def build(
    scenario_name: str,
    run_dir: Path,
    config: RenderConfig | None = None,
    with_renderer: bool = True,
    asset_root: Path = component.ASSETS,
    first_episode: str | None = None,
    last_episode: str | None = None,
    with_history: bool = False,
    human_post=chat.post,
    human_model: str = HUMAN_MODEL,
    matcher_post=chat.post,
) -> Benchmark:
    config = config or RenderConfig()
    scenario = load_scenario(scenario_name)
    house = load_house(scenario, asset_root)
    world = _world(
        house,
        HouseStore().dir_for(scenario.file.house),
        Path(run_dir),
        matcher_post,
        scenario.file.furniture_labels,
        scenario.file.room_labels,
        scenario.file.door_swings,
        kinds_put_out(scenario),
    )

    # Handed to the Benchmark at construction, so the identity its log opens
    # with says the run hands over the earlier scenes.
    history = record(scenario) if with_history else None

    renderer = None
    if with_renderer:
        # Imported here and not at module top: `bpy` opens a Blender session on
        # import, and a run that never draws should never pay for one.
        from ludius.simulator.render.equirect import Renderer

        renderer = Renderer(house, config, asset_root)

    return Benchmark(
        scenario,
        house,
        config,
        Path(run_dir),
        world,
        renderer=renderer,
        first_episode=first_episode,
        last_episode=last_episode,
        human_post=human_post,
        human_model=human_model,
        history=history,
    )
