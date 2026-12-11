"""The generator pipeline behind the CLI: one path, seed in, scenario out.

The seed selects a hidden cast and, unless a house is named, a house from the
baked pool. The model writes the week block by block against the catalogue;
scenes carry grading contracts and user-model events; compilation writes
loadable episodes plus unexecuted GT references. Human review remains the
final stage outside this module.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from ludius import component
from ludius.component import CATALOGUES
from ludius.hours import WEEKDAYS
from ludius.house import HouseStore
from ludius.house.body import legible_within
from ludius.house.layout import digest, require_ready, snapshot
from ludius.house.spec import AnyHouseSpec
from ludius.house.store import BakedHouse
from ludius.scenarios import Scenario
from ludius.scenarios.model import Catalogue
from ludius.things.grips import load_grips

from ludius_gen.answers.trajectory import build_trajectory
from ludius_gen.assets import asset_inventory
from ludius_gen.check.validate import Report, validate_specs
from ludius_gen.emit.write import publish_scenario
from ludius_gen.key.housepool import select_house
from ludius_gen.key.roles import HouseView, view_house
from ludius_gen.key.world import World, build_world
from ludius_gen.llm import BACKEND_DEFAULT_MODEL, DEFAULT_BACKEND, AuthoringConfig
from ludius_gen.llm.chat import LLMClient
from ludius_gen.llm.structured import StructuredAuthor
from ludius_gen.runtime.authoring import prepare_runtime
from ludius_gen.schema import EpisodeSpec
from ludius_gen.week.calendar import validate_visitor_arrival
from ludius_gen.week.context_episodes import introduction
from ludius_gen.week.scenes import generate_scenes
from ludius_gen.week.schedule import schedule
from ludius_gen.week.story import plan_week

LEGIBLE_M = legible_within(1920)
POOL_VARIANT = "twobed-interaction-v2"


def stage_key(seed: int, house: AnyHouseSpec | None = None) -> World:
    """Personas, relationship, per-persona lifestyle, and the house scene.

    The key picks the house from the baked two-bedroom pool by seed (its
    layout, size and lighting come from the bake) unless one is named.
    Personas and lifestyle (preferences) live in the people files, never in the
    robot's prompt."""
    world = build_world(seed)
    world.house = house if house is not None else select_house(seed, variant=POOL_VARIANT)
    return world


def stage_answers(specs: list[EpisodeSpec]) -> list[EpisodeSpec]:
    """Set — and check — the ground truth of every episode against its block.

    The GT is the `GradingSpec` each scene carries: an action-state predicate
    (goal / forbidden / no-action) or a judge rubric, plus the user-model
    router where the case branches reactively. `write_scenario` serializes it
    into grading.json. Here each answer also receives a reference trajectory;
    compilation rebuilds it from the final wording and real setup."""
    for s in specs:
        if not s.scored:
            continue
        gr = s.grading
        has_action = gr.goal_predicate or gr.forbidden_predicate or gr.no_action_success
        has_judge = bool(gr.judge_pass)
        if not (has_action or has_judge):
            raise ValueError(f"{s.id}: no ground truth set for block {s.block}")
        gr.gt_trajectory = build_trajectory(s)
    return specs


def stage_validate(
    specs: list[EpisodeSpec], world: World, house: BakedHouse, out_dir: Path, *, author
) -> Report:
    """Design invariants, then the simulator's own gate.

    `validate_specs` checks the catalogue's rules (coverage, a grader per
    episode, counters, cues). Then the week is written and run through
    `Scenario.load` + `Scenario.validate`, the checks a run build makes, so
    nothing contradicts the house and every entry composes. A failure here is fixed in the week or the scenes and
    the pipeline is run again, not patched in place."""
    report = validate_specs(specs)
    if not report.ok:
        return report
    if world.fixed_layout:
        for filename, expected in world.fixed_layout["artifact_sha256"].items():
            if digest(house.blend.parent / filename) != expected:
                raise ValueError(f"House artifact changed after key generation: {filename}")
    content = prepare_runtime(
        out_dir.name,
        world,
        specs,
        house.places,
        house.doors,
        legible_m=LEGIBLE_M,
        author=author,
        floor_placements=house.floor_placements,
    )

    def validate(path):
        Scenario.load(path, CATALOGUES).validate(house, LEGIBLE_M)

    publish_scenario(out_dir, content, validate=validate)
    return report


def house_view(world: World, house: BakedHouse) -> HouseView:
    return view_house(
        house.places,
        {n: p.bedroom for n, p in world.residents.items() if not p.is_outsider},
        world.fixed_layout,
        world.asset_catalogue,
        devices=house.devices,
    )


def stage_week(
    world: World, view: HouseView, client: LLMClient, per_block: int, retries: int
) -> list[EpisodeSpec]:
    """The week: a story plan, then the scenes block by block, scheduled and reviewed.

    The model writes the scenes and states each episode's gradable target; the
    ground truth is built from that target in code (see
    `week/scene_normalize.py`). Constrained to the chosen house's rooms and
    the real vocabulary, and repaired on any block that does not check out,
    `retries` times; a block is held to visual-cue binding, the scheduler's
    demands and the independent reviewer. A week that does not validate or
    schedule is an error, not another attempt: the repair budget is per call
    (the plan, each block), where the errors are."""
    catalogue = Catalogue.load(CATALOGUES)
    # The plan has its own repair budget, like a block: a plan the validator
    # refuses goes back to the model with the refusal, `retries` times.
    feedback: list[str] = []
    for _ in range(retries + 1):
        try:
            world.story_plan = plan_week(client, world, view, per_block, feedback)
            break
        except ValueError as error:
            feedback.append(str(error))
    else:
        raise RuntimeError(f"no valid story plan after {retries + 1} attempts: {feedback}")
    world.story_review = {}
    specs = generate_scenes(
        client,
        world,
        view,
        list(catalogue.norms),
        list(catalogue.rules),
        per_block,
        retries,
    )
    report = validate_specs(specs)
    if not report.ok:
        raise ValueError("; ".join(report.errors))
    schedule(specs, world)
    if world.story_plan and {s.day for s in specs} != set(WEEKDAYS):
        raise ValueError("Scheduled story must contain episodes on all seven days")
    validate_visitor_arrival(specs, world)
    return specs


def generate(
    seed: int,
    name: str,
    out_root: Path | None = None,
    backend: str = DEFAULT_BACKEND,
    model: str | None = None,
    per_block: int = 5,
    retries: int = 2,
    authoring_config: AuthoringConfig | None = None,
    floor_assets: Path | None = None,
    *,
    house: AnyHouseSpec | None = None,
    records: Path | None = None,
    offline: bool = False,
) -> tuple[Path, Report]:
    """Run the stages and return (scenario dir, validation report).

    Requires the house baked on this machine: a scenario that cannot be placed
    is not written. `records` keeps every model call under that directory and
    answers repeats from it; `house` names the house instead of the pool."""
    if per_block < 1 or retries < 0:
        raise ValueError("generation requires per_block >= 1 and retries >= 0")
    model = model or BACKEND_DEFAULT_MODEL[backend]
    # `component.SCENARIOS` at call time, not a name bound at import: a test
    # that aims the resolver at a temporary root aims the emit with it.
    out_dir = (Path(out_root) if out_root else component.SCENARIOS) / name
    if out_dir.exists():
        raise FileExistsError(f"Scenario already exists: {out_dir}")
    with StructuredAuthor(
        cache_dir=out_dir.parent / f"{name}.authoring-cache", config=authoring_config
    ) as author:
        world = stage_key(seed, house)
        baked = (
            HouseStore().load(world.house, floor_assets=floor_assets)
            if floor_assets is not None
            else HouseStore().load(world.house)
        )
        world.fixed_layout = snapshot(baked)
        world.asset_catalogue = asset_inventory()
        if "entrance" not in baked.places.names():
            raise ValueError("House has no measured entrance; remeasure the bake")
        view = house_view(world, baked)
        # What the prompts saw of the house, and what the client was asked
        # with (the record digest covers backend and model, the attempts the
        # budgets): enough to replay the week without the bake or the network
        # (tests/seed0.py does).
        preparation = (
            Path(out_root) if out_root else component.SCENARIOS
        ) / f"{name}.preparation.json"
        preparation.parent.mkdir(parents=True, exist_ok=True)
        preparation.write_text(
            json.dumps(
                {
                    "seed": seed,
                    "backend": backend,
                    "model": model,
                    "per_block": per_block,
                    "retries": retries,
                    "house": world.house.model_dump(mode="json"),
                    "fixed_layout": world.fixed_layout,
                    "asset_catalogue": world.asset_catalogue,
                    "view": asdict(view),
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n"
        )
        if world.fixed_layout:
            require_ready(world.fixed_layout)
            load_grips()
        client = LLMClient(model=model, backend=backend, records=records, offline=offline)
        # The unboxing takes Monday's first free slot before the plan is written,
        # so the plan sees when the week starts.
        opening = introduction(world)
        specs = [opening, *stage_week(world, view, client, per_block, retries)]
        stage_answers(specs)
        report = stage_validate(specs, world, baked, out_dir, author=author)
        return out_dir, report
