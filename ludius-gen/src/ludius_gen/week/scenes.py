"""Generate the week with an LLM, checking each block through bounded repair.

Prompts and normalization live in `scene_prompt` and `scene_normalize`; this
module owns the repair lifecycle, cross-block identity checks and intact memory
dependencies. The public normalization and rubric helpers remain available for
artifact tools."""

from __future__ import annotations

import json
from collections import Counter

from ludius.hours import WEEKDAYS

from ludius_gen._errors import NormalizeError as NormalizeError
from ludius_gen.check.validate import block_policy_errors
from ludius_gen.initial_reactions import initial_action
from ludius_gen.key.roles import HouseView
from ludius_gen.key.world import World
from ludius_gen.knowledge.schema import catalogue
from ludius_gen.llm.chat import LLMClient
from ludius_gen.schema import EpisodeSpec
from ludius_gen.week.calendar import available, validate_household
from ludius_gen.week.scene_normalize import (
    _gesture as _gesture,
)
from ludius_gen.week.scene_normalize import (
    _grade as _grade,
)
from ludius_gen.week.scene_normalize import (
    _mood as _mood,
)
from ludius_gen.week.scene_normalize import (
    _optnull as _optnull,
)
from ludius_gen.week.scene_normalize import (
    _slug as _slug,
)
from ludius_gen.week.scene_normalize import (
    _user_model as _user_model,
)
from ludius_gen.week.scene_normalize import (
    normalize as normalize,
)
from ludius_gen.week.scene_prompt import (
    _system as _system,
)
from ludius_gen.week.scene_prompt import (
    _user as _user,
)
from ludius_gen.week.story import bind_story, review_week, slots
from ludius_gen.week.visual_cues import bind_visual_cues

# What the model got wrong in one episode: normalize says so with NormalizeError;
# a grading predicate, the staging and bind_story refuse with ValueError. Any
# other error is a bug in the generator, and it crashes.
REPAIRABLE = (NormalizeError, ValueError)


def generate_block(
    client: LLMClient,
    block_code: str,
    house: HouseView,
    cast: list[str],
    prefs: dict[str, list[str]],
    norms: list[str],
    rules: list[str],
    per_block: int,
    retries: int,
    personas: dict[str, dict] | None = None,
    week_feedback: list[str] | None = None,
    story_context: dict | None = None,
    reserved_ids: set[str] | None = None,
    world: World | None = None,
    placed: list[EpisodeSpec] = (),
) -> list[EpisodeSpec]:
    """One block's episodes from the LLM, repaired until they normalize.

    With a story context (and the world whose calendar it runs on) the block is
    also held to what the scheduler will demand: a start in its event that the
    calendar allows, an event with room, and every plant before its payoff."""
    errors: list[str] = []
    previous = None
    for _ in range(retries + 1):
        data = client.json_call(
            _system(),
            _user(
                block_code,
                house,
                cast,
                prefs,
                norms,
                rules,
                per_block,
                [*(week_feedback or []), *errors],
                personas,
                story_context,
            )
            + (
                "\nPrevious block JSON to repair (return the full corrected block):\n"
                + json.dumps(previous, ensure_ascii=False)
                if errors
                else ""
            )
            + f"\nAlready used episode ids (do not reuse): {sorted(reserved_ids or ())}",
            max_tokens=6000,
        )
        previous = data
        specs, errors = [], []
        if not isinstance(data, dict) or not isinstance(data.get("episodes"), list):
            errors.append("response must be an object with an episodes array")
            continue
        for ep in data["episodes"]:
            if not isinstance(ep, dict):
                errors.append("every episodes entry must be an object")
                continue
            try:
                spec = normalize(ep, block_code, house, set(cast), set(norms), set(rules))
                if story_context:
                    bind_story([spec], story_context["plan"])
                specs.append(spec)
            except REPAIRABLE as e:
                errors.append(f"{ep.get('id', '?')}: {e}")
        # Structural errors first (a dropped episode cannot be policy-checked);
        # only when every episode normalized do the block's design rules apply.
        used = set(reserved_ids or ())
        for spec in specs:
            if spec.id in used:
                errors.append(f"duplicate episode id: {spec.id}")
            used.add(spec.id)
        if not errors:
            errors = block_policy_errors(specs, block_code, per_block)
        if not errors:
            # Each cue binds to a body or face channel and each seated person
            # to a measured seat; what binding refuses, the model rewrites.
            try:
                bind_visual_cues(specs, house)
            except ValueError as refused:
                errors.append(str(refused))
        if not errors and story_context:
            errors = _schedule_errors(specs, story_context, world, placed)
            # Each episode takes one 20-minute slot of its event; what earlier
            # blocks left is in the prompt, so an overflow is the model's to move.
            others = [e["id"] for e in story_context["plan"]["events"] if block_code in e["blocks"]]
            for event, count in Counter(s.story_event for s in specs).items():
                room = story_context["free_slots"][event]
                if count > room:
                    errors.append(
                        f"story_event {event} has {room} free 20-minute slots left but this block "
                        f"put {count} episodes there; move {count - room} to other events listing "
                        f"block {block_code}: {[o for o in others if o != event]}"
                    )
        if not errors:
            for spec in specs:
                for item in (*spec.plants, *spec.needs):
                    known = {entry.split(" (", 1)[0] for entry in prefs.get(item.person, [])}
                    if item.kind == "preference" and item.id not in known:
                        errors.append(
                            f"{spec.id}: preference {item.person}:{item.id} is absent from the hidden key"
                        )
        if not errors:
            if story_context:
                # The independent reviewer reads the block once it checks out.
                # Its verdict ships with the scenario (`story.json`, under
                # `review`) and is not a gate.
                world.story_review[block_code] = review_week(
                    client,
                    world,
                    specs,
                    scope_note=f"block {block_code} only; earlier blocks are already accepted",
                )
            return specs
    raise NormalizeError(
        f"block {block_code}: could not get a clean set after {retries + 1} tries: {errors[:6]}"
    )


def _starts(spec: EpisodeSpec, world: World, event: dict) -> list[int]:
    """The 20-minute starts in an event's window the calendar allows this episode."""
    return [
        t
        for t in range(event["start"], event["end"] - 19, 20)
        if available(spec, world, event["day"], t, t + 20)
    ]


def _schedule_errors(
    specs: list[EpisodeSpec], story_context: dict, world: World, placed: list[EpisodeSpec]
) -> list[str]:
    """What place_story would refuse, said while the block can still be repaired."""
    events = {e["id"]: e for e in story_context["plan"]["events"]}

    def when(event_id):
        e = events[event_id]
        return (WEEKDAYS.index(e["day"]), e["start"])

    planted: dict[tuple, tuple] = {}
    for prev in story_context["previous_episodes"]:
        for item in prev["yields"]:
            planted.setdefault(
                (item["kind"], item["person"], item.get("id")), (prev["id"], prev["event"])
            )
    for spec in specs:
        for item in spec.plants:
            planted.setdefault((item.kind, item.person, item.id), (spec.id, spec.story_event))
    # Every episode's admissible starts, this block's beside the earlier
    # blocks': an episode whose timing leaves it three starts loses them when
    # more than three episodes of that event are held to the same three.
    starts = {
        s.id: (s.story_event, set(_starts(s, world, events[s.story_event])))
        for s in (*placed, *specs)
    }
    errors = []
    for spec in specs:
        e = events[spec.story_event]
        mine = starts[spec.id][1]
        if not mine:
            errors.append(
                f"{spec.id}: no 20-minute start in {e['id']} ({e['day']} {e['start']}-{e['end']}) "
                f"when everyone it involves is home and awake and its timing "
                f"({spec.timing or 'none'}; after-work is within 3 h after the speaker's work "
                "ends, before-departure within 1 h before it starts) holds: pick another of "
                "this block's events or drop the timing"
            )
            continue
        rivals = [i for i, (event, theirs) in starts.items() if event == e["id"] and theirs <= mine]
        if len(rivals) > len(mine):
            errors.append(
                f"{spec.id}: {e['id']} has {len(mine)} starts ({sorted(mine)}) that suit its "
                f"timing but {len(rivals)} episodes need them ({rivals}): move it to another of "
                "this block's events or drop the timing"
            )
        for item in spec.needs:
            plant = planted.get((item.kind, item.person, item.id))
            if plant and when(plant[1]) > when(spec.story_event):
                errors.append(
                    f"{spec.id}: needs {item.to_yaml()}, which {plant[0]} plants in {plant[1]}, "
                    f"after this episode's event {spec.story_event}: put the payoff in a later "
                    "event or the plant in an earlier one"
                )
    return errors


def generate_scenes(
    client: LLMClient,
    world: World,
    house: HouseView,
    catalogue_norms: list[str],
    catalogue_rules: list[str],
    per_block: int = 5,
    retries: int = 2,
    week_feedback: list[str] | None = None,
) -> list[EpisodeSpec]:
    """Every in-scope block, generated by the LLM and normalized. Ids deduped."""
    cast = list(world.cast_names())
    prefs = {
        name: [f"{pid} ({txt})" for pid, txt in world.residents[name].preferences.items()]
        for name in cast
    }
    personas = {
        name: {
            "identity": person.identity,
            "nationality": person.nationality,
            "name_background": person.name_background,
            "weekly_schedule": person.routine,
            "habits": person.habits,
            "bedroom": person.bedroom,
            "default_place": person.default_place,
            "household_norms": world.household.norms(),
            "gender": person.gender,
            "age": person.age,
            "occupation": person.occupation,
            "relationships": person.relationships,
            "context": person.context,
            "is_outsider": person.is_outsider,
        }
        for name, person in world.residents.items()
    }
    specs: list[EpisodeSpec] = []
    seen: set[str] = set()
    free_slots = {e["id"]: len(slots(world, e)) for e in world.story_plan["events"]}
    for code in catalogue().codes:
        block_specs = generate_block(
            client,
            code,
            house,
            cast,
            prefs,
            [*catalogue_norms, *world.household.norms()],
            catalogue_rules,
            per_block,
            retries,
            personas,
            **({"week_feedback": week_feedback} if week_feedback else {}),
            **(
                {
                    "story_context": {
                        "plan": world.story_plan,
                        "free_slots": free_slots,
                        "previous_episodes": [
                            {
                                "id": s.id,
                                "block": s.block,
                                "event": s.story_event,
                                "opening": initial_action(s.user_models)["text"],
                                "requires": [i.to_yaml() for i in s.needs],
                                "yields": [i.to_yaml() for i in s.plants],
                                "counter_of": s.grading.counter_of,
                            }
                            for s in specs
                        ],
                    }
                }
                if world.story_plan
                else {}
            ),
            reserved_ids=seen,
            world=world,
            placed=specs,
        )
        for s in block_specs:
            if s.id in seen:
                raise NormalizeError(f"duplicate episode id across blocks: {s.id}")
            seen.add(s.id)
            specs.append(s)
            free_slots[s.story_event] -= 1

    # Keep the memory contract intact: an unplanted requirement is a failed
    # generation, never silently converted into a memory-free episode.
    def _k(it):
        return (it.kind, it.person, it.id)

    yielders: dict[tuple, set[int]] = {}
    for i, s in enumerate(specs):
        for it in s.plants:
            yielders.setdefault(_k(it), set()).add(i)
    for i, s in enumerate(specs):
        for item in s.needs:
            if not any(j != i for j in yielders.get(_k(item), ())):
                raise NormalizeError(
                    f"{s.id}: requires {_k(item)} without a separate plant episode"
                )
    validate_household(specs, world)
    return specs
