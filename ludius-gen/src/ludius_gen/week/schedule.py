"""Order the week's episodes, plant before payoff, and give each a day and a window.

The only cross-episode dependency the placement checker enforces is
plant-before-payoff for identity/preference cards, so the specs are dependency-
sorted (Kahn's) and filled across the seven days in that order. Situation cards
require calendar-offset constraints this scheduler does not solve; they are
rejected before scheduling or writing. A `requires` never lands before its
`yields`, even in a chain. Windows within a day are one-per-hour and
non-overlapping, which is exactly what the running-order and per-person checks
want.
"""

from __future__ import annotations

import math

from ludius.hours import WEEKDAYS

from ludius_gen.key.lifestyle import validate_lifestyle
from ludius_gen.key.world import World
from ludius_gen.schema import EpisodeSpec
from ludius_gen.week.calendar import place_week
from ludius_gen.week.story import place_story


def _topo_order(specs: list[EpisodeSpec]) -> list[EpisodeSpec]:
    """Specs so every `yields` comes before the `requires` that needs it.

    A plain dependency sort (Kahn's), which handles a chain — an episode that
    both requires one card and yields another. Only identity/preference cards
    are supported: situation offsets need an absolute-day constraint solver.
    Unsupported cards, missing producers and cycles fail before any scheduling
    mutation or scenario file is written.
    """
    for spec in specs:
        for item in (*spec.plants, *spec.needs):
            if item.kind == "situation":
                raise ValueError(
                    f"{spec.id}: automatic scheduling supports only identity/preference cards; "
                    f"situation {item.id!r} at {item.at!r} needs calendar-offset scheduling"
                )

    def key(it):
        return (it.kind, it.person, it.id)

    yielders: dict[tuple, int] = {}
    for i, s in enumerate(specs):
        for it in s.plants:
            yielders.setdefault(key(it), i)
    # Edge yielder -> needer; in-degree counts only needs that someone yields.
    indeg = [0] * len(specs)
    edges: dict[int, list[int]] = {i: [] for i in range(len(specs))}
    for i, s in enumerate(specs):
        for it in s.needs:
            src = yielders.get(key(it))
            if src is None or src == i:
                raise ValueError(f"{s.id}: required card {key(it)} has no earlier producer")
            edges[src].append(i)
            indeg[i] += 1
    ready = [i for i in range(len(specs)) if indeg[i] == 0]
    order: list[int] = []
    while ready:
        i = ready.pop(0)
        order.append(i)
        for j in edges[i]:
            indeg[j] -= 1
            if indeg[j] == 0:
                ready.append(j)
    placed = set(order)
    if len(placed) != len(specs):
        raise ValueError(
            f"cyclic episode dependencies: {[s.id for i, s in enumerate(specs) if i not in placed]}"
        )
    return [specs[i] for i in order]


def schedule(specs: list[EpisodeSpec], world: World | None = None) -> None:
    """Assign each spec a day and a one-hour window, in place.

    Dependency order first (plant before payoff), then filled across the seven
    days in that order so a `requires` always lands no earlier than its `yields`
    — even same-day, where placement.check allows an earlier window to satisfy a
    later one. Windows are 08:00, 09:00, … within a day, so nothing overlaps.
    """
    ordered = _topo_order(specs)
    if world is not None:
        for person in world.residents.values():
            validate_lifestyle(person, world.household)
        if world.story_plan:
            place_story(ordered, world)
        else:
            place_week(ordered, world)
        return
    per_day = max(1, math.ceil(len(ordered) / len(WEEKDAYS)))
    if per_day > 16:
        raise ValueError(
            f"week needs {per_day} episodes on one day; the daily schedule holds at most 16"
        )
    for i, spec in enumerate(ordered):
        spec.day = WEEKDAYS[min(i // per_day, len(WEEKDAYS) - 1)]
    for day in WEEKDAYS:
        start = 8 * 60
        for spec in [s for s in ordered if s.day == day]:
            spec.window = (start, start + 40)
            start += 60
