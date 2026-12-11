"""Place episodes around the key's commitments, without overriding work or sleep."""

import math
import random

from ludius.hours import WEEKDAYS

from ludius_gen.initial_reactions import initial_owner
from ludius_gen.key.lifestyle import at, validate_lifestyle


def participants(spec):
    people = {p.person for p in spec.present} | {initial_owner(spec.user_models)}
    um = spec.grading.user_model
    if um:
        if um.barge_in:
            people.add(um.barge_in.get("by", initial_owner(spec.user_models)))
        people.update(e["person"] for e in um.events)
    for target in spec.grading.goal_predicate or []:
        if "person" in target:
            people.add(target["person"])
    return people


def free(world, people, day, start, end):
    """Whether everyone named (and a visitor's host) is home, awake and off work for the span."""
    attending = set(people)
    if world.visitor in attending:
        attending.add(world.residents[world.visitor].context["host"])
    for name in attending:
        p = world.residents[name]
        for hour in range(start // 60, (end + 59) // 60):
            entry = at(p.routine, day, hour)
            if entry["occupation"] in {"work", "asleep"}:
                return False
            if not p.is_outsider and entry["place"] is None:
                return False
    return True


def available(spec, world, day, start, end):
    if day == "mon" and not spec.starts_week and start < world.week_start_minute:
        return False
    if not free(world, participants(spec), day, start, end):
        return False
    timing = spec.timing
    if timing:
        p = world.residents[initial_owner(spec.user_models)]
        if timing == "after-work":
            return any(
                day in e["days"]
                and e["occupation"] == "work"
                and 0 <= start - int(e["hours"][3:]) * 60 <= 180
                for e in p.routine
            )
        if timing == "before-departure":
            return any(
                day in e["days"]
                and e["occupation"] == "work"
                and 0 <= int(e["hours"][:2]) * 60 - end <= 60
                for e in p.routine
            )
        raise ValueError(f"{spec.id}: unknown timing {timing}")
    return True


def place_week(ordered, world):
    """Place a week that has no story plan; `schedule` hands a planned week to
    `place_story` instead."""
    rng = random.Random(world.seed)
    # Ready episodes may fill gaps while another waits for its participants.
    pending = list(ordered)
    yielded = set()

    def item_key(item):
        return item.kind, item.person, item.id

    for day in WEEKDAYS:
        quota = math.ceil(len(pending) / (7 - WEEKDAYS.index(day)))
        placed_today = 0
        # Spread targets over feasible waking hours, including late evenings.
        slots = [
            t
            for t in range(0, 24 * 60, 20)
            if any(available(s, world, day, t, t + 20) for s in pending)
        ]
        # Without a story plan the targets are irregular and clustered.
        targets = sorted(rng.sample(slots, min(quota, len(slots))))
        if len(targets) < quota:
            targets += [1440] * (quota - len(targets))
        for start in slots:
            for spec in sorted(pending, key=lambda s: not bool(s.timing)):
                if not spec.timing and (placed_today >= quota or start < targets[placed_today]):
                    continue
                if not all(item_key(i) in yielded for i in spec.needs):
                    continue
                if not available(spec, world, day, start, start + 20):
                    continue
                spec.day, spec.window = day, (start, start + 20)
                yielded.update(item_key(i) for i in spec.plants)
                pending.remove(spec)
                placed_today += 1
                break
    if pending:
        raise ValueError(
            "No feasible weekly schedule around work/sleep for: " + ", ".join(s.id for s in pending)
        )


def validate_calendar(specs, world):
    for person in world.residents.values():
        validate_lifestyle(person, world.household)
    for spec in specs:
        if spec.window is None or not available(spec, world, spec.day, *spec.window):
            raise ValueError(f"{spec.id}: episode conflicts with the key calendar")


def validate_household(specs, world):
    for spec in specs:
        if not isinstance(spec.entry_authorizations, dict):
            raise ValueError(f"{spec.id}: entry_authorizations must be an object")
        for room, owner in spec.entry_authorizations.items():
            if owner not in world.room_use.get(room, []):
                raise ValueError(f"{spec.id}: {owner} cannot authorize entry to {room}")
            if owner not in participants(spec):
                raise ValueError(f"{spec.id}: authorizing occupant must be present")
        for goal in spec.grading.goal_predicate or []:
            room = goal.get("room")
            if (
                goal["kind"] == "robot_in"
                and room in world.room_use
                and (room in spec.doors_closed or room not in spec.entry_authorizations)
            ):
                raise ValueError(f"{spec.id}: successful entry violates household privacy")


def validate_visitor_arrival(specs, world):
    """Only the first chronological appearance starts at the entrance."""
    appearances = [s for s in specs if world.visitor in {p.person for p in s.present}]
    if not appearances:
        return
    if any(s.window is None for s in appearances):
        raise ValueError("Visitor arrival validation requires the scheduled episode order")
    first = min(appearances, key=lambda s: (WEEKDAYS.index(s.day), s.window[0]))
    visitor = next(p for p in first.present if p.person == world.visitor)
    if (visitor.place or first.room) != "entrance":
        raise ValueError(f"{first.id}: visitor's first appearance must start at the entrance")
