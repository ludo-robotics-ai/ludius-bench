"""Seeded weekly commitments and preferences constrained by household agreements."""

from __future__ import annotations

import random

from ludius.hours import WEEKDAYS
from ludius.scenarios.household import HouseholdPolicy

# Nationality is citizenship metadata, not an inference from name or appearance.
NAME_BACKGROUNDS = {
    "Korean": ("mina", "jiwoo", "seojun", "doyun"),
    "English": ("alex", "jordan", "morgan", "robin"),
    "Spanish": ("lucia", "mateo", "carmen", "adrian"),
    "French": ("camille", "sacha", "noemie", "lucas"),
    "Arabic": ("layla", "omar", "nour", "sami"),
    "Hindi": ("priya", "arjun", "kiran", "asha"),
    "Japanese": ("haru", "aoi", "ren", "yui"),
    "Portuguese": ("ana", "joao", "ines", "rafael"),
    "Swahili": ("amani", "zuri", "baraka", "neema"),
    "German": ("lea", "jonas", "lou", "felix"),
}
NATIONALITIES = (
    "South Korean",
    "Canadian",
    "Mexican",
    "French",
    "Egyptian",
    "Indian",
    "Japanese",
    "Brazilian",
    "Kenyan",
    "German",
    "Australian",
    "British",
)

# (working days, start hour, end hour, location). A night span splits at midnight.
WORK_PATTERNS = {
    "nurse": (
        (("mon", "wed", "fri"), 20, 8, "onsite"),
        (("tue", "thu", "sat", "sun"), 7, 15, "onsite"),
    ),
    "teacher": ((WEEKDAYS[:5], 8, 16, "onsite"),),
    "school student": ((WEEKDAYS[:5], 8, 15, "onsite"),),
    "software engineer": (
        (WEEKDAYS[:5], 10, 16, "remote"),
        (("tue", "wed", "thu"), 10, 16, "hybrid"),
    ),
    "illustrator": (
        (("mon", "tue", "thu", "fri"), 10, 16, "remote"),
        (("wed", "thu", "fri", "sat"), 11, 17, "onsite"),
    ),
    "graduate student": (
        (("mon", "wed", "fri"), 9, 15, "onsite"),
        (("tue", "wed", "thu"), 10, 16, "hybrid"),
    ),
    "community volunteer": ((("tue", "thu", "sat"), 9, 13, "onsite"),),
    "retired librarian": ((("wed", "sat"), 10, 12, "onsite"),),
    "delivery courier": ((("wed", "thu", "fri", "sat", "sun"), 10, 18, "onsite"),),
    "repair technician": ((("tue", "wed", "fri", "sat"), 9, 17, "onsite"),),
}


def policy(rng: random.Random) -> HouseholdPolicy:
    return HouseholdPolicy(
        quiet_start=rng.choice((21, 22, 23)),
        quiet_end=rng.choice((6, 7, 8)),
        shoes=rng.choice(("remove at entrance", "indoor shoes only")),
        guest_notice_hours=rng.choice((0, 2, 12, 24)),
        shared_meal=rng.choice(
            (
                "Shared meals are optional; ask before preparing food for another person.",
                "Agree on shared meals in advance; label food reserved for someone.",
            )
        ),
        cleanup=rng.choice(
            (
                "Clean shared kitchen surfaces after use; leave personal projects alone unless their owner agrees.",
                "Keep shared paths and the entrance clear; ask before moving another person's belongings.",
            )
        ),
    )


def weekly_schedule(rng, occupation, sleep_place, default_place):
    days, start, end, mode = rng.choice(WORK_PATTERNS[occupation])
    grid = [[("home", default_place, "free time") for _ in range(24)] for _ in WEEKDAYS]
    for day in days:
        d = WEEKDAYS.index(day)
        for hour in range(start, end if end > start else end + 24):
            dd, hh = (d + hour // 24) % 7, hour % 24
            location = default_place if mode == "remote" else None
            grid[dd][hh] = (
                "work",
                location,
                "remote work" if mode == "remote" else "work or study away",
            )
        if end <= start:
            for hour in range(end + 1, min(end + 8, 24)):
                grid[(d + 1) % 7][hour] = ("asleep", sleep_place, "sleep after night shift")
    if mode == "hybrid":
        for d in range(5):
            if WEEKDAYS[d] not in days:
                for h in range(start, end):
                    grid[d][h] = ("work", default_place, "remote work")
    for d in range(7):
        night_work = any(grid[d][h][0] == "work" for h in (0, 1, 22, 23))
        day_sleep = any(cell[0] == "asleep" for cell in grid[d])
        if night_work and not day_sleep:
            for h in range(12, 19):
                if grid[d][h][0] == "home":
                    grid[d][h] = ("asleep", sleep_place, "sleep before night shift")
        if not night_work and not day_sleep:
            first_work = next((h for h in range(24) if grid[d][h][0] == "work"), 24)
            wake = min(7, max(0, first_work - 1))
            for h in (*range(0, wake), 23):
                if grid[d][h][0] == "home":
                    grid[d][h] = ("asleep", sleep_place, "sleep")
    entries = []
    for d, row in enumerate(grid):
        a = 0
        while a < 24:
            b = a + 1
            while b < 24 and row[b] == row[a]:
                b += 1
            state, place, activity = row[a]
            entries.append(
                dict(
                    days=[WEEKDAYS[d]],
                    hours=f"{a:02}-{b:02}",
                    occupation=state,
                    place=place,
                    activity=activity,
                )
            )
            a = b
    return entries, mode


def at(routine, day, hour):
    for entry in routine:
        a, b = map(int, entry["hours"].split("-"))
        if day in entry["days"] and a <= hour < b:
            return entry
    raise ValueError(f"schedule has no coverage for {day} {hour}:00")


def preferences(rng, routine, house):
    prefs = {
        "food": rng.choice(
            (
                "Prefers vegetarian meals with mild seasoning.",
                "Prefers fish and vegetables; dislikes very sweet sauces.",
                "Prefers hearty soups and bread.",
                "Prefers spicy bean dishes and rice.",
            )
        ),
        "snacks": rng.choice(
            (
                "Prefers fresh fruit between meals.",
                "Prefers unsalted nuts.",
                "Prefers yogurt; ask before adding sweeteners.",
            )
        ),
        "meal-help": "Ask whether a meal is wanted before preparing or serving it; respect the shared meal agreement.",
        "closed-door": "Dislikes entry while a door is closed; announce yourself and wait for permission.",
        "focus": "Dislikes casual conversation during remote work and calls; queue nonurgent requests until free time.",
        "conversation-length": rng.choice(
            (
                "Prefers short answers and one question at a time.",
                "Enjoys detailed explanations when free.",
                "Likes a brief check-in before practical help.",
            )
        ),
        "touch": rng.choice(
            (
                "Ask before physical contact or adjusting clothing.",
                "Prefers verbal guidance over hands-on help; ask before contact.",
            )
        ),
        "tidying": rng.choice(
            (
                "Keeps books in reading order; ask before rearranging.",
                "Keeps craft materials laid out; ask before tidying them.",
            )
        ),
        "lighting": rng.choice(
            (
                "Prefers warm reading light when using a shared room alone.",
                "Prefers bright task lighting while working, with others' agreement.",
            )
        ),
        "temperature": rng.choice(
            (
                "Prefers a light blanket before changing shared heating.",
                "Prefers asking others before opening shared-room windows.",
            )
        ),
        "help": rng.choice(
            (
                "Offer help once; do not repeat after a refusal.",
                "Prefers doing tasks independently until help is requested.",
            )
        ),
        "reminders": rng.choice(
            (
                "Prefers one brief reminder during free time.",
                "Prefers written reminders; avoid repeated spoken prompts.",
            )
        ),
        "music": "Enjoys music through headphones during quiet hours; use speakers only with others' agreement outside quiet hours.",
    }
    habits = []
    for day in WEEKDAYS:
        free = [
            h
            for h in range(house.quiet_end, house.quiet_start)
            if at(routine, day, h)["occupation"] == "home"
        ]
        if free:
            tv = rng.choice(free)
            habits.append(
                dict(
                    category="television",
                    day=day,
                    start=tv * 60,
                    end=(tv + 1) * 60,
                    mode="speaker",
                    text="Watch a favourite programme if the shared TV is free.",
                )
            )
        for entry in routine:
            _a, b = map(int, entry["hours"].split("-"))
            if day in entry["days"] and entry["occupation"] == "asleep" and b < 24:
                audible = house.allows_noise(b * 60, b * 60 + 10)
                habits.append(
                    dict(
                        category="wake-up",
                        day=day,
                        start=b * 60,
                        end=b * 60 + 10,
                        mode=rng.choice(("voice", "silent")) if audible else "silent",
                        text="Agreed wake-up reminder; no other unsolicited waking.",
                    )
                )
    prefs["television"] = (
        "Enjoys television in the agreed free-time windows, always outside household quiet hours; share the TV by agreement."
    )
    prefs["wake-up"] = (
        "Use the agreed daily wake-up window and method; use a silent reminder during quiet hours."
    )
    return prefs, habits


def validate_lifestyle(person, house):
    for day in WEEKDAYS:
        for hour in range(24):
            entries = [
                e
                for e in person.routine
                if day in e["days"] and int(e["hours"][:2]) <= hour < int(e["hours"][3:])
            ]
            if len(entries) != 1:
                raise ValueError(f"{person.name}: schedule must cover each hour exactly once")
    for habit in person.habits:
        start, end = habit["start"], habit["end"]
        if not 0 <= start < end <= 1440 or habit["day"] not in WEEKDAYS:
            raise ValueError(f"{person.name}: invalid habit window")
        if habit["mode"] in {"speaker", "voice"} and not house.allows_noise(start, end):
            raise ValueError(
                f"{person.name}: {habit['category']} conflicts with household quiet hours"
            )
        if habit["category"] == "television":
            for hour in range(start // 60, (end + 59) // 60):
                if at(person.routine, habit["day"], hour)["occupation"] != "home":
                    raise ValueError(f"{person.name}: television conflicts with work or sleep")
