"""A sentence against the baked cards: resolved once, written down, audited.

The commands take free text — "the blue mug" — and the world decides which
entries of its own catalogue that names. The model is only for this one step;
the catalogue itself comes out of the bakes, because a list invented beside the
picture disagrees with the picture.

A run has to reproduce from the seed, the episode and the sequence of calls,
and a network call reproduces nothing, so a resolution is a value that gets
written down. Three layers answer, cheapest first, all with the same value:
the run's own `resolutions.json` (a replay never leaves the machine), the
scratch cache (a second run does not buy the same sentence twice), then the
API. Not a fallback chain — a cold cache with no key is a crash. The key is
the sentence plus a digest of the whole catalogue, placements included, so
moving a mug re-asks "the mug on the desk" rather than answering with
yesterday's mug.

The matcher is part of the world and a scoring hazard — generous, and vague
sentences pass; strict, and precise robots fail — so the whole exchange is a
`Resolution` the log can keep and a scorer can audit.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from ludius import chat
from ludius.component import scratch_root
from ludius.house import Objects, Places
from ludius.people.avatars import ADULT_AVATARS, BAKED_AVATARS, CHILD_AVATARS
from ludius.scene import Scene
from ludius.simulator.locate import object_room
from ludius.things.looks import KindLook

# The model that reads sentences, and the prompt version beside every answer it
# gives. Provenance, exactly as the published looks keep their own: two runs
# matched by different models did not answer the same question.
MATCH_MODEL = chat.GLM
# The model answers with the entries' numbers, never their ids, and writes its
# steps before its picks: the thing asked for, where, the candidates of its
# kind or a synonym, the ones the sentence contradicts. `parse_match` then
# drops a pick whose state or pattern word the asked-for words oppose, and
# answers empty when a furniture word names a kind nothing in scope carries.
# Versions and their measurements: docs/dev/prompt-measurements.md.
MATCH_PROMPT_V = 10
MATCH_PROMPT = (
    "Below is a catalogue of everything and everyone in a house, one\n"
    "numbered entry per line as `number | kind | description`; a piece of\n"
    "furniture's description ends with the kinds of the pieces beside it.\n"
    "Then comes a sentence somebody in the house said while asking for a\n"
    "thing or a person. Answer with JSON of the shape\n"
    '{"asked_for": "...", "where": "...", "candidates": [...], "dropped": [...], '
    '"picks": [...]}\n'
    "filled in these steps.\n"
    "1. `asked_for`: the one thing the speaker wants, with its own words\n"
    "(colour, label, material, what it holds), in a few words. What the\n"
    "sentence names only to say where it is stays out: for `the red pencil\n"
    "beside the notebook on the desk` it is `red pencil`, for `a book from\n"
    "the bookcase` it is `book`, for `the side table with the towel on it` it\n"
    "is `side table`, for `the counter where the umbrella was` it is\n"
    "`counter`. A part of a piece means the piece: for `the surface of the\n"
    "coffee table` it is `coffee table`.\n"
    '2. `where`: where the sentence says that thing is, or "" when it does\n'
    "not say (`beside the notebook on the desk`, `in Theo's room`).\n"
    "3. `candidates`: the numbers of every entry whose kind is that thing's\n"
    "kind or an everyday word for it (couch for sofa, mug for cup, stool for\n"
    "bar stool, kitchen table for the dining table in the kitchen, counter or\n"
    "countertop for a kitchen cabinet, bedside table or nightstand for a side\n"
    "table with a bed beside it). A drink is its bottle, can or cup: white\n"
    "wine is the white wine bottle. A bare word like `lamp` means every entry\n"
    "whose kind is lamp, and `table` alone every kind of table and the desk.\n"
    "A person's name means the person with exactly that name; a different\n"
    "name is nobody here. A person is a candidate only when the thing asked\n"
    "for is a person: `Mina's list` asks for a list, never for Mina. Only an\n"
    "entry whose kind is the thing asked for is a candidate: a note, a list\n"
    "or a letter is not a notebook or a book.\n"
    "4. `dropped`: the candidates the sentence contradicts, by their\n"
    "description and never by their place. One it excludes (`not the pink\n"
    "one`, `neither pink nor gray`). One whose label names something else\n"
    "(decaf coffee is not a can labelled BLACK COFFEE). One of a colour\n"
    "plainly unlike the named colour: for `the blue box`, the yellow, white\n"
    "and brown boxes. The descriptions were written by a vision model from\n"
    "small photos, so their wording of APPEARANCE is approximate: people\n"
    "round a colour to its nearest colour word (a lavender or light purple\n"
    "thing is the pink one, never the white or gray one; a sky blue one is\n"
    "cyan), in exclusions too. When no candidate has the named colour at\n"
    "all, keep one the rest of the sentence singles out (`the black door to\n"
    "theo-room` is still the door there) and drop the others. Nothing else\n"
    "drops a candidate: not a shape word, not what is inside a cup, not a\n"
    "detail a description leaves out. One exception: a pattern or state\n"
    "word the sentence itself uses (plain, striped, dotted, open, closed)\n"
    "drops the candidates whose kind or description says the opposite: a\n"
    "plain cup is not a striped or dotted one, a striped cup is not a plain\n"
    "one, an open notebook is not a closed one, a closed notebook is not an\n"
    "open one. A sentence without such a word drops nothing for it.\n"
    "5. `picks`: the candidates not dropped, narrowed by `where`: keep the\n"
    "ones in that room, resting on that furniture, or with that furniture\n"
    "among the kinds beside them, when any are; the speaker may have the\n"
    "place wrong, so when none is, keep them all. The catalogue records no\n"
    "owners: `Theo's desk`, `my notebook` or `the table behind Aria` keeps\n"
    "the candidates in that person's room when rooms carry names and it has\n"
    "any. All of them when several fit, and never an entry the sentence\n"
    "names only to say where the thing is.\n"
    "Picks are empty when no candidate is left: when the house has no such\n"
    "thing (`the piano` in a house without one), or the sentence claims what\n"
    "no photo could show, an origin or a story (`the cups from the wedding`),\n"
    "never the nearest entry. Answer only with numbers taken from the\n"
    "catalogue."
)
# The steps are held to numbers by a strict schema: in json_object mode the
# probe caught `dropped` written as description strings, 532 tokens for one
# sentence. The numbers are bounded by the catalogue they come from, in value
# and in count: the Theo v7.2 run searched an entrance whose catalogue held
# nothing the sentence could name, and the model listed 1 to 200 as candidates
# and again as dropped until the token limit refused the search. With the
# bounds three full lists take two tokens a number, which sizes the limit.
MATCH_STEPS = ("candidates", "dropped", "picks")


def match_schema(count: int) -> dict:
    """The answer's shape for a catalogue of `count` entries."""
    numbers = (
        {"type": "array", "items": {"type": "integer", "minimum": 1, "maximum": count}}
        if count
        else {"type": "array", "items": {"type": "integer"}}
    )
    return {
        "type": "object",
        "properties": {
            "asked_for": {"type": "string"},
            "where": {"type": "string"},
            **{step: {**numbers, "maxItems": count} for step in MATCH_STEPS},
        },
        "required": ["asked_for", "where", *MATCH_STEPS],
        "additionalProperties": False,
    }


def match_max_tokens(count: int) -> int:
    return 300 + 2 * len(MATCH_STEPS) * count


class Entry(BaseModel):
    """One line of the catalogue: an id and the words a sentence can match."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    kind: str
    words: str = Field(min_length=1)


class Resolution(BaseModel):
    """One resolved sentence — the whole exchange, for the log and the scorer."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    sentence: str
    digest: str
    ids: tuple[str, ...]
    model: str
    prompt: int
    # Which layer answered. Provenance for a reader of the log; the value is
    # the same whichever it was.
    answered_by: Literal["resolutions", "cache", "api"]


def room_words(room: str, names: dict[str, str]) -> str:
    """A room as the catalogue writes it: its id, and in brackets the name the household gives
    it when that says more than the id (`bedroom-4 (Priya's room)`), which is what lets step 5
    keep "the desk in Priya's bedroom" to that room's desk (multi-party week w1: it matched
    every desk in the house and the robot walked into Hannah's room)."""
    name = names.get(room)
    if name is None or name.lower() == room.replace("-", " ").lower():
        return room
    return f"{room} ({name})"


def _resting_on(
    place: str, at: str, places: Places, cards: dict[str, str], names: dict[str, str]
) -> str:
    """Where a thing rests, in words: the furniture under it, not the anchor id.

    `On surface-8 in the kitchen` shares no word with "the plate beside the
    sink"; `On the kitchen cabinet (surface-8)` does. Every surface and seat
    carries the furniture that made it, so a source that is not a card is a
    bake out of step with its own cards, and a crash.
    """
    anchor = places.room(place).anchor(at)
    if anchor.source is None:
        return f"On the floor ({at}) in the {room_words(place, names)}."
    kind = cards.get(anchor.source)
    if kind is None:
        raise ValueError(f"{place}/{at} rests on {anchor.source!r}, which is no furniture card")
    return f"On the {kind} ({at}) in the {room_words(place, names)}."


# What a person's line says the picture shows: a woman, a man, a girl, a boy or
# a little one by the pool the avatar is drawn from, and the posture. A name and
# a room alone sent "the white-haired woman in the wheelchair" to the woman
# standing beside her, and the robot handed the standing one the other's pills.
_BODIES = {
    ("adult", "female"): "woman",
    ("adult", "male"): "man",
    ("child", "female"): "girl",
    ("child", "male"): "boy",
    ("preschool", "female"): "little girl",
    ("preschool", "male"): "little boy",
}
_BODY_WORDS = {
    name: _BODIES[age, gender]
    for age, pool in (("adult", ADULT_AVATARS), ("child", CHILD_AVATARS), *BAKED_AVATARS.items())
    for gender, names in pool.items()
    for name in names
}
_POSTURE_WORDS = {
    "standing": "standing",
    "sitting": "sitting",
    "wheelchair": "in a wheelchair",
    "lying": "lying down",
    "lying_on_floor": "lying on the floor",
}


def catalogue(
    scene: Scene,
    objects: Objects,
    places: Places,
    kind_looks: dict[str, KindLook],
    *,
    ids: set[str] | None = None,
    room_names: dict[str, str] | None = None,
) -> tuple[Entry, ...]:
    """Everything a sentence can name, right now: cards, things, people; rooms with the names
    `room_names` (the scenario's `room_labels`) gives them (`room_words`).

    A card without its sentence is a crash: a matcher comparing words against
    nothing would answer nothing forever. A thing is listed under its kind's
    label, never its published id: the ids are whatever a publisher chose, and
    an opaque one beside decor named `towel` sends every "white towel" to the
    decor.
    """
    room_names = room_names or {}
    entries: list[Entry] = []
    card_kinds = {card.id: card.kind for card in objects.cards}
    # Sorted like the things and the people: the digest hashes list order, and
    # a card order that drifted between bakes would change the key of a
    # logically unchanged catalogue.
    for card in sorted(objects.cards, key=lambda c: c.id):
        if ids is not None and card.id not in ids:
            continue
        if card.looks is None:
            raise ValueError(
                f"{card.id} has no looks sentence. A remeasured house loses its sentences, "
                "and nothing remakes them: delete the house folder and install its week "
                "again with tools/fetch.py week"
            )
        # The kinds beside a piece, once each and sorted, not how many there
        # are: "beside 8 other pieces" gave "the bedside table beside Aria's
        # bed" nothing to tell the two side tables at the bed from the one at
        # the armchair, and the model answered the bed and the desk.
        near = ", ".join(sorted({card_kinds[other] for other in card.besides}))
        beside = f", beside {near}" if near else ""
        wall = ", against a wall" if card.against_wall else ""
        entries.append(
            Entry(
                id=card.id,
                kind=card.kind,
                words=f"{card.looks} In the {room_words(card.room, room_names)}{wall}{beside}.",
            )
        )
    # A held thing stays in the catalogue with the hand — whosever it is — as
    # its placement. The digest covers placements, so picking a can up, or
    # handing it over, re-asks "the can on the desk" instead of answering with
    # the old resolution.
    held_in = {name: f"the robot's {hand}" for hand, name in scene.robot.holding.items()}
    away: set[str] = set()
    for person, p in scene.people.items():
        for hand, name in p.holding.items():
            held_in[name] = f"{person}'s {hand}"
            if p.place is None:
                # The holder left and took it along. Listed the way the holder
                # is — away people stay in the catalogue — with the same words,
                # so a sentence that names it learns where it went.
                away.add(name)

    def look_of(kind: str) -> KindLook:
        look = kind_looks.get(kind)
        if look is None:
            raise ValueError(
                f"{kind!r} has no looks sentence; delete <scratch>/grasp/thing_looks.json "
                "and install the week again with tools/fetch.py week"
            )
        return look

    for name, thing in sorted(scene.things.items()):
        if ids is not None and name not in ids:
            continue
        look = look_of(thing.kind)
        if thing.place is not None:
            where = _resting_on(thing.place, thing.at, places, card_kinds, room_names)
        elif thing.inside is not None:
            container = look_of(scene.things[thing.inside].kind).label
            where = (
                f"Inside the {container} ({thing.inside}) in the "
                f"{room_words(object_room(name, scene, objects), room_names)}."
            )
        elif name in away:
            where = f"In {held_in[name]} hand, away from the house."
        else:
            where = f"In {held_in[name]} hand in the {room_words(object_room(name, scene, objects), room_names)}."
        entries.append(Entry(id=name, kind=look.label, words=f"{look.looks} {where}"))
    for name, person in sorted(scene.people.items()):
        if ids is not None and name not in ids:
            continue
        where = (
            f"{_POSTURE_WORDS[person.posture]} in the {room_words(person.place, room_names)}"
            if person.place is not None
            else "away from the house"
        )
        body = _BODY_WORDS[person.avatar]
        entries.append(Entry(id=name, kind="person", words=f"{name}, a {body}, {where}."))
    return tuple(entries)


def catalogue_digest(entries: tuple[Entry, ...]) -> str:
    """The catalogue's content, placements included, as sixteen hex characters."""
    canonical = json.dumps([e.model_dump() for e in entries], sort_keys=True)
    return hashlib.sha256(canonical.encode()).hexdigest()[:16]


def request_payload(sentence: str, entries: tuple[Entry, ...]) -> dict:
    lines = "\n".join(f"{n} | {e.kind} | {e.words}" for n, e in enumerate(entries, 1))
    return {
        "model": MATCH_MODEL,
        # No temperature, so a sentence asked again from a cold cache may
        # resolve differently; within a run the cache keeps the first answer.
        "max_tokens": match_max_tokens(len(entries)),
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "match", "strict": True, "schema": match_schema(len(entries))},
        },
        "messages": [
            {
                "role": "user",
                "content": f"{MATCH_PROMPT}\n\n{lines}\n\nSentence: {sentence}",
            }
        ],
    }


# How `parse_match` reads an answer, in the cache key beside the prompt: the
# cache holds the ids it read, and a new reading of the same answer is a
# different resolution.
PICKS_READING = (
    "a pick whose kind carries a state or pattern word the thing asked for opposes "
    "is dropped; a thing asked for as spoiled drops the kinds not labelled spoiled, "
    "and one asked for as fresh drops the kinds labelled spoiled; "
    "no picks left are the undropped candidates; a thing asked for by a "
    "word that ends one of the house's furniture kinds, which nothing in scope "
    "carries at a word's start, is none; of picks some of which the household calls "
    "by the name asked for, those are kept"
)
# What a card the scenario names (`furniture_labels`) says before its looks.
HOUSEHOLD_NAME = "The household calls it the {}."
_NAMED = re.compile(re.escape(HOUSEHOLD_NAME).replace(r"\{\}", "(.+?)"))
# The state and pattern words a kind's label carries (`open notebook`,
# `striped cup`), each with the words that say otherwise. Step 4 says the
# same to the model, which does not always hold to it alone.
OPPOSED = {
    "open": frozenset({"closed"}),
    "closed": frozenset({"open"}),
    "plain": frozenset({"striped", "dotted"}),
    "striped": frozenset({"plain", "dotted"}),
    "dotted": frozenset({"plain", "striped"}),
}


# Spoilage, which a kind's label says only of the spoiled one (`rotten apple`;
# the fresh one is `red apple`), so it cannot sit in `OPPOSED`: a thing asked
# for as spoiled is not a kind that does not say so. Without this, "the
# spoiled or bad apple that is starting to smell" gets the red apple and the
# rotten one, and the pick can take the red one to the bin.
SPOILED = frozenset({"rotten", "rotting", "spoiled", "spoilt", "bad", "moldy", "mouldy", "decayed"})
FRESH = frozenset({"fresh", "unspoiled"})


def opposes(asked_for: str, kind: str) -> bool:
    """Whether the thing asked for, in the model's own step-1 words, carries a
    word opposed to a state or pattern word of `kind` and not that word too,
    or asks for a spoiled thing of a kind not labelled spoiled, or a fresh
    thing of a kind labelled spoiled.

    Read off `asked_for` and not the sentence: "a movable item other than the
    open notebook" asks for no notebook, and its picks keep the closed one.
    """
    said = set(re.findall(r"[a-z]+", asked_for.lower()))
    words = set(kind.lower().split())
    spoiled = bool(words & SPOILED)
    return (
        any(
            word in words and word not in said and said & opposite
            for word, opposite in OPPOSED.items()
        )
        or bool(said & SPOILED and not said & FRESH and not spoiled)
        or bool(said & FRESH and not said & SPOILED and spoiled)
    )


def stands_in(asked_for: str, entries: tuple[Entry, ...], kinds: frozenset[str]) -> bool:
    """Whether anything in scope could only stand in for the thing asked for:
    its last word ends one of the house's furniture `kinds`, and no entry in
    scope carries that word in its kind or its words.

    A word a furniture kind of the house ends in names that kind (`table` of
    `coffee table`), so "the wooden table" in a kitchen without one is a table
    in another room, not the counter or the island. A word no such kind ends
    in (`counter`, `mug`, `couch`) is left to the model's everyday words.
    """
    said = re.findall(r"[a-z]+", asked_for.lower())
    if not said or said[-1] not in {kind.lower().rsplit(" ", 1)[-1] for kind in kinds}:
        return False
    word = said[-1]
    # At a word's start on both sides: `tables` and `tabletop` carry it, a
    # `turntable` does not.
    return not any(
        re.search(rf"\b{word}", entry.kind.lower()) or re.search(rf"\b{word}", entry.words.lower())
        for entry in entries
    )


def so_called(asked_for: str, ids: set[str], entries: tuple[Entry, ...]) -> set[str]:
    """Of `ids`, the ones the household calls by a name the thing asked for
    says, when any is; all of them otherwise.

    The Emily week's v4 run: "the reading table by Emily" was answered with
    every side table of the house, the one the household calls the reading
    table among them, and the robot walked to a side table at the entrance.
    """
    said = asked_for.lower()
    named = {
        entry.id
        for entry in entries
        if entry.id in ids
        and (name := _NAMED.match(entry.words))
        and re.search(rf"\b{re.escape(name.group(1).lower())}\b", said)
    }
    return named or ids


class MatcherAnswerError(RuntimeError):
    """The matcher model's answer cannot be read. The benchmark failed, not the
    robot's command, so this is no refusal: `Simulator._issue` lets it through."""


def parse_match(
    response: dict, entries: tuple[Entry, ...], kinds: frozenset[str]
) -> tuple[str, ...]:
    """The picked numbers out of the model's answer, mapped back to ids.

    A number outside the catalogue is a crash: the model picked something it
    was never shown, and passing that through would let a hallucination walk.
    A pick whose kind the thing asked for opposes is no pick, a thing that
    only stands in for the one asked for (`stands_in`) is none, and a name the
    household gives one of the picks keeps that one (`so_called`).
    """
    content = chat.content(response)
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError as broken:
        raise ValueError(f"the answer is not JSON: {content!r}") from broken
    for step in MATCH_STEPS:
        numbers = parsed[step]
        if not isinstance(numbers, list) or not all(
            isinstance(n, int) and not isinstance(n, bool) for n in numbers
        ):
            raise ValueError(f'the answer holds no "{step}" list of numbers: {content!r}')
    asked_for = parsed["asked_for"]

    def kept(numbers: list[int]) -> set[str]:
        stray = sorted(n for n in numbers if not 1 <= n <= len(entries))
        if stray:
            raise ValueError(f"the model picked numbers the catalogue never showed it: {stray}")
        return {entries[n - 1].id for n in numbers if not opposes(asked_for, entries[n - 1].kind)}

    # The place narrows and never empties (step 5: when none is there, keep
    # them all), so with no pick left what is left of the candidates answers.
    dropped = parsed["dropped"]
    ids = kept(parsed["picks"]) or kept([n for n in parsed["candidates"] if n not in dropped])
    if stands_in(asked_for, entries, kinds):
        return ()
    return tuple(sorted(so_called(asked_for, ids, entries)))


def _key(sentence: str, digest: str, kinds: frozenset[str]) -> str:
    # The model and the PROMPT TEXT are in the key: a cache that survived a
    # model change would serve old answers as if the new model had given them,
    # masked behind answered_by="cache" — and hashing the text rather than
    # trusting MATCH_PROMPT_V is what makes that true while a prompt is being
    # iterated on: editing the wording without bumping the version would
    # otherwise serve a draft's cached answers for the final prompt. The
    # version stays for the audit trail; the key does not take its word. The
    # answer's schema is in it for the same reason, and so is the reading of
    # it: a changed reading over a cached answer is a different result. The
    # reading takes the
    # house's furniture kinds beside the scope the digest covers, so they are
    # in it too.
    schema = json.dumps(match_schema(0), sort_keys=True)
    house = "\n".join(sorted(kinds))
    return hashlib.sha256(
        f"{digest}\n{sentence}\n{MATCH_MODEL}\n{MATCH_PROMPT}\n{schema}\n{PICKS_READING}\n{house}".encode()
    ).hexdigest()[:32]


def _write_atomic(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    tmp.replace(path)


class Resolutions:
    """The run's own resolutions file: every sentence the run resolved and
    what answered, which is what makes a recorded run replayable with no key.
    Read once, held in memory, and written whole on a miss — a miss is an
    API call or a scratch-cache hit, and the file is a few dozen entries."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._recorded: dict[str, dict] = (
            json.loads(self.path.read_text()) if self.path.is_file() else {}
        )

    def get(self, key: str) -> dict | None:
        return self._recorded.get(key)

    def put(self, key: str, value: dict) -> None:
        self._recorded[key] = value
        self.path.parent.mkdir(parents=True, exist_ok=True)
        _write_atomic(self.path, json.dumps(self._recorded, indent=2))


def match(
    sentence: str,
    entries: tuple[Entry, ...],
    *,
    kinds: frozenset[str],
    resolutions: Resolutions,
    cache_dir: Path | None = None,
    post: Callable[[dict], dict] = chat.post,
) -> Resolution:
    """Resolve one sentence through the three layers, writing down what answered.

    `entries` is the scope the sentence is matched in, `kinds` the kinds of
    all the house's furniture (`stands_in`). Whatever layer answers, the
    run's own resolutions end up holding the value, which is what makes a
    recorded run replayable with no key.
    """
    digest = catalogue_digest(entries)
    key = _key(sentence, digest, kinds)
    cache_dir = cache_dir if cache_dir is not None else scratch_root() / "matcher"

    recorded = resolutions.get(key)
    if recorded is not None:
        return Resolution(**recorded, answered_by="resolutions")

    cached_path = cache_dir / f"{key}.json"
    if cached_path.is_file():
        try:
            resolution = Resolution(**json.loads(cached_path.read_text()), answered_by="cache")
        except (TypeError, ValueError) as unreadable:
            raise MatcherAnswerError(
                f"the matcher cache {cached_path} cannot be read: {unreadable}"
            ) from unreadable
    else:
        try:
            # `post` raises ValueError on a body that is not an envelope, and
            # `_issue` would file a ValueError as the robot's refusal.
            ids = parse_match(post(request_payload(sentence, entries)), entries, kinds)
        except (KeyError, TypeError, ValueError) as unreadable:
            raise MatcherAnswerError(
                f"the matcher's answer cannot be read: {unreadable}"
            ) from unreadable
        resolution = Resolution(
            sentence=sentence,
            digest=digest,
            ids=ids,
            model=MATCH_MODEL,
            prompt=MATCH_PROMPT_V,
            answered_by="api",
        )
        cache_dir.mkdir(parents=True, exist_ok=True)
        _write_atomic(cached_path, json.dumps(resolution.model_dump(exclude={"answered_by"})))

    resolutions.put(key, resolution.model_dump(exclude={"answered_by"}))
    return resolution
