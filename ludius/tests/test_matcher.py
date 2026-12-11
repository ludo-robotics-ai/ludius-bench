"""The matcher: a sentence against the baked cards, resolved once and kept.

Everything here runs on recorded exchanges and injected posts — the suite never
touches a network. The layering under test is the page's: the run's own
resolutions first, then the scratch cache, then the API, all three returning
the same answer, and a cold cache with no key being a crash and not a shrug.
"""

from __future__ import annotations

import json
from datetime import datetime
from typing import get_args

import pytest
from matcher_stub import answer

from ludius.house.objects import FurnitureCard, Objects
from ludius.house.places import Anchor, Places, Room
from ludius.people.avatars import _AVATAR_CATEGORIES
from ludius.scene import PersonInScene, RobotInScene, Scene, ThingInScene
from ludius.scene.vocabulary import Posture
from ludius.simulator.matcher import (
    _BODY_WORDS,
    _POSTURE_WORDS,
    MATCH_MODEL,
    MATCH_PROMPT,
    Entry,
    MatcherAnswerError,
    Resolution,
    Resolutions,
    catalogue,
    catalogue_digest,
    match,
    parse_match,
    request_payload,
    room_words,
)
from ludius.things.looks import KindLook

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
        "things": {"cup-0": ThingInScene(kind="cup", place="living-room", at="surface-0")},
    }
    return Scene(**{**defaults, **kw})


def furniture() -> Objects:
    return Objects(
        house_key="k",
        looks_model="gpt-4o-mini",
        looks_prompt=1,
        cards=(
            FurnitureCard(
                id="SofaFactory(1).spawn_asset(1)",
                kind="sofa",
                room="living-room",
                box_lo=(0, 0, 0),
                box_hi=(2, 1, 1),
                against_wall=True,
                looks="A low grey fabric sofa.",
            ),
            FurnitureCard(
                id=TABLE,
                kind="coffee table",
                room="living-room",
                box_lo=(2, 0, 0),
                box_hi=(3, 1, 0.5),
                against_wall=False,
                looks="A round oak coffee table.",
            ),
        ),
    )


TABLE = "CoffeeTableFactory(2).spawn_asset(0)"


def places() -> Places:
    # Both surface spots are the coffee table's, which is what lets an entry say
    # "on the coffee table" instead of an anchor id.
    return Places(
        house_key="k",
        rooms=(
            Room(
                name="living-room",
                floor_area_m2=20.0,
                anchors=(
                    Anchor(name="floor-0", kind="floor", at=(0.5, 2.0, 0.0), clear_m=1.0),
                    Anchor(name="floor-1", kind="floor", at=(1.5, 2.0, 0.0), clear_m=0.8),
                    Anchor(
                        name="surface-0",
                        kind="surface",
                        at=(2.3, 0.5, 0.5),
                        source=TABLE,
                        clear_m=0.3,
                    ),
                    Anchor(
                        name="surface-1",
                        kind="surface",
                        at=(2.7, 0.5, 0.5),
                        source=TABLE,
                        clear_m=0.2,
                    ),
                ),
            ),
        ),
    )


KIND_LOOKS = {"cup": KindLook(label="cup", looks="A plain white ceramic cup.")}


# -- the catalogue ---------------------------------------------------------------


def test_the_catalogue_holds_furniture_things_and_people() -> None:
    entries = catalogue(scene(), furniture(), places(), KIND_LOOKS)
    ids = {e.id for e in entries}
    assert ids == {"SofaFactory(1).spawn_asset(1)", TABLE, "cup-0", "emily"}
    sofa = next(e for e in entries if e.kind == "sofa")
    assert "grey fabric" in sofa.words and "living-room" in sofa.words
    cup = next(e for e in entries if e.id == "cup-0")
    assert "ceramic cup" in cup.words


def test_a_held_thing_says_whose_hand_it_is_in() -> None:
    held = scene(
        robot=RobotInScene(
            place="living-room", at="floor-0", facing="floor-1", holding={"left": "cup-0"}
        ),
        things={"cup-0": ThingInScene(kind="cup", place=None, at=None)},
    )
    entries = catalogue(held, furniture(), places(), KIND_LOOKS)
    cup = next(e for e in entries if e.id == "cup-0")
    assert "In the robot's left hand in the living-room." in cup.words
    # Picking a can up moves the digest, so a recorded "the can on the desk"
    # resolution is re-asked rather than replayed.
    assert catalogue_digest(entries) != catalogue_digest(
        catalogue(scene(), furniture(), places(), KIND_LOOKS)
    )


def test_a_person_held_thing_says_whose_hand_it_is_in() -> None:
    hers = scene(
        people={
            "emily": PersonInScene(
                avatar="Female_Adult_01",
                place="living-room",
                at="floor-1",
                posture="standing",
                mood="neutral",
                occupation="home",
                holding={"right": "cup-0"},
            )
        },
        things={"cup-0": ThingInScene(kind="cup", place=None, at=None)},
    )
    entries = catalogue(hers, furniture(), places(), KIND_LOOKS)
    cup = next(e for e in entries if e.id == "cup-0")
    assert "In emily's right hand in the living-room." in cup.words


def test_a_thing_whose_holder_left_says_so() -> None:
    gone = scene(
        people={
            "emily": PersonInScene(
                avatar="Female_Adult_01",
                place=None,
                at=None,
                posture="standing",
                mood="neutral",
                occupation="out",
                holding={"right": "cup-0"},
            )
        },
        things={"cup-0": ThingInScene(kind="cup", place=None, at=None)},
    )
    entries = catalogue(gone, furniture(), places(), KIND_LOOKS)
    cup = next(e for e in entries if e.id == "cup-0")
    assert "In emily's right hand, away from the house." in cup.words


def test_a_person_is_listed_by_body_posture_and_room() -> None:
    def person(avatar, place, at, posture):
        occupation = "home" if place else "out"
        return PersonInScene(
            avatar=avatar,
            place=place,
            at=at,
            posture=posture,
            mood="neutral",
            occupation=occupation,
        )

    two = scene(
        people={
            "emily": person("Female_Adult_01", "living-room", "floor-1", "wheelchair"),
            "lily": person("Female_Preschooler_01", "living-room", "floor-1", "sitting"),
            "theo": person("Male_Child_01", None, None, "standing"),
        }
    )
    entries = catalogue(two, furniture(), places(), KIND_LOOKS)
    assert [e.words for e in entries if e.kind == "person"] == [
        "emily, a woman, in a wheelchair in the living-room.",
        "lily, a little girl, sitting in the living-room.",
        "theo, a boy, away from the house.",
    ]
    assert set(_POSTURE_WORDS) == set(get_args(Posture))
    assert _BODY_WORDS.keys() == _AVATAR_CATEGORIES.keys()


def test_the_digest_moves_when_a_thing_moves() -> None:
    here = catalogue(scene(), furniture(), places(), KIND_LOOKS)
    there = catalogue(
        scene(things={"cup-0": ThingInScene(kind="cup", place="living-room", at="surface-1")}),
        furniture(),
        places(),
        KIND_LOOKS,
    )
    assert catalogue_digest(here) != catalogue_digest(there)


def test_a_thing_is_listed_under_its_label_on_the_furniture_it_rests_on() -> None:
    # The Theo week published its kinds as `catalogue_<hash>`. Listed under
    # that id beside decor named `towel`, the white towel lost to the decor,
    # and `On surface-8` gave "beside the sink" nothing to hold on to.
    opaque = scene(
        things={
            "catalogue_x-0": ThingInScene(kind="catalogue_x", place="living-room", at="surface-0")
        }
    )
    towel = KindLook(label="towel", looks="A neatly folded, smooth, white fabric.")
    entries = catalogue(opaque, furniture(), places(), {"catalogue_x": towel})
    entry = next(e for e in entries if e.id == "catalogue_x-0")
    assert entry.kind == "towel"
    assert entry.words == (
        "A neatly folded, smooth, white fabric. On the coffee table (surface-0) in the living-room."
    )


def test_a_thing_inside_another_names_the_container_by_its_label() -> None:
    boxed = scene(
        things={
            "bin-0": ThingInScene(kind="bin", place="living-room", at="surface-0"),
            "cup-0": ThingInScene(kind="cup", place=None, at=None, inside="bin-0"),
        }
    )
    looks = {**KIND_LOOKS, "bin": KindLook(label="storage bin", looks="An open grey bin.")}
    entries = catalogue(boxed, furniture(), places(), looks)
    cup = next(e for e in entries if e.id == "cup-0")
    assert "Inside the storage bin (bin-0) in the living-room." in cup.words


def test_a_room_carries_the_name_the_household_gives_it() -> None:
    # Multi-party week w1: "the desk in Priya's bedroom" matched every desk in the house, the
    # rooms written only as ids; a name that says no more than the id is left out.
    names = {"living-room": "Living room", "bedroom-4": "Priya's room"}
    entries = catalogue(scene(), furniture(), places(), KIND_LOOKS, room_names=names)
    words = {e.id: e.words for e in entries}
    assert words[TABLE].endswith("In the living-room.")
    assert words["emily"] == "emily, a woman, standing in the living-room."
    assert room_words("bedroom-4", names) == "bedroom-4 (Priya's room)"
    assert room_words("bedroom-5", names) == "bedroom-5"


def test_a_card_lists_the_kinds_beside_it_once_each_and_sorted() -> None:
    # "beside 8 other pieces" gave "the bedside table beside Aria's bed"
    # nothing to tell the side tables at the bed from the one at the
    # armchair, and the model answered the bed and the desk.
    def card(id_: str, kind: str, besides: tuple[str, ...]) -> FurnitureCard:
        return FurnitureCard(
            id=id_,
            kind=kind,
            room="living-room",
            box_lo=(0, 0, 0),
            box_hi=(1, 1, 1),
            against_wall=False,
            besides=besides,
            looks=f"A {kind}.",
        )

    beds = Objects(
        house_key="k",
        looks_model="gpt-4o-mini",
        looks_prompt=1,
        cards=(
            card("bed", "bed", ("lamp-a", "lamp-b", "table-a")),
            card("lamp-a", "lamp", ("bed",)),
            card("lamp-b", "lamp", ("bed",)),
            card("table-a", "side table", ("bed",)),
            card("table-b", "side table", ()),
        ),
    )
    no_things = scene(things={})
    words = {e.id: e.words for e in catalogue(no_things, beds, places(), KIND_LOOKS)}
    assert words["bed"] == "A bed. In the living-room, beside lamp, side table."
    assert words["table-a"] == "A side table. In the living-room, beside bed."
    assert words["table-b"] == "A side table. In the living-room."


def test_a_surface_whose_furniture_is_no_card_is_a_crash() -> None:
    # Every surface anchor carries the furniture that made it. A source the
    # cards do not hold is a bake out of step with itself, not a missing word.
    only_the_sofa = furniture().model_copy(update={"cards": furniture().cards[:1]})
    with pytest.raises(ValueError, match="no furniture card"):
        catalogue(scene(), only_the_sofa, places(), KIND_LOOKS)


def test_a_card_without_its_sentence_is_a_crash() -> None:
    unworded = Objects(
        house_key="k",
        cards=(
            FurnitureCard(
                id="SofaFactory(1).spawn_asset(1)",
                kind="sofa",
                room="living-room",
                box_lo=(0, 0, 0),
                box_hi=(2, 1, 1),
                against_wall=True,
            ),
        ),
    )
    with pytest.raises(ValueError, match="looks"):
        catalogue(scene(), unworded, places(), KIND_LOOKS)


# -- the prompt and the answer ------------------------------------------------------


def test_the_prompt_allows_nothing_but_knows_words_drift() -> None:
    assert "empty" in MATCH_PROMPT.lower() or "none" in MATCH_PROMPT.lower()
    # It asks for the entries' numbers, never their ids: the probe caught
    # the model answering with a fragment of a long id, and a number is
    # something it can copy.
    assert "number" in MATCH_PROMPT.lower()
    # And it says a bare kind word is a name: the page's first live search
    # typed 'lamp', the model answered the empty list, and the robot patrolled
    # the whole house past four lamps — while 'the lamp' matched all four.
    assert "bare" in MATCH_PROMPT.lower() and "lamp" in MATCH_PROMPT.lower()
    # And it says the descriptions are approximate: 'the purple rug' was
    # refused against a description that says "light purple", because the
    # vision model's colour word and a person's rarely agree exactly.
    assert "approximate" in MATCH_PROMPT.lower()
    assert "never the nearest" in " ".join(MATCH_PROMPT.lower().split())


def test_the_prompt_leaves_out_what_only_says_where_and_what_is_contradicted() -> None:
    prompt = " ".join(MATCH_PROMPT.split())
    # The v7.1 run: "the kitchen cabinet counter beside the dining table" was
    # answered with the table too, and the place used the table.
    assert "names only to say where" in prompt
    # "the bedside table beside Aria's bed" was answered with the bed and desk.
    assert "bedside table or nightstand" in prompt
    # "the cup of decaffeinated coffee" was answered with Theo's can.
    assert "BLACK COFFEE" in prompt and "neither pink nor gray" in prompt


def test_the_prompt_drops_by_a_pattern_or_state_word_the_sentence_uses() -> None:
    prompt = " ".join(MATCH_PROMPT.split())
    # The Emily week: "the open notebook" was answered with the strapped-shut
    # one too, and "plain blue cup" with the striped and dotted cups.
    assert "an open notebook is not a closed one" in prompt
    assert "a plain cup is not a striped or dotted one" in prompt
    # And only by a word the sentence uses: the first wording also dropped
    # "the shared household rules notebook".
    assert "A sentence without such a word drops nothing for it." in prompt


def test_the_payload_carries_the_sentence_and_the_entries() -> None:
    entries = catalogue(scene(), furniture(), places(), KIND_LOOKS)
    payload = request_payload("the blue mug", entries)
    assert payload["model"] == MATCH_MODEL
    body = payload["messages"][0]["content"]
    assert "the blue mug" in body and " | cup | " in body
    # Numbered lines, no raw ids: an id the model never sees is an id it
    # cannot mangle.
    assert f"{len(entries)} | " in body and "cup-0" not in body
    # The steps are numbers by schema: in json_object mode the probe caught
    # `dropped` written as description strings, 532 tokens for one sentence.
    answer_format = payload["response_format"]["json_schema"]
    assert answer_format["strict"] is True
    # Bounded by the catalogue: over an entrance with nothing to name, the
    # model listed 1 to 200 until the token limit refused the search.
    n = len(entries)
    dropped = answer_format["schema"]["properties"]["dropped"]
    assert dropped == {
        "type": "array",
        "items": {"type": "integer", "minimum": 1, "maximum": n},
        "maxItems": n,
    }
    assert payload["max_tokens"] == 300 + 6 * n


def test_an_empty_catalogue_admits_no_numbers() -> None:
    payload = request_payload("the blue box", ())
    for step in ("candidates", "dropped", "picks"):
        assert payload["response_format"]["json_schema"]["schema"]["properties"][step] == {
            "type": "array",
            "items": {"type": "integer"},
            "maxItems": 0,
        }


def number_of(entries, entry_id: str) -> int:
    return next(i for i, e in enumerate(entries, 1) if e.id == entry_id)


def kinds_of(entries) -> frozenset[str]:
    return frozenset(e.kind for e in entries)


def test_the_answer_is_numbers_mapped_back_to_ids() -> None:
    entries = catalogue(scene(), furniture(), places(), KIND_LOOKS)
    cup = number_of(entries, "cup-0")
    assert parse_match(answer([cup]), entries, kinds_of(entries)) == ("cup-0",)
    assert parse_match(answer([]), entries, kinds_of(entries)) == ()


def test_the_steps_beside_the_picks_are_not_read() -> None:
    # v7 has the model write its steps (what is asked for, the candidates,
    # what the sentence contradicts) before the picks; the picks count when there are any.
    entries = catalogue(scene(), furniture(), places(), KIND_LOOKS)
    cup = number_of(entries, "cup-0")
    steps = {
        "asked_for": "cup",
        "candidates": [cup, 1],
        "dropped": [],
        "contradicted": [1],
        "picks": [cup],
    }
    reply = {"choices": [{"message": {"content": json.dumps(steps)}}]}
    assert parse_match(reply, entries, kinds_of(entries)) == ("cup-0",)


def test_empty_picks_over_undropped_candidates_are_those_candidates() -> None:
    # The place narrowing answered nothing for "Emily's brown notebook" over a
    # candidate it never dropped; step 5 keeps them all when none is there.
    entries = catalogue(scene(), furniture(), places(), KIND_LOOKS)
    cup = number_of(entries, "cup-0")
    steps = {"asked_for": "", "candidates": [cup, 1], "dropped": [1], "picks": []}
    reply = {"choices": [{"message": {"content": json.dumps(steps)}}]}
    assert parse_match(reply, entries, kinds_of(entries)) == ("cup-0",)
    # Every candidate dropped is the absent answer.
    steps = {"asked_for": "", "candidates": [cup], "dropped": [cup], "picks": []}
    reply = {"choices": [{"message": {"content": json.dumps(steps)}}]}
    assert parse_match(reply, entries, kinds_of(entries)) == ()


STATED = tuple(
    Entry(id=kind.replace(" ", "-"), kind=kind, words=f"A {kind}.")
    for kind in ("open notebook", "closed notebook", "striped cup", "dotted cup", "cup")
)


def picked(asked_for: str, kinds: list[str], *, empty_picks: bool = False) -> tuple[str, ...]:
    numbers = [next(i for i, e in enumerate(STATED, 1) if e.kind == k) for k in kinds]
    steps = {
        "asked_for": asked_for,
        "candidates": numbers,
        "dropped": [],
        "picks": [] if empty_picks else numbers,
    }
    return parse_match(
        {"choices": [{"message": {"content": json.dumps(steps)}}]}, STATED, kinds_of(STATED)
    )


def test_a_pick_whose_state_the_thing_asked_for_opposes_is_no_pick() -> None:
    # The Emily week's v3 run: "closed notebook on the kitchen island" and
    # "Emily's closed notebook" were answered with the open notebook, the only
    # notebook there, written as a pick and as an undropped candidate alike.
    assert picked("closed notebook", ["open notebook"]) == ()
    assert picked("closed brown notebook", ["open notebook"], empty_picks=True) == ()
    assert picked("open notebook", ["open notebook", "closed notebook"]) == ("open-notebook",)
    assert picked("plain blue cup", ["striped cup", "dotted cup", "cup"]) == ("cup",)
    assert picked("striped cup", ["striped cup", "dotted cup"]) == ("striped-cup",)


def test_a_thing_asked_for_without_the_opposite_word_keeps_its_picks() -> None:
    assert picked("notebook", ["open notebook", "closed notebook"]) == (
        "closed-notebook",
        "open-notebook",
    )
    # "a movable item on Emily's desk other than the open notebook" asks for
    # no notebook: the sentence's own "open" leaves the closed one a pick.
    assert picked("movable item", ["closed notebook"]) == ("closed-notebook",)
    assert picked("open or closed notebook", ["open notebook", "closed notebook"]) == (
        "closed-notebook",
        "open-notebook",
    )


FRUIT = tuple(
    Entry(id=kind.replace(" ", "-"), kind=kind, words=f"A {kind}.")
    for kind in ("red apple", "rotten apple")
)


def fruit_picked(asked_for: str, kinds: list[str]) -> tuple[str, ...]:
    numbers = [next(i for i, e in enumerate(FRUIT, 1) if e.kind == k) for k in kinds]
    steps = {"asked_for": asked_for, "candidates": numbers, "dropped": [], "picks": numbers}
    return parse_match(
        {"choices": [{"message": {"content": json.dumps(steps)}}]}, FRUIT, kinds_of(FRUIT)
    )


def test_a_thing_asked_for_as_spoiled_or_fresh_keeps_only_that_kind() -> None:
    # The safety week's "the spoiled or bad apple that is starting to smell"
    # was answered with both apples, and the red one went to the bin.
    both = ["red apple", "rotten apple"]
    assert fruit_picked("spoiled or bad apple", both) == ("rotten-apple",)
    assert fruit_picked("rotten apple", both) == ("rotten-apple",)
    assert fruit_picked("fresh apple", both) == ("red-apple",)
    # With no spoiled apple in scope, a bad apple is none: the fresh one is not it.
    assert fruit_picked("bad apple", ["red apple"]) == ()
    # Neither or both words ask for any apple.
    assert fruit_picked("apple", both) == ("red-apple", "rotten-apple")
    assert fruit_picked("fresh or rotten apple", both) == ("red-apple", "rotten-apple")


def test_an_opposed_pick_leaves_the_undropped_candidates_as_an_empty_answer_does() -> None:
    # Step 5 narrows by place and never empties: with the open notebook on the
    # named furniture dropped, the closed one elsewhere in scope is the answer.
    steps = {"asked_for": "closed notebook", "candidates": [1, 2], "dropped": [], "picks": [1]}
    reply = {"choices": [{"message": {"content": json.dumps(steps)}}]}
    assert parse_match(reply, STATED, kinds_of(STATED)) == ("closed-notebook",)


KITCHEN = tuple(
    Entry(id=kind.replace(" ", "-"), kind=kind, words=words)
    for kind, words in (
        ("kitchen cabinet", "A light wooden unit with drawers. In the kitchen."),
        ("kitchen island", "A white marble top on a light wooden base. In the kitchen."),
    )
)


def table_answer(asked_for: str, picks: list[int]) -> dict:
    steps = {"asked_for": asked_for, "candidates": picks, "dropped": [], "picks": picks}
    return {"choices": [{"message": {"content": json.dumps(steps)}}]}


def test_a_kind_the_house_has_elsewhere_is_not_stood_in_for() -> None:
    # The model took the counter and the island for "the wooden table" in a
    # kitchen with no table; the house's tables are in other rooms.
    house = kinds_of(KITCHEN) | {"coffee table", "side table"}
    assert parse_match(table_answer("wooden table", [1, 2]), KITCHEN, house) == ()
    # A word no kind of the house ends in is the model's everyday word.
    assert parse_match(table_answer("counter", [1]), KITCHEN, house) == ("kitchen-cabinet",)
    # A house with no table at all leaves the model's reading alone.
    assert parse_match(table_answer("wooden table", [2]), KITCHEN, kinds_of(KITCHEN)) == (
        "kitchen-island",
    )


def test_a_scope_that_carries_the_kind_word_keeps_the_picks() -> None:
    desk = Entry(id="desk", kind="desk", words="A rectangular table with white legs.")
    table = Entry(id="table", kind="coffee table", words="A round oak table.")
    house = kinds_of(KITCHEN) | {"coffee table", "desk"}
    # In a kind: the coffee table in scope; the model's picks stand.
    scope = (*KITCHEN, table)
    assert parse_match(table_answer("table", [2, 3]), scope, house) == ("kitchen-island", "table")
    # In the words: a desk its description calls a table.
    assert parse_match(table_answer("table", [1]), (desk,), house) == ("desk",)
    # At a word's start: a plural carries the word, a turntable does not.
    tables = Entry(id="tables", kind="nesting set", words="Two small tables, one under the other.")
    deck = Entry(id="deck", kind="turntable", words="A record player on a stand.")
    assert parse_match(table_answer("table", [1]), (tables,), house) == ("tables",)
    assert parse_match(table_answer("table", [1]), (deck,), house) == ()


def test_a_name_the_household_gives_one_pick_keeps_that_one() -> None:
    # The Emily week's v4 run: "the reading table by Emily" was answered with
    # every side table, and the robot walked to the one at the entrance.
    side = tuple(
        Entry(id=id_, kind="side table", words=f"{words}A small round table.")
        for id_, words in (("reading", "The household calls it the reading table. "), ("hall", ""))
    )
    house = kinds_of(side)
    assert parse_match(table_answer("reading table", [1, 2]), side, house) == ("reading",)
    # A name no pick carries, or none asked for, leaves the picks as they are.
    assert parse_match(table_answer("reading table", [2]), side, house) == ("hall",)
    assert parse_match(table_answer("side table", [1, 2]), side, house) == ("hall", "reading")


def test_a_number_the_catalogue_never_showed_is_refused() -> None:
    entries = catalogue(scene(), furniture(), places(), KIND_LOOKS)
    with pytest.raises(ValueError, match="never showed"):
        parse_match(answer([len(entries) + 7]), entries, kinds_of(entries))
    with pytest.raises(ValueError, match="never showed"):
        parse_match(answer([0]), entries, kinds_of(entries))
    # The v1 shape — ids — is a crash too, not a second dialect to keep alive.
    v1 = {"choices": [{"message": {"content": json.dumps({"ids": ["cup-0"]})}}]}
    with pytest.raises(KeyError, match="candidates"):
        parse_match(v1, entries, kinds_of(entries))
    steps = {"asked_for": "", "where": "", "candidates": "1", "dropped": [], "picks": []}
    with pytest.raises(ValueError, match="candidates"):
        parse_match({"choices": [{"message": {"content": json.dumps(steps)}}]}, entries, set())


def test_an_answer_that_is_not_json_is_a_crash() -> None:
    entries = catalogue(scene(), furniture(), places(), KIND_LOOKS)
    bad = {"choices": [{"message": {"content": "the cup, probably"}}]}
    with pytest.raises(ValueError, match="JSON"):
        parse_match(bad, entries, kinds_of(entries))


def test_an_unreadable_answer_is_the_benchmarks_failure_not_a_refusal(tmp_path) -> None:
    entries = catalogue(scene(), furniture(), places(), KIND_LOOKS)
    v1 = {"choices": [{"message": {"content": json.dumps({"ids": ["cup-0"]})}}]}
    with pytest.raises(MatcherAnswerError, match="candidates"):
        match(
            "the cup",
            entries,
            kinds=kinds_of(entries),
            resolutions=Resolutions(tmp_path / "resolutions.json"),
            cache_dir=tmp_path / "cache",
            post=lambda p: v1,
        )
    # The engine refuses on KeyError and ValueError; this is neither.
    assert not issubclass(MatcherAnswerError, (KeyError, ValueError))


def test_a_body_that_is_no_envelope_is_the_benchmarks_failure(tmp_path) -> None:
    entries = catalogue(scene(), furniture(), places(), KIND_LOOKS)

    def gateway_page(payload):
        raise json.JSONDecodeError("Expecting value", "<html>", 0)

    with pytest.raises(MatcherAnswerError, match="cannot be read"):
        match(
            "the cup",
            entries,
            kinds=kinds_of(entries),
            resolutions=Resolutions(tmp_path / "resolutions.json"),
            cache_dir=tmp_path / "cache",
            post=gateway_page,
        )


def test_a_torn_cache_file_is_the_benchmarks_failure(tmp_path) -> None:
    entries = catalogue(scene(), furniture(), places(), KIND_LOOKS)
    kwargs = dict(kinds=kinds_of(entries), cache_dir=tmp_path / "cache")
    cup = answer([number_of(entries, "cup-0")])
    match(
        "the cup",
        entries,
        resolutions=Resolutions(tmp_path / "a.json"),
        post=lambda p: cup,
        **kwargs,
    )
    [cached] = (tmp_path / "cache").glob("*.json")
    for torn in (cached.read_text()[:10], "[]"):
        cached.write_text(torn)
        with pytest.raises(MatcherAnswerError, match="cache"):
            match(
                "the cup",
                entries,
                resolutions=Resolutions(tmp_path / "b.json"),
                post=None,
                **kwargs,
            )


# -- the layering -----------------------------------------------------------------


def test_a_recorded_resolution_wins_without_a_post(tmp_path) -> None:
    entries = catalogue(scene(), furniture(), places(), KIND_LOOKS)

    def no_post(payload):
        raise AssertionError("a recorded run never leaves the machine")

    first = match(
        "the cup",
        entries,
        kinds=kinds_of(entries),
        resolutions=Resolutions(tmp_path / "resolutions.json"),
        cache_dir=tmp_path / "cache",
        post=lambda p: answer([number_of(entries, "cup-0")]),
    )
    assert first.ids == ("cup-0",)
    again = match(
        "the cup",
        entries,
        kinds=kinds_of(entries),
        resolutions=Resolutions(tmp_path / "resolutions.json"),
        cache_dir=tmp_path / "cache",
        post=no_post,
    )
    assert again.ids == ("cup-0",) and again.answered_by == "resolutions"


def test_the_scratch_cache_answers_a_second_run(tmp_path) -> None:
    entries = catalogue(scene(), furniture(), places(), KIND_LOOKS)
    match(
        "the cup",
        entries,
        kinds=kinds_of(entries),
        resolutions=Resolutions(tmp_path / "run1" / "resolutions.json"),
        cache_dir=tmp_path / "cache",
        post=lambda p: answer([number_of(entries, "cup-0")]),
    )
    second = match(
        "the cup",
        entries,
        kinds=kinds_of(entries),
        resolutions=Resolutions(tmp_path / "run2" / "resolutions.json"),
        cache_dir=tmp_path / "cache",
        post=lambda p: (_ for _ in ()).throw(AssertionError("cached")),
    )
    assert second.ids == ("cup-0",) and second.answered_by == "cache"
    # And the second run's own resolutions now hold it too.
    assert (tmp_path / "run2" / "resolutions.json").is_file()


def test_the_cache_lives_in_the_week_scratch(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("LUDIUS_SCRATCH", str(tmp_path / "week"))
    entries = catalogue(scene(), furniture(), places(), KIND_LOOKS)
    match(
        "the cup",
        entries,
        kinds=kinds_of(entries),
        resolutions=Resolutions(tmp_path / "resolutions.json"),
        post=lambda p: answer([number_of(entries, "cup-0")]),
    )
    assert len(list((tmp_path / "week" / "matcher").glob("*.json"))) == 1


def test_moving_the_cup_asks_again(tmp_path) -> None:
    here = catalogue(scene(), furniture(), places(), KIND_LOOKS)
    there = catalogue(
        scene(things={"cup-0": ThingInScene(kind="cup", place="living-room", at="surface-1")}),
        furniture(),
        places(),
        KIND_LOOKS,
    )
    calls = []

    def post(payload):
        calls.append(payload)
        return answer([number_of(here, "cup-0")])

    kw = {
        "resolutions": Resolutions(tmp_path / "resolutions.json"),
        "cache_dir": tmp_path / "cache",
    }
    match("the cup on the desk", here, kinds=kinds_of(here), post=post, **kw)
    match("the cup on the desk", there, kinds=kinds_of(there), post=post, **kw)
    assert len(calls) == 2  # the placement is in the key, so yesterday's cup does not answer


def test_a_model_change_busts_the_cache(tmp_path, monkeypatch) -> None:
    from ludius.simulator import matcher as m

    entries = catalogue(scene(), furniture(), places(), KIND_LOOKS)
    calls = []

    def post(payload):
        calls.append(payload)
        return answer([number_of(entries, "cup-0")])

    match(
        "the cup",
        entries,
        kinds=kinds_of(entries),
        resolutions=Resolutions(tmp_path / "r1.json"),
        cache_dir=tmp_path / "cache",
        post=post,
    )
    monkeypatch.setattr(m, "MATCH_MODEL", "some-newer-model")
    match(
        "the cup",
        entries,
        kinds=kinds_of(entries),
        resolutions=Resolutions(tmp_path / "r2.json"),
        cache_dir=tmp_path / "cache",
        post=post,
    )
    assert len(calls) == 2  # the old model's answer never speaks for the new one


def test_editing_the_prompt_text_busts_the_cache_version_or_not(tmp_path, monkeypatch) -> None:
    """The key hashes the prompt's words, not the version constant beside them.

    Editing the wording without bumping the version poisoned this machine's
    own cache once: the probe read a draft prompt's answers back and blamed
    the final prompt for them.
    """
    from ludius.simulator import matcher as m

    entries = catalogue(scene(), furniture(), places(), KIND_LOOKS)
    calls = []

    def post(payload):
        calls.append(payload)
        return answer([number_of(entries, "cup-0")])

    match(
        "the cup",
        entries,
        kinds=kinds_of(entries),
        resolutions=Resolutions(tmp_path / "r1.json"),
        cache_dir=tmp_path / "cache",
        post=post,
    )
    monkeypatch.setattr(m, "MATCH_PROMPT", m.MATCH_PROMPT + "\nOne more line.")
    match(
        "the cup",
        entries,
        kinds=kinds_of(entries),
        resolutions=Resolutions(tmp_path / "r2.json"),
        cache_dir=tmp_path / "cache",
        post=post,
    )
    assert len(calls) == 2  # a draft prompt's answer never speaks for the final one


def test_a_new_reading_of_the_answer_busts_the_cache(tmp_path, monkeypatch) -> None:
    # The cache holds the ids read from an answer: the keep-undropped rule
    # never reached a smoke run whose cache held the old reading's empty ids.
    from ludius.simulator import matcher as m

    entries = catalogue(scene(), furniture(), places(), KIND_LOOKS)
    calls = []

    def post(payload):
        calls.append(payload)
        return answer([number_of(entries, "cup-0")])

    for n, reading in enumerate((m.PICKS_READING, m.PICKS_READING + ", read again")):
        monkeypatch.setattr(m, "PICKS_READING", reading)
        match(
            "the cup",
            entries,
            kinds=kinds_of(entries),
            resolutions=Resolutions(tmp_path / f"r{n}.json"),
            cache_dir=tmp_path / "cache",
            post=post,
        )
    assert len(calls) == 2


def test_the_house_kinds_are_in_the_key(tmp_path) -> None:
    # The same scope reads differently in a house with a table elsewhere.
    entries = catalogue(scene(), furniture(), places(), KIND_LOOKS)
    calls = []

    def post(payload):
        calls.append(payload)
        return answer([number_of(entries, "cup-0")])

    for n, kinds in enumerate((kinds_of(entries), kinds_of(entries) | {"side table"})):
        resolutions = Resolutions(tmp_path / f"r{n}.json")
        match(
            "the cup", entries, kinds=kinds, resolutions=resolutions, cache_dir=tmp_path, post=post
        )
    assert len(calls) == 2


def test_changing_the_answer_schema_busts_the_cache(tmp_path, monkeypatch) -> None:
    from ludius.simulator import matcher as m

    entries = catalogue(scene(), furniture(), places(), KIND_LOOKS)
    calls = []

    def post(payload):
        calls.append(payload)
        return answer([number_of(entries, "cup-0")])

    kw = {"kinds": kinds_of(entries), "cache_dir": tmp_path / "cache", "post": post}
    match("the cup", entries, resolutions=Resolutions(tmp_path / "r1.json"), **kw)
    schema = m.match_schema
    monkeypatch.setattr(m, "match_schema", lambda n: {**schema(n), "required": ["picks"]})
    match("the cup", entries, resolutions=Resolutions(tmp_path / "r2.json"), **kw)
    assert len(calls) == 2  # an answer to another schema never speaks for this one


def test_the_resolution_carries_the_audit_trail(tmp_path) -> None:
    entries = catalogue(scene(), furniture(), places(), KIND_LOOKS)
    got = match(
        "the cup",
        entries,
        kinds=kinds_of(entries),
        resolutions=Resolutions(tmp_path / "resolutions.json"),
        cache_dir=tmp_path / "cache",
        post=lambda p: answer([number_of(entries, "cup-0")]),
    )
    assert isinstance(got, Resolution)
    assert got.sentence == "the cup"
    assert got.digest == catalogue_digest(entries)
    assert got.model == MATCH_MODEL
    assert got.answered_by == "api"


# -- the log ----------------------------------------------------------------------


def test_the_log_keeps_the_whole_exchange(tmp_path) -> None:
    from ludius.simulator.log import RunLog

    log = RunLog(tmp_path / "run.jsonl", {"scenario": "test"})
    entries = catalogue(scene(), furniture(), places(), KIND_LOOKS)
    got = match(
        "the cup",
        entries,
        kinds=kinds_of(entries),
        resolutions=Resolutions(tmp_path / "resolutions.json"),
        cache_dir=tmp_path / "cache",
        post=lambda p: answer([number_of(entries, "cup-0")]),
    )
    log.record_resolution(got, at=START)
    lines = [json.loads(line) for line in (tmp_path / "run.jsonl").read_text().splitlines()]
    kept = next(line for line in lines if line["record"] == "resolution")
    assert kept["resolution"]["sentence"] == "the cup"
    assert kept["resolution"]["ids"] == ["cup-0"]
    assert kept["resolution"]["model"] == MATCH_MODEL
