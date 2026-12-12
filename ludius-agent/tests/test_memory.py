"""The robot's memory of the earlier scenes: written before an episode, searched during it.

mem0 decides what to keep and what to reword. These pin what is ours around
it, with a stand-in store and a stand-in embedder: the conversation it is
shown, the two dates a memory carries, the cache a later episode writes on
from, the answers its model seat refuses, and the order a lookup answers in.
"""

import json
import math
from pathlib import Path
from typing import ClassVar

import pytest

from ludius_agent import binding as b
from ludius_agent.memory import recall as r
from ludius_agent.memory import write as w


def scene(on, text):
    return {
        "on": on,
        "at": "07:00",
        "place": "Emily's room",
        "turns": [
            {"speaker": "Emily", "kind": "say", "text": text},
            {"speaker": "Robot", "kind": "action", "text": "I nod."},
        ],
    }


MON = scene("2026-08-24", "I drink oat milk.")
TUE = scene("2026-08-25", "Actually, I drink soy milk now.")
WED = scene("2026-08-26", "My exam is on Friday.")


def model(name="writer"):
    return b.Model(
        "openai_responses", name, 100000, 8000, "medium", False, "none", "k", "http://model.test/v1"
    )


class Store:
    """mem0's store as `write` drives it, kept in one file under the store's path
    so a copied store is a copied past. A scene about a drink rewrites the
    drink memory once one exists; anything else is a new memory."""

    adds: ClassVar[list[str]] = []

    def __init__(self, path):
        self.file = path / "rows.json"
        self.rows = json.loads(self.file.read_text()) if self.file.is_file() else {}

    def add(self, messages, user_id, infer):
        assert user_id == w.USER and infer
        text = messages[0]["content"]
        Store.adds.append(text)
        said = text.splitlines()[1].removeprefix("Emily: ")
        drink = next((i for i, t in self.rows.items() if "milk" in t), None)
        if "milk" in said and drink is not None:
            self.rows[drink] = said
            change = {"event": "UPDATE", "id": drink, "memory": said}
        else:
            new = f"m{len(self.rows) + 1}"
            self.rows[new] = said
            change = {"event": "ADD", "id": new, "memory": said}
        self.file.write_text(json.dumps(self.rows))
        return {"results": [change, {"event": "NONE", "id": "x", "memory": "-"}]}

    def get_all(self, user_id, limit):
        rows = [{"id": i, "memory": t} for i, t in self.rows.items()]
        return {"results": rows[:limit]}


@pytest.fixture
def store(monkeypatch):
    Store.adds = []
    monkeypatch.setattr(w, "_open", lambda path, writer: (Store(path), lambda: None))
    return Store


def written(tmp_path, scenes, name="episode", writer="writer"):
    # A worker writes once and removes its own mem0 folder; this process writes again.
    Path(w.MEM0_DIR).mkdir(exist_ok=True)
    payload = {
        "model": vars(model(writer)),
        "scenes": scenes,
        "cache": str(tmp_path / "cache"),
        "work": str(tmp_path / name),
    }
    return w.write(json.loads(json.dumps(payload)))


def test_a_scene_is_one_conversation_headed_by_its_day_time_and_place():
    assert w.conversation(MON) == (
        "Date: Monday 2026-08-24, 07:00, Emily's room\n"
        "Emily: I drink oat milk.\n"
        "Robot: (action) I nod."
    )


def test_a_story_is_what_had_happened_and_told_by_no_one():
    told = {**MON, "turns": [{"kind": "story", "text": "Emily had skipped breakfast."}]}
    assert w.conversation(told) == (
        "Date: Monday 2026-08-24, 07:00, Emily's room\nWhat happened: Emily had skipped breakfast."
    )


def test_a_rewritten_memory_keeps_the_day_it_was_first_learned(tmp_path, store):
    result = written(tmp_path, [MON, TUE, WED])
    assert result["resumed_at"] == 0
    assert result["memories"] == [
        {
            "id": "m1",
            "text": "Actually, I drink soy milk now.",
            "learned_on": "2026-08-24",
            "updated_on": "2026-08-25",
        },
        {"id": "m2", "text": "My exam is on Friday.", "learned_on": "2026-08-26"},
    ]
    log = [json.loads(line) for line in (tmp_path / "episode" / w.WRITES).read_text().splitlines()]
    assert [line["scene"] for line in log] == [0, 1, 2]
    assert [c["event"] for c in log[1]["writes"]] == ["UPDATE"]


def test_a_later_episode_writes_on_from_the_longest_past_it_shares(tmp_path, store):
    first = written(tmp_path, [MON, TUE], name="tuesday")
    store.adds = []
    later = written(tmp_path, [MON, TUE, WED], name="wednesday")
    assert later["resumed_at"] == 2 and len(store.adds) == 1
    assert later["memories"][: len(first["memories"])] == first["memories"]
    store.adds = []
    again = written(tmp_path, [MON, TUE, WED], name="rerun")
    assert again == {**later, "resumed_at": 3} and not store.adds


def test_local_store_reopens_with_telemetry_disabled(tmp_path, monkeypatch):
    monkeypatch.setattr("mem0.memory.main.EmbedderFactory.create", lambda *args: object())
    for _ in range(2):
        local, close = w._open(tmp_path, w.Writer(model()))
        try:
            assert w._held(local) == []
        finally:
            close()


def test_a_write_removes_its_own_mem0_folder_and_leaves_the_users_alone(tmp_path, store):
    assert w.MEM0_DIR.startswith(__import__("tempfile").gettempdir())
    assert __import__("os").environ["MEM0_DIR"] == w.MEM0_DIR
    written(tmp_path, [MON])
    assert not Path(w.MEM0_DIR).exists()


def test_another_memory_model_shares_no_past(tmp_path, store):
    written(tmp_path, [MON, TUE], name="one")
    assert written(tmp_path, [MON, TUE], name="two", writer="other")["resumed_at"] == 0


def test_the_first_episode_remembers_nothing_and_still_publishes_its_past(tmp_path, store):
    assert written(tmp_path, [])["memories"] == []
    assert written(tmp_path, [], name="again")["resumed_at"] == 0


def test_a_change_to_a_memory_never_added_is_refused(tmp_path, store, monkeypatch):
    def rogue(self, messages, user_id, infer):
        return {"results": [{"event": "UPDATE", "id": "ghost", "memory": "?"}]}

    monkeypatch.setattr(Store, "add", rogue)
    with pytest.raises(ValueError, match="unknown memory"):
        written(tmp_path, [MON])


def answering(monkeypatch, text):
    asked = []

    def complete(payload):
        asked.append(payload)
        return {"content": [{"type": "text", "text": text}], "usage": {}}

    monkeypatch.setattr(w, "complete", complete)
    return asked


EXTRACT = [{"role": "system", "content": "facts"}, {"role": "user", "content": "Input: x"}]
RECONCILE = [{"role": "user", "content": "memories and facts"}]


def test_the_model_seat_asks_the_memory_model_and_returns_its_answer(monkeypatch):
    asked = answering(monkeypatch, '{"facts": ["Emily drinks oat milk."]}')
    writer = w.Writer(model())
    assert writer.generate_response(EXTRACT) == '{"facts": ["Emily drinks oat milk."]}'
    assert asked[0]["system"] == "facts"
    assert asked[0]["messages"] == [
        {"role": "user", "content": [{"type": "text", "text": "Input: x"}]}
    ]
    assert asked[0]["model"]["name"] == "writer" and asked[0]["tools"] == []


@pytest.mark.parametrize(
    ("messages", "answer"),
    [
        (EXTRACT, "not json"),
        (EXTRACT, '{"facts": "one"}'),
        (EXTRACT, '{"facts": [" "]}'),
        (RECONCILE, '{"memory": [{"event": "UPDATE", "id": "0", "text": "x"}]}'),
        (RECONCILE, '{"memory": [{"event": "MERGE", "id": "0", "text": "x"}]}'),
        (RECONCILE, '{"facts": []}'),
    ],
)
def test_an_answer_mem0_would_swallow_aborts_the_write(monkeypatch, messages, answer):
    answering(monkeypatch, answer)
    with pytest.raises(w.Abort) as raised:
        w.Writer(model()).generate_response(messages)
    assert isinstance(raised.value.__cause__, ValueError)


def test_a_reconciliation_may_name_only_the_memories_it_was_shown(monkeypatch):
    answering(monkeypatch, '{"memory": [{"event": "UPDATE", "id": "1", "text": "x"}]}')
    writer = w.Writer(model())
    writer.seen.update({"uuid-a": None, "uuid-b": None})
    writer.generate_response(RECONCILE)
    answering(monkeypatch, '{"memory": [{"event": "UPDATE", "id": "2", "text": "x"}]}')
    with pytest.raises(w.Abort):
        writer.generate_response(RECONCILE)


@pytest.mark.parametrize(
    ("events", "valid"),
    [
        (["NONE", "NONE"], True),
        (["UPDATE", "NONE"], True),
        (["NONE", "UPDATE"], True),
        (["UPDATE", "UPDATE"], False),
        (["UPDATE", "DELETE"], False),
        (["DELETE", "UPDATE"], False),
    ],
)
def test_only_mutations_must_have_unique_targets(monkeypatch, events, valid):
    answer = json.dumps({"memory": [{"event": event, "id": "0", "text": "x"} for event in events]})
    answering(monkeypatch, answer)
    writer = w.Writer(model())
    writer.seen["uuid-a"] = None
    if valid:
        assert writer.generate_response(RECONCILE) == answer
    else:
        with pytest.raises(w.Abort):
            writer.generate_response(RECONCILE)


def test_noop_still_rejects_an_unknown_id(monkeypatch):
    answering(monkeypatch, '{"memory": [{"event": "NONE", "id": "1", "text": "x"}]}')
    writer = w.Writer(model())
    writer.seen["uuid-a"] = None
    with pytest.raises(w.Abort):
        writer.generate_response(RECONCILE)


class Embedder:
    """Unit vectors whose cosine to the query is the score a test names."""

    scores: ClassVar[dict[str, float]] = {}

    def __init__(self, name):
        assert name == "BAAI/bge-small-en-v1.5"

    def embed(self, texts):
        for text in texts:
            score = self.scores.get(text, 1.0)
            yield [score, math.sqrt(1 - score * score)]


def test_a_lookup_is_the_five_most_similar_then_the_most_recent_of_the_rest(monkeypatch):
    older = [{"id": f"o{n}", "text": f"older {n}", "learned_on": "2026-08-20"} for n in range(12)]
    newest = [{"id": f"r{n}", "text": f"newest {n}", "learned_on": "2026-08-24"} for n in range(3)]
    # Every older memory is more similar than every newest-day one.
    Embedder.scores = {m["text"]: 0.9 - 0.01 * i for i, m in enumerate([*older, *newest])}
    monkeypatch.setattr(r, "TextEmbedding", Embedder)
    found = r.Recall([*older, *newest])("anything")
    assert [f["text"] for f in found] == [
        *(f"older {n}" for n in range(r.SIMILAR)),
        "newest 0",
        "newest 1",
        "newest 2",
        "older 5",
        "older 6",
    ]
    assert found[0] == {"text": "older 0", "learned_on": "2026-08-20"}


def test_the_first_episode_finds_nothing_and_loads_no_embedder(monkeypatch):
    monkeypatch.setattr(r, "TextEmbedding", None)
    assert r.Recall([])("anything") == []


def test_a_blank_lookup_is_refused(monkeypatch):
    monkeypatch.setattr(r, "TextEmbedding", Embedder)
    with pytest.raises(ValueError, match="blank"):
        r.Recall([{"id": "m", "text": "x", "learned_on": "2026-08-24"}])(" ")
