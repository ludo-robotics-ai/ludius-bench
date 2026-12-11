"""Writing the robot's memory from the week's earlier scenes, in an owned worker.

Run as `binding.run_owned("ludius_agent.memory.write:write", ...)`: mem0 runs
its own threads and makes model calls, and only a process stops with all of
them. The parent owns the one deadline; this child owns the store, the model
client and the cache entry it publishes.

mem0 is shown each scene in run order, as one conversation headed by its day,
time and place, and decides what to add, reword or delete (`prompts.py`
steers it). The two dates stay here and not with mem0: it stamps a rewrite
with whatever it was handed, and the day a fact was first learned has to
survive the fact being reworded.

An episode's past is every scene before it, so a later episode's past starts
with an earlier one's. The store as it stood after a past is kept under the
past's digest in the run's cache, and the next episode writes on from the
longest past it shares instead of from nothing. Every scene written is a line
of the episode's `writes.jsonl`, readable while it runs; the store itself is
kept once, in the cache.

The pinned mem0 turns a failed model call or store write into an empty,
successful one (`except Exception` around both). Its seats here raise `Abort`,
which those handlers cannot catch, and the cause is raised at the boundary.
"""

from __future__ import annotations

import errno
import os
import tempfile

# mem0 opens a store of its own under MEM0_DIR (~/.mem0 by default) and locks it while
# it is open, so a second mem0 process on the host fails to open it (another run
# holding it once stopped six episodes' writes). Read at mem0's import; this
# worker's own, removed when its write ends.
os.environ["MEM0_DIR"] = tempfile.mkdtemp(prefix="ludius-eval-mem0-")
os.environ["MEM0_TELEMETRY"] = "False"

import hashlib
import json
import shutil
import uuid
from dataclasses import asdict
from pathlib import Path

from mem0 import Memory as Mem0

from ludius_agent.binding import Model, complete
from ludius_agent.memory import EMBEDDER, conversation
from ludius_agent.memory.prompts import FACTS, UPDATE

MEM0_DIR = os.environ["MEM0_DIR"]
ENGINE = "mem0ai==1.0.1"
USER = "robot"
# mem0 builds its own chat client from config; this provider builds one without
# a key, and the seat is replaced by `Writer` before anything is asked.
NO_MODEL = {"provider": "lmstudio", "config": {}}
MEMORIES = "memories.jsonl"
WRITES = "writes.jsonl"


class Abort(BaseException):
    """Crosses mem0's `except Exception`; translated back at `write`."""


def strict(call):
    def invoke(*args, **kwargs):
        try:
            return call(*args, **kwargs)
        except Exception as error:
            raise Abort() from error

    return invoke


class Strict:
    def __init__(self, value):
        self.value = value

    def __getattr__(self, name):
        value = getattr(self.value, name)
        return strict(value) if callable(value) else value


class Writer:
    """mem0's model seat, filled with the run's memory model.

    Extraction answers `{"facts": [...]}`; reconciliation answers
    `{"memory": [...]}` whose ids are the positions mem0 gave the memories its
    searches found (`seen`, in the order found). Anything else is refused.
    """

    def __init__(self, model: Model):
        self.model = model
        self.seen: dict[str, None] = {}

    @strict
    def generate_response(self, messages, response_format=None, **_):
        extracting = len(messages) == 2 and messages[0]["role"] == "system"
        if extracting:
            self.seen.clear()
        result = complete(
            {
                "model": asdict(self.model),
                "messages": [
                    {"role": m["role"], "content": [{"type": "text", "text": m["content"]}]}
                    for m in messages
                    if m["role"] != "system"
                ],
                "system": "\n".join(m["content"] for m in messages if m["role"] == "system"),
                "tools": [],
            }
        )
        text = "\n".join(block["text"] for block in result["content"] if block["type"] == "text")
        value = json.loads(text)
        if extracting:
            if (
                type(value) is not dict
                or set(value) != {"facts"}
                or type(value["facts"]) is not list
            ):
                raise ValueError("an extraction answers {'facts': [...]}")
            for fact in value["facts"]:
                _text(fact)
            return text
        if type(value) is not dict or set(value) != {"memory"} or type(value["memory"]) is not list:
            raise ValueError("a reconciliation answers {'memory': [...]}")
        known = {str(i) for i in range(len(self.seen))}
        targets = set()
        for action in value["memory"]:
            if type(action) is not dict or action.get("event") not in {
                "ADD",
                "UPDATE",
                "DELETE",
                "NONE",
            }:
                raise ValueError(f"not a memory action: {action!r}")
            _text(action.get("text"))
            if action["event"] != "ADD":
                if action.get("id") not in known or (
                    action["event"] != "NONE" and action["id"] in targets
                ):
                    raise ValueError(f"{action['event']} names no memory it was shown once")
                if action["event"] != "NONE":
                    targets.add(action["id"])
        return text


def _text(text) -> None:
    if not isinstance(text, str) or not text.strip():
        raise ValueError("a memory is a sentence, not blank")


def identity(model: Model) -> dict:
    """What decides what is written: two runs that agree here may share a cache."""
    return {
        "engine": ENGINE,
        "embedder": EMBEDDER["model"],
        "prompts_sha256": hashlib.sha256((FACTS + UPDATE).encode()).hexdigest(),
        "model": {
            key: value
            for key, value in model.resolved_config.items()
            if key in ("provider", "name", "base_url", "reasoning_effort", "max_tokens")
        },
    }


def digests(decided: dict, scenes: list[dict]) -> list[str]:
    """The digest of every past these scenes start with, the empty one first."""
    digest = hashlib.sha256(json.dumps(decided, sort_keys=True).encode()).hexdigest()
    found = [digest]
    for scene in scenes:
        line = json.dumps(scene, sort_keys=True, ensure_ascii=False)
        digest = hashlib.sha256((digest + line).encode()).hexdigest()
        found.append(digest)
    return found


def _held(store) -> list[tuple[str, str]]:
    # mem0's get_all defaults to 100 and exposes no continuation cursor.
    # A full page is not evidence that we reached the end of the store.
    limit = 100
    while True:
        rows = store.get_all(user_id=USER, limit=limit)["results"]
        if len(rows) < limit:
            return [(m["id"], m["memory"]) for m in rows]
        limit *= 2


def _open(path: Path, writer: Writer):
    store = Mem0.from_config(
        {
            "llm": NO_MODEL,
            "embedder": {"provider": "fastembed", "config": EMBEDDER},
            "vector_store": {
                "provider": "qdrant",
                "config": {
                    "path": str(path / "qdrant"),
                    "collection_name": "memory",
                    "embedding_model_dims": EMBEDDER["embedding_dims"],
                    # Without it the pinned adapter deletes the path on open, and a
                    # cached past would reopen empty.
                    "on_disk": True,
                },
            },
            "history_db_path": str(path / "history.db"),
            "custom_fact_extraction_prompt": FACTS,
            "custom_update_memory_prompt": UPDATE,
        }
    )
    vectors, db, own = store.vector_store, store.db, store._telemetry_vector_store

    def close() -> None:
        vectors.client.close()
        own.client.close()
        db.close()

    found = vectors.search

    @strict
    def search(*args, **kwargs):
        results = found(*args, **kwargs)
        for result in results:
            writer.seen[result.id] = None
        return results

    vectors.search = search
    store.llm = writer
    store.vector_store = Strict(vectors)
    store.embedding_model = Strict(store.embedding_model)
    store.db = Strict(db)
    return store, close


def write(payload: dict) -> dict:
    model = Model(**payload["model"])
    scenes, cache, work = payload["scenes"], Path(payload["cache"]), Path(payload["work"])
    decided = identity(model)
    keys = digests(decided, scenes)
    start = max(
        (k for k, key in enumerate(keys) if (cache / key / MEMORIES).is_file()), default=None
    )
    rows: list[dict] = []
    if start is None:
        (work / "store").mkdir(parents=True)
    else:
        shutil.copytree(cache / keys[start] / "store", work / "store")
        rows = [
            json.loads(line) for line in (cache / keys[start] / MEMORIES).read_text().splitlines()
        ]
    writer = Writer(model)
    store, close = _open(work / "store", writer)
    try:
        if dict(_held(store)) != {row["id"]: row["text"] for row in rows}:
            raise ValueError(f"the cached past {keys[start]} disagrees with its memories")
        learned = {row["id"]: row["learned_on"] for row in rows}
        updated = {row["id"]: row["updated_on"] for row in rows if "updated_on" in row}
        with (work / WRITES).open("a") as log:
            for index in range(start or 0, len(scenes)):
                scene = scenes[index]
                answer = store.add(
                    [{"role": "user", "content": conversation(scene)}], user_id=USER, infer=True
                )
                changes = [c for c in answer["results"] if c["event"] != "NONE"]
                for change in changes:
                    if change["event"] == "ADD":
                        learned[change["id"]] = scene["on"]
                    elif change["id"] not in learned:
                        raise ValueError(f"mem0 reports {change['event']} of an unknown memory")
                    elif change["event"] == "UPDATE":
                        updated[change["id"]] = scene["on"]
                log.write(json.dumps({"scene": index, "on": scene["on"], "writes": changes}) + "\n")
                log.flush()
        rows = [
            {
                "id": i,
                "text": text,
                "learned_on": learned[i],
                **({"updated_on": updated[i]} if i in updated else {}),
            }
            for i, text in _held(store)
        ]
    except Abort as error:
        raise error.__cause__ from None
    finally:
        close()
        shutil.rmtree(MEM0_DIR)
    if start != len(scenes):
        cache.mkdir(parents=True, exist_ok=True)
        staging = cache / f".{uuid.uuid4().hex}"
        shutil.copytree(work / "store", staging / "store")
        (staging / MEMORIES).write_text("".join(json.dumps(row) + "\n" for row in rows))
        try:
            staging.rename(cache / keys[-1])
        except OSError as error:
            if error.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                raise
            # Another run published this past first; its entry is kept.
            shutil.rmtree(staging)
    # The cache holds the store under its past; the episode keeps what it wrote.
    shutil.rmtree(work / "store")
    return {"memories": rows, "identity": decided, "resumed_at": start or 0}
