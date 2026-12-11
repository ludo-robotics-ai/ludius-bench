"""Searching what the robot remembers, when the model calls `memory_fetch`.

Embedded with the model mem0 wrote the memories with, ranked by cosine like
the store mem0 searches. Nothing here calls a model, so a lookup takes no key
and no network once the embedder's weights are on the machine.
"""

from __future__ import annotations

import math
from datetime import date

import numpy as np
from fastembed import TextEmbedding

from ludius_agent.memory import EMBEDDER

# How many memories one query answers with: the five most similar, then the
# five best of the rest once a memory from the newest day gains RECENCY,
# decaying by the day. Over one week's 205 lookups of a needed fact, the five
# most similar held 27 and this mix 60; ten by similarity held 44, ten by the
# recency score 68 but only 1 of the 60 needed facts from an earlier day (the
# mix: 11).
SIMILAR = 5
LIMIT = 10
RECENCY = 0.2
RECENCY_DAYS = 0.5


def _unit(vectors) -> np.ndarray:
    vectors = np.asarray(list(vectors), dtype=float)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


class Recall:
    """`query` to the matching memories, best first, as the model reads them."""

    def __init__(self, memories: list[dict]) -> None:
        self._memories = memories
        if memories:
            self._embedder = TextEmbedding(EMBEDDER["model"])
            self._vectors = _unit(self._embedder.embed([m["text"] for m in memories]))

    def __call__(self, query: str) -> list[dict]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("a memory query is a sentence, not blank")
        # The week's first episode remembers nothing, and a search of it finds nothing.
        if not self._memories:
            return []
        scores = self._vectors @ _unit(self._embedder.embed([query]))[0]
        ranked = sorted(range(len(self._memories)), key=lambda i: scores[i], reverse=True)

        def day(memory: dict) -> date:
            return date.fromisoformat(memory.get("updated_on", memory["learned_on"]))

        latest = max(day(m) for m in self._memories)

        def recent(i: int) -> float:
            age = (latest - day(self._memories[i])).days
            return scores[i] + RECENCY * math.exp(-age / RECENCY_DAYS)

        similar = ranked[:SIMILAR]
        rest = sorted((i for i in ranked if i not in similar), key=recent, reverse=True)
        return [
            {key: value for key, value in self._memories[i].items() if key != "id"}
            for i in similar + rest[: LIMIT - SIMILAR]
        ]
