"""Fold an older complete prefix into a bounded model-generated summary."""

from __future__ import annotations

import math
import time

from ..record import Line, Text, Transcript
from .model import Model, as_words, ask


class ModelCompactor:
    """Folds the older half of the transcript, landing on a line a template allows."""

    def __init__(
        self,
        model: Model,
        *,
        system: str,
        threshold: float = 0.7,
        hard_limit: float = 0.9,
    ) -> None:
        if (
            not math.isfinite(threshold)
            or not math.isfinite(hard_limit)
            or not 0 < threshold < hard_limit <= 1
        ):
            raise ValueError("compaction requires 0 < threshold < hard_limit <= 1")
        if not system.strip():
            raise ValueError("compaction system prompt must not be empty")
        self.model = model
        self.threshold = threshold
        self.hard_limit = hard_limit
        self.system = system

    def cut(self, transcript: Transcript, whole_transcript: Transcript) -> int:
        """How many lines to fold: the older half, moved on to the next line that
        does not answer a call.

        `whole_transcript` goes unread here. This one folds what the model reads, summary and
        all, so the second compaction stands for the first: the account grows
        shorter with each fold rather than starting over from a session that only
        gets longer.

        The loop refuses a cut that leaves a `tool` line first, since that line
        would be torn from the call it answers: so this goes looking for the
        nearest line that is not one, rather than handing over what will be
        refused. There is always one after a long run of calls: the assistant line
        that made the next batch.

        When every such line is behind the halfway point, it folds as much as is
        legal instead of half, which is all anything could do: what is left is a
        run of results whose calls cannot be folded away from them. The loop never
        asks in that state: it asks on taking a decision in, so the last line is
        always the assistant's: but `cut` is a contract of its own and answers for
        itself.
        """
        keepable = [i for i in range(1, len(transcript)) if transcript[i].role != "tool"]
        if not keepable:
            return 0  # everything after the front answers a call; the loop says so
        later = [i for i in keepable if i >= len(transcript) // 2]
        return later[0] if later else keepable[-1]

    async def summarize(self, prefix: Transcript, whole_transcript: Transcript) -> Line:
        """One user line for all of them, and it stands where they stood.

        `whole_transcript` goes unread, for the reason `cut` gives: what is summarised is the
        folded view, which is what keeps a night's worth of session bounded.
        """
        deadline = time.monotonic() + self.model.operation_timeout
        if not prefix:
            raise ValueError("cannot summarize an empty prefix")
        said = await ask(
            self.model,
            messages=[{"role": "user", "content": [{"type": "text", "text": as_words(prefix)}]}],
            system=self.system,
            deadline=deadline,
        )
        text = "\n".join(b["text"] for b in said["content"] if b.get("type") == "text").strip()
        if not text:
            raise ValueError("the model summarised the past as nothing")
        if time.monotonic() >= deadline:
            raise TimeoutError("compaction deadline expired during decoding")
        return Line(
            role="user",
            parts=(Text(f"Earlier in this conversation:\n{text}"),),
            source_seq=prefix[0].source_seq,
        )
