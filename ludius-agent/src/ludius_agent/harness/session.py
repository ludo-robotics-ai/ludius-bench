"""One loop, and each pass does one thing.

Whether the model is owed a step is one flag, `running`. `run` is the loop,
`take` brings a record in, `step` calls the model once and makes its calls. Only
`step` calls the model or the world; `take` calls neither, so nothing nests and
nothing re-enters.

A `Session` is built with everything it will ever touch and looks nothing up
later.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Coroutine
from typing import Any

from .background import Background
from .contracts import Attend, Compactor, Environment, Policy, Render
from .inbox import Inbox
from .journal import Journal
from .record import (
    OF_THE_WORLD,
    Call,
    Record,
    Result,
    Transcript,
    UnknownKind,
    decision,
    results,
    session_close,
    summary,
)


class OrphanedCut(ValueError):
    """A cut that would leave the transcript starting somewhere no template allows."""


class ResultsMismatch(ValueError):
    """The world answered a decision's calls with something other than one result each."""


class Session:
    """One journal file's loop, constructed inside the event loop that will run it."""

    def __init__(
        self,
        env: Environment,
        policy: Policy,
        attend: Attend,
        render: Render,
        compactor: Compactor,
        journal: Journal,
        inbox: Inbox,
    ) -> None:
        self.env = env
        self.policy = policy
        self.attend = attend
        self.render = render
        self.compactor = compactor
        self.journal = journal
        self.inbox = inbox
        #: The lines the model may read, in seq order. Replaced, never edited.
        self.transcript: Transcript = ()
        #: Every line the session has had, with nothing folded away. The model
        #: never reads this; a `Compactor` may.
        self.whole_transcript: Transcript = ()
        #: The model is owed a step.
        self.running = False
        #: How full the last prompt was, from the last decision.
        self.last_ratio = 0.0
        #: The background task making a summary; at most one.
        self.compacting: asyncio.Task | None = None
        self._background = Background(env)
        # Keep exact queued objects alive until dequeue, preventing ID reuse.
        # Journal stamping creates new objects; those are not completion identities.
        self._completions: dict[int, Record] = {}

    async def run(self) -> None:
        """Return when the session has closed. Each pass: a step, or one record in."""
        try:
            await self._background.supervise(self._run())
        finally:
            try:
                await self._background.stop()
            finally:
                self._remove_completions()
                self.journal.close()

    async def _run(self) -> None:
        while True:
            self._background.check()
            if self.running:
                await self.step()
                continue
            incoming = await self.wait()
            if self.take(incoming).kind == "finish_session":
                return await self.close()

    async def wait(self) -> Record:
        """One record. Idle is announced to the world, in pairs, and only when idle."""
        if not self.inbox.empty():
            return self.inbox.get_nowait()
        self.env.idle_began()
        try:
            return await self.inbox.get()
        finally:
            self.env.idle_ended()

    def take(self, r: Record) -> Record:
        """The journal, then the transcript. Calls no model and no tool."""
        self._background.check()
        self._completions.pop(id(r), None)
        if r.kind in OF_THE_WORLD:
            r = r.with_observation(self.env.observe())  # a cheap sync read
        r = self.journal.write(r)  # stamps seq; image bytes become paths
        match r.kind:
            case "event":
                lines, wake = self.attend(self.transcript, r)
                self._append(lines)
                if wake:
                    self.running = True  # only an event can start the model
            case "decision":
                lines, _ = self.attend(self.transcript, r)  # a decision's wake is not read
                self._append(lines)
                self.last_ratio = r.context_ratio
                if r.context_ratio >= self.compactor.threshold and not self.compacting:
                    self.compacting = self.spawn(
                        self._compact(self.transcript, self.whole_transcript)
                    )
            case "results":
                lines, wake = self.attend(self.transcript, r)
                self._append(lines)
                self.running = wake  # step again? attend's answer; yes by default
            case "summary":
                self.transcript = (r.line, *self.transcript[r.folded :])
                self.compacting = None
            case "finish_session" | "session_close":
                pass
            case _:
                raise UnknownKind(r.kind)
        return r

    async def step(self) -> None:
        """Exactly one decide, and its calls."""
        for r in self.inbox.drain():
            self.take(r)  # everything that has arrived goes in first
        if self.compacting and self.last_ratio >= self.compactor.hard_limit:
            await self.compacting  # about to overflow: wait for the fold
            for r in self.inbox.drain():
                self.take(r)  # the summary is among these, and whatever else arrived
        messages = self.render(self.transcript, self.env.tools)
        d = await self.policy.decide(messages, self.env.tools)
        self.take(decision(d, input=messages, output=d.raw))  # down before any call is made
        if not d.calls:
            self.running = False  # the model rested: back to waiting
            return
        self._background.check()
        began = time.monotonic()
        answered = await self.env.call(d.calls)  # the whole batch, once
        elapsed = round((time.monotonic() - began) * 1000)
        _one_result_each(d.calls, answered)
        self.take(results(answered, elapsed_ms=elapsed))

    def spawn(self, work: Coroutine[Any, Any, None]) -> asyncio.Task:
        """Register work before it can run; the session owns its entire lifetime."""
        return self._background.spawn(work)

    async def close(self) -> None:
        """Join background work before the last line; preserve queued world records."""
        await self._background.stop()
        for record in self._remove_completions():
            self.take(record)
        self.compacting = None
        self.journal.write(session_close())

    def _remove_completions(self) -> tuple[Record, ...]:
        # No await separates the FIFO snapshot and requeue; surviving records keep order.
        queued = tuple(self.inbox.drain())
        owned = []
        for record in queued:
            if id(record) in self._completions:
                owned.append(record)
            else:
                self.inbox.put(record)
        self._completions.clear()
        return tuple(owned)

    def _publish(self, record: Record) -> None:
        self._completions[id(record)] = record
        self.inbox.put(record)

    # ── the background task ─────────────────────────────────────────────────────

    def _append(self, lines: Transcript) -> None:
        """Both views grow together. Only a summary tells them apart."""
        self.transcript += lines
        self.whole_transcript += lines

    async def _compact(self, snapshot: Transcript, whole_transcript: Transcript) -> None:
        k = self.compactor.cut(snapshot, whole_transcript)
        if not 0 < k < len(snapshot):
            raise OrphanedCut(f"a cut folds some of {len(snapshot)} lines and leaves some: {k}")
        if snapshot[k].role == "tool":
            raise OrphanedCut(f"a cut leaves a tool line first, torn from the call at {k - 1}")
        line = await self.compactor.summarize(snapshot[:k], whole_transcript)
        covers = (snapshot[0].source_seq, snapshot[k - 1].source_seq)
        self._publish(summary(line, folded=k, covers=covers))


def _one_result_each(calls: tuple[Call, ...], answered: tuple[Result, ...]) -> None:
    """One `Result` per `Call`, in the decision's order. A refusal is a result, not this."""
    asked = [c.id for c in calls]
    got = [r.call_id for r in answered]
    if asked != got:
        raise ResultsMismatch(f"the decision asked {asked} and the world answered {got}")
