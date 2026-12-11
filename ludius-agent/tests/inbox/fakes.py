"""A world, a model and a compactor the test drives.

Every test of the loop is built from these: nothing here reaches a network, and
each one records what the loop asked it so a test can say what happened rather
than what the code did.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any

from ludius_agent.harness.inbox import Inbox
from ludius_agent.harness.record import (
    Call,
    Decision,
    Line,
    Messages,
    Observation,
    Record,
    Result,
    Text,
    ToolDecl,
    Transcript,
)

SAY = ToolDecl("say", "the only way to be heard", {"type": "object"})
SEARCH = ToolDecl("search", "look for something", {"type": "object"})


def event(display: str = "Emily spoke", *, wake: bool = True, **payload: Any) -> Record:
    """What a world puts: its own words, and whether it wants the model to run."""
    return Record(
        kind="event",
        summary=f"heard: {display[:40]}",
        payload={"display": display, **payload},
        wake=wake,
        t_world="09:00:00",
    )


def finish_session() -> Record:
    return Record(kind="finish_session", summary="selected surface exhausted")


def line(text: str, seq: int, role: str = "user") -> Line:
    return Line(role=role, parts=(Text(text),), source_seq=seq)


class FakeEnvironment:
    """A world that answers from lists and writes down what it was asked."""

    name = "fake"
    environment_context = "Public test environment."

    def __init__(
        self, tools: tuple[ToolDecl, ...] = (SAY, SEARCH), scene: str = "room=hall"
    ) -> None:
        self.tools = tools
        self.scene = scene
        self.inbox: Inbox | None = None
        self.attached = 0
        self.observed = 0
        self.batches: list[tuple[Call, ...]] = []
        self.idle: list[str] = []
        self.background = 0
        self.background_peak = 0
        self.answers: dict[str, Result] = {}
        self.holding: asyncio.Event | None = None
        self.raises: Exception | None = None
        self.answer_with: list[Result] | None = None
        #: Set the moment the loop is waiting at an empty inbox.
        self.went_idle = asyncio.Event()
        #: Put a finish_session when the loop next goes idle, this many times ; what a
        #: real Environment does when its served surface is exhausted.
        self.quiet_when_idle = 0
        #: Set the moment a batch of calls reaches the world.
        self.called = asyncio.Event()

    # what the harness calls
    def attach(self, inbox: Inbox) -> None:
        self.attached += 1
        self.inbox = inbox

    def observe(self) -> Observation:
        self.observed += 1
        return Observation(t=f"09:00:{self.observed:02d}", parts=(Text(self.scene),))

    async def call(self, calls: tuple[Call, ...]) -> tuple[Result, ...]:
        self.batches.append(calls)
        self.called.set()
        if self.holding is not None:
            await self.holding.wait()
        if self.raises is not None:
            raise self.raises
        if self.answer_with is not None:
            return tuple(self.answer_with)
        return tuple(self.answers.get(c.id, Result(c.id, True, f"{c.tool} started")) for c in calls)

    def idle_began(self) -> None:
        self.idle.append("began")
        self.went_idle.set()
        if self.quiet_when_idle:
            self.quiet_when_idle -= 1
            self.put(finish_session())

    def idle_ended(self) -> None:
        self.idle.append("ended")
        self.went_idle.clear()

    def background_began(self) -> None:
        self.background += 1
        self.background_peak = max(self.background_peak, self.background)

    def background_ended(self) -> None:
        self.background -= 1

    # what a test calls
    def put(self, record: Record) -> None:
        assert self.inbox is not None, "attach first, as the runner does"
        self.inbox.put(record)


class FakePolicy:
    """Decisions from a list. The last one repeats, so a test says only what it means."""

    name = "fake"

    def __init__(self, *decisions: Decision) -> None:
        self.decisions = list(decisions) or [Decision(text="nothing to do")]
        self.seen: list[Messages] = []
        self.holding: asyncio.Event | None = None
        self.raises: Exception | None = None
        #: Set the moment the model is asked.
        self.asked = asyncio.Event()

    async def decide(self, messages: Messages, tools: tuple[ToolDecl, ...]) -> Decision:
        self.seen.append(messages)
        self.asked.set()
        if self.holding is not None:
            await self.holding.wait()
        if self.raises is not None:
            raise self.raises
        return self.decisions[min(len(self.seen), len(self.decisions)) - 1]


class FakeCompactor:
    """Folds when a test lets it, up to the last user line unless told otherwise."""

    def __init__(
        self,
        *,
        threshold: float = 0.7,
        hard_limit: float = 0.9,
        fold: int | Callable[[Transcript], int] | None = None,
    ) -> None:
        self.threshold = threshold
        self.hard_limit = hard_limit
        self.fold = fold
        self.calls = 0
        self.holding: asyncio.Event | None = None
        self.raises: Exception | None = None
        #: What `whole_transcript` was at each `summarize`, so a test can see both views.
        self.saw_whole_transcript: list[Transcript] = []

    def cut(self, transcript: Transcript, whole_transcript: Transcript) -> int:
        if self.fold is not None:
            # A callable so a test can say a cut in terms of the transcript it is
            # given ; `fold=len` is the whole of it.
            return self.fold(transcript) if callable(self.fold) else self.fold
        # The last user line, so what is left begins where a template allows.
        return max(i for i, one in enumerate(transcript) if one.role == "user")

    async def summarize(self, prefix: Transcript, whole_transcript: Transcript) -> Line:
        self.calls += 1
        self.saw_whole_transcript.append(whole_transcript)
        if self.holding is not None:
            await self.holding.wait()
        if self.raises is not None:
            raise self.raises
        return line(f"… {len(prefix)} lines so far", prefix[0].source_seq)


def one_line_each(transcript: Transcript, r: Record) -> tuple[tuple[Line, ...], bool]:
    """An `attend` with no opinions: one line per record, and results wake."""
    role = {"event": "user", "decision": "assistant", "results": "tool"}[r.kind]
    return (line(r.summary, r.seq, role),), r.wake if r.kind == "event" else True


def one_message_each(transcript: Transcript, tools: tuple[ToolDecl, ...]) -> Messages:
    """A `render` with no opinions: the transcript as it stands."""
    from ludius_agent.harness.record import Message

    return tuple(Message(role=one.role, parts=one.parts) for one in transcript)
