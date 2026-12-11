"""The five contracts.

The harness defines them and imports no implementation of any. A caller supplies
an `Environment` and a `Policy`; for `attend`, `render` and `compactor` it may
take the defaults in `adapters/` or bring its own.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol, runtime_checkable

from .inbox import Inbox
from .record import (
    Call,
    Decision,
    Line,
    Messages,
    Observation,
    Record,
    Result,
    ToolDecl,
    Transcript,
)


@runtime_checkable
class Environment(Protocol):
    """The world, as one object in this process. It keeps the time; the harness has none."""

    name: str
    environment_context: str
    tools: tuple[ToolDecl, ...]

    def attach(self, inbox: Inbox) -> None:
        """Once, before the session: where `event` and `finish_session` records go,
        from any thread."""

    def observe(self) -> Observation:
        """The latest snapshot it holds. Synchronous, cheap, no I/O."""

    async def call(self, calls: tuple[Call, ...]) -> tuple[Result, ...]:
        """A decision's calls, together; results in the same order, quickly.

        A refusal is a `Result` with `ok=False`. Raising is a bug.
        """

    def idle_began(self) -> None:
        """The loop is waiting at an empty inbox."""

    def idle_ended(self) -> None:
        """… a record arrived."""

    def background_began(self) -> None:
        """The harness is thinking about the past: compacting."""

    def background_ended(self) -> None:
        """… and has stopped. The calls come in pairs; the count may exceed one."""


@runtime_checkable
class Policy(Protocol):
    """The model. Retries are its own; raising is a bug."""

    name: str

    async def decide(self, messages: Messages, tools: tuple[ToolDecl, ...]) -> Decision: ...


#: What a record leaves in the transcript, and whether the model should run.
#: Pure, synchronous, append-only: it may read the transcript, never edit it.
type Attend = Callable[[Transcript, Record], tuple[tuple[Line, ...], bool]]

#: What one step sends. Pure, synchronous, stateless — the system message is its own.
type Render = Callable[[Transcript, tuple[ToolDecl, ...]], Messages]


@runtime_checkable
class Compactor(Protocol):
    """Shortening the past, in the background, while the robot keeps going."""

    threshold: float
    hard_limit: float

    def cut(self, transcript: Transcript, whole_transcript: Transcript) -> int:
        """How many lines to fold, from the front. The line left first is not a `tool` line.

        The count is a place in `transcript`, the folded view the model reads.
        `whole_transcript` is every line the session has had, folded or not, for a compactor
        that would rather weigh the original than a summary of it.

        A summary is itself a user line and stands in front of what is kept, so an
        assistant line may follow it — and must be allowed to, since a long streak
        of calls and results offers no user line to cut at. What a cut must not do
        is tear a tool line from the call it answers; the loop raises on one that
        does, and on one that folds everything or nothing.
        """

    async def summarize(self, prefix: Transcript, whole_transcript: Transcript) -> Line:
        """A model call; one user line standing for all of them.

        `prefix` is the stretch being folded, out of the view the model reads —
        so from the second compaction on it begins with the last summary, and what
        comes back stands for that one too. `whole_transcript` is the unfolded session behind
        it, for a compactor that would rather go back to the source.
        """
