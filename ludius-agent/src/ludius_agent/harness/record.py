"""One shape for every journal line and every item in the inbox.

A record is an envelope (`seq`, `kind`, `summary`) plus the fields its kind carries
(`t_world`, `wake`, `observation`) and a `payload` whose keys belong to whoever made
it. The harness carries a payload; it reads only the handful of keys named by the
properties below, and that list is the whole of what "the harness reads no payload"
means.

The other types the loop passes around live here too, so this module is the one that
imports nothing of its own: an `Observation` and a `Line` are made of parts, a
`Decision` is what a `Policy` returns, and `Messages` is what a `render` produces for
one step.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Any, Literal

# ── parts, the smallest thing a model reads ─────────────────────────────────────


@dataclasses.dataclass(frozen=True, slots=True)
class Text:
    """A run of text, as the world wrote it."""

    text: str


@dataclasses.dataclass(frozen=True, slots=True)
class ImageBytes:
    """An image as the world just took it — the one part that holds data.

    It lives only between `observe()` and the journal: journaling writes the bytes
    to a file beside the journal and puts an `Image` path in their place, so
    nothing downstream of the journal ever holds a second copy.
    """

    data: bytes
    suffix: str = "jpg"

    def __post_init__(self) -> None:
        _file_type(self.suffix)


def _file_type(suffix: str) -> None:
    # It becomes the end of a filename under the run, so it may not be a path.
    if not suffix.isalnum():
        raise ValueError(f"a suffix names a file type, not a path: {suffix!r}")


@dataclasses.dataclass(frozen=True, slots=True)
class Image:
    """An image, as a path under the run directory — never bytes.

    Every part naming this image is this path, relative to the run, and only the
    Policy adapter opens it.
    """

    path: str


#: What everything downstream of the journal is made of: an image is a path here.
type Part = Text | Image
type Parts = tuple[Part, ...]

#: What an `Observation` may hold — the one place bytes are allowed, and only until
#: the journal turns them into a path. A `Line` or a `Message` holding bytes
#: would mean an image that had escaped being written once, so the type refuses it.
type ObservedPart = Text | Image | ImageBytes
type ObservedParts = tuple[ObservedPart, ...]


def _parts(parts: Sequence[ObservedPart], allowed: tuple[type, ...]) -> tuple:
    parts = tuple(parts)
    named = " or ".join((", ".join(t.__name__ for t in allowed[:-1]), allowed[-1].__name__))
    for part in parts:
        if not isinstance(part, allowed):
            raise TypeError(f"a part here is {named}, not {type(part).__name__}")
    return parts


DOWNSTREAM: tuple[type, ...] = (Text, Image)
OBSERVED: tuple[type, ...] = (Text, Image, ImageBytes)


def _mapping(mapping: Mapping[str, Any]) -> Mapping[str, Any]:
    """A copy nobody can write to.

    Every mapping a record carries goes through here, because the record is where
    "what happened" is settled: the sender's own dict is left behind, so a world
    that keeps and edits the dict it handed over cannot change what was journaled,
    and `dataclasses.replace` — which copies shallowly — hands the same read-only
    mapping to the stamped record and the one it came from.

    A `mappingproxy` is not a `dict`, so whoever serialises a record converts it
    (the journal does).
    """
    return MappingProxyType(dict(mapping))


# ── what the world says, what the model says back ───────────────────────────────


@dataclasses.dataclass(frozen=True, slots=True)
class Observation:
    """The scene as the Environment holds it: its own time, and parts to show.

    Taken by the loop at the moment it takes a record in, never by the sender.
    """

    t: str
    parts: ObservedParts = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "parts", _parts(self.parts, OBSERVED))


@dataclasses.dataclass(frozen=True, slots=True)
class ToolDecl:
    """A tool as the Environment declares it and the model will see it."""

    name: str
    description: str
    schema: Mapping[str, Any]

    def __post_init__(self) -> None:
        object.__setattr__(self, "schema", _mapping(self.schema))


@dataclasses.dataclass(frozen=True, slots=True)
class Call:
    """One tool call the model asked for."""

    id: str
    tool: str
    args: Mapping[str, Any]

    def __post_init__(self) -> None:
        object.__setattr__(self, "args", _mapping(self.args))


@dataclasses.dataclass(frozen=True, slots=True)
class Result:
    """What the world did about one call. A refusal is `ok=False`, never an exception."""

    call_id: str
    ok: bool
    content: str | Parts


@dataclasses.dataclass(frozen=True, slots=True)
class Usage:
    """Tokens, as the provider counted them."""

    input: int
    output: int
    cached: int = 0


@dataclasses.dataclass(frozen=True, slots=True)
class Decision:
    """What one `Policy.decide` returned.

    `reasoning` is the provider's reasoning item when it gives one: kept opaque,
    never read, handed back to the wire that wants it. `raw` is the provider's
    answer as it came.
    """

    text: str
    calls: tuple[Call, ...] = ()
    reasoning: Any = None
    context_ratio: float = 0.0
    usage: Usage | None = None
    latency_ms: int = 0
    raw: Any = None


type Role = Literal["system", "user", "assistant", "tool"]


@dataclasses.dataclass(frozen=True, slots=True)
class Line:
    """One line of the transcript: what `attend` made of one record.

    `source_seq` is the record it came from — what a summary folds by count still
    names, so a reader can find the line's origin in the journal.
    """

    role: Role
    parts: Parts
    source_seq: int
    calls: tuple[Call, ...] = ()
    call_id: str | None = None
    ok: bool = True
    reasoning: Any = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "parts", _parts(self.parts, DOWNSTREAM))


type Transcript = tuple[Line, ...]


@dataclasses.dataclass(frozen=True, slots=True)
class Message:
    """One provider-neutral message: what `render` makes and the `Policy` sends."""

    role: Role
    parts: Parts
    calls: tuple[Call, ...] = ()
    call_id: str | None = None
    ok: bool = True
    reasoning: Any = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "parts", _parts(self.parts, DOWNSTREAM))


type Messages = tuple[Message, ...]


# ── the record ──────────────────────────────────────────────────────────────────

type Kind = Literal[
    "event",
    "finish_session",
    "summary",
    "decision",
    "results",
    "session_close",
]
KINDS: frozenset[str] = frozenset(
    (
        "event",
        "finish_session",
        "summary",
        "decision",
        "results",
        "session_close",
    )
)
#: The world made these, so they carry its time and the scene the loop saw.
OF_THE_WORLD: frozenset[str] = frozenset(("event", "results"))


class UnknownKind(ValueError):
    """A record of a kind this harness has never heard of."""


@dataclasses.dataclass(frozen=True, slots=True)
class Record:
    """One journal line, one inbox item.

    `seq` is None until the journal stamps it: it is the order the harness processed
    things in, and only the journal assigns it.
    """

    kind: Kind
    summary: str
    payload: Mapping[str, Any] = dataclasses.field(default_factory=dict)
    seq: int | None = None
    t_world: str | None = None
    wake: bool | None = None
    observation: Observation | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "payload", _mapping(self.payload))
        if self.kind not in KINDS:
            raise UnknownKind(self.kind)
        if self.wake is not None and self.kind != "event":
            raise ValueError(f"{self.kind} carries no wake — the Environment marks an event")
        if self.observation is not None and self.kind not in OF_THE_WORLD:
            raise ValueError(f"{self.kind} carries no observation — only event and results do")
        if self.t_world is not None and self.kind not in OF_THE_WORLD:
            raise ValueError(f"{self.kind} carries no t_world — the harness has no clock")

    # The payload keys the harness names. Nothing else in it is ever read.

    @property
    def line(self) -> Line:
        """summary: the one line that replaces the folded ones."""
        return self.payload["line"]

    @property
    def folded(self) -> int:
        """summary: how many lines, from the front of the transcript, it replaces."""
        return int(self.payload["folded"])

    @property
    def context_ratio(self) -> float:
        """decision: how full the prompt was — what starts a compaction."""
        return float(self.payload["context_ratio"])

    @property
    def calls(self) -> tuple[Call, ...]:
        """decision: the calls to make, in order."""
        return tuple(self.payload.get("calls", ()))

    @property
    def results(self) -> tuple[Result, ...]:
        """results: one entry per call of the decision, in the decision's order."""
        return tuple(self.payload["results"])

    def with_seq(self, seq: int) -> Record:
        """The same record, stamped. The journal's to call."""
        return dataclasses.replace(self, seq=seq)

    def with_observation(self, observation: Observation) -> Record:
        """The same record, carrying the scene the loop saw when it took it in."""
        t_world = self._t_world(observation)
        return dataclasses.replace(self, observation=observation, t_world=t_world)

    def _t_world(self, observation: Observation) -> str | None:
        # An event says when the world made it; results say when the batch returned.
        return self.t_world if self.kind == "event" else observation.t


# ── the loop's own records ──────────────────────────────────────────────────────
#
# An `event` and a `finish_session` are the Environment's to build: it writes their summary
# in its own words. These the loop makes, and their summary is written here.


def decision(d: Decision, *, input: Messages, output: Any) -> Record:
    """The model's turn, written down before any call is made.

    `input` is what `render` produced and `output` the provider's answer as it
    came — the objects themselves, because this record is made before the journal
    runs. Journaling replaces both with the paths of the files beside the journal,
    and the record the loop goes on to use is the one it returns.
    """
    named = ", ".join(call.tool for call in d.calls) or "no calls"
    return Record(
        kind="decision",
        summary=f"decision: {named}",
        payload={
            "text": d.text,
            "reasoning": d.reasoning,
            "calls": tuple(d.calls),
            "context_ratio": d.context_ratio,
            "usage": d.usage,
            "latency_ms": d.latency_ms,
            "input": input,
            "output": output,
        },
    )


def results(rs: Sequence[Result], *, elapsed_ms: int) -> Record:
    """Every result of one decision, as one record."""
    refused = sum(1 for r in rs if not r.ok)
    tail = f", {refused} refused" if refused else ""
    return Record(
        kind="results",
        summary=f"results: {len(rs)} call(s) in {elapsed_ms} ms{tail}",
        payload={"elapsed_ms": elapsed_ms, "results": tuple(rs)},
    )


def summary(line: Line, *, folded: int, covers: tuple[int, int]) -> Record:
    """One line standing for the first `folded` lines of the transcript."""
    return Record(
        kind="summary",
        summary=f"summary: {folded} line(s) folded, seq {covers[0]} to {covers[1]}",
        payload={"line": line, "folded": folded, "covers": covers},
    )


def session_close() -> Record:
    """The finish the world asked for, carried through: the session's last line."""
    return Record(
        kind="session_close",
        summary="session closed: finished",
        payload={"reason": "finish_session"},
    )
