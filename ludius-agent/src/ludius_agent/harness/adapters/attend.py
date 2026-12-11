"""What a record leaves in the transcript.

`default_attend` prints what the world wrote and reads none of it: the scene
first, then what happened in it. It appends and never edits, which is what lets a
compaction run in the background.

A deployment that wants something else, such as no line for the robot's own speech
echoed back, one line for a burst of identical frames, or no further step after
results that only acknowledge a start, writes its own and passes it to the
runner. This one is the plainest reading of the contract.
"""

from __future__ import annotations

from ..contracts import Attend
from ..record import Line, Parts, Record, Result, Text, Transcript


class NoDisplay(ValueError):
    """An event whose payload does not say what the model should see for it."""


def default_attend(quiet: tuple[str, ...] = ()) -> Attend:
    """An `Attend` that makes one line per record, the scene first.

    `quiet` names the tools whose results do not wake the model. A decision's
    calls come back as one `results` record and this answers `wake` once for the
    whole batch, so the answer is about the batch: any tool in it that is not
    quiet wakes the model, and only a batch of nothing but quiet tools does not.

    A tool that ends the session belongs in `quiet`. One that is not wakes the
    model, which then decides once more before the session takes the
    `finish_session` record: the loop steps while it is running and reads the
    inbox only when it stops.
    """

    def attend(transcript: Transcript, r: Record) -> tuple[tuple[Line, ...], bool]:
        return _attend(transcript, r, quiet)

    return attend


def _attend(
    transcript: Transcript, r: Record, quiet: tuple[str, ...]
) -> tuple[tuple[Line, ...], bool]:
    match r.kind:
        case "event":
            display = r.payload.get("display")
            if not isinstance(display, str):
                raise NoDisplay(f"the event at seq {r.seq} says nothing the model can read")
            # The scene, then what happened in it; both in the world's own words.
            line = Line(role="user", parts=(*_scene(r), Text(display)), source_seq=r.seq)
            return (line,), bool(r.wake)  # what the Environment said about urgency
        case "decision":
            # The reasoning item is carried opaque: never read, never rendered as
            # text, handed back to the wire that wants it.
            line = Line(
                role="assistant",
                parts=(Text(r.payload["text"]),) if r.payload.get("text") else (),
                source_seq=r.seq,
                calls=r.calls,
                reasoning=r.payload.get("reasoning"),
            )
            return (line,), False  # a decision's wake is not read
        case "results":
            scene = _scene(r)
            lines = tuple(
                Line(
                    role="tool",
                    parts=(*scene, *_content(one.content)),
                    source_seq=r.seq,
                    call_id=one.call_id,
                    ok=one.ok,
                )
                for one in r.results
            )
            # The model reads what its calls did and decides again, unless every
            # one of them was quiet, and there is nothing to come back for.
            return lines, _wakes(transcript, r.results, quiet)
        case _:
            raise ValueError(f"{r.kind} is not offered to attend")


def _wakes(transcript: Transcript, answered: tuple[Result, ...], quiet: tuple[str, ...]) -> bool:
    """Whether any of these answers a tool that is not quiet, or is a refusal.

    A refusal wakes whatever tool it came from. A quiet tool is quiet because
    doing it leaves nothing to come back for, but not doing it does: the model
    asked for something it did not get, and the reason is in the transcript,
    unread, until it is given a turn to read it.

    A `Result` carries the id of the call it answers and not its name, so the
    names come from the assistant line that made the calls: the last line of the
    transcript that has any. A compaction cannot have taken it because a cut
    leaves at least one line, and the line it leaves is the decision just journaled.
    """
    if not quiet:
        return True  # nothing was named quiet, so everything wakes
    named = next(
        ({c.id: c.tool for c in line.calls} for line in reversed(transcript) if line.calls), {}
    )
    return any(not one.ok or named.get(one.call_id) not in quiet for one in answered)


def _scene(r: Record) -> Parts:
    """The observation the loop attached, as the Environment gave it."""
    return r.observation.parts if r.observation is not None else ()


def _content(content: str | Parts) -> Parts:
    return (Text(content),) if isinstance(content, str) else tuple(content)
