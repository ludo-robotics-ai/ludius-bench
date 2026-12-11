"""The log, written for a scorer that does not exist yet.

One line per event, carrying the whole scene at that instant, unmasked — the
scorer has to know the ground truth the robot had to infer. It opens with one
line saying what run this was, because a log that does not say which week, which
house and which settings it came from is not comparable to another one.

Nothing in here needs scoring to be designed first. That is the entire reason
for writing it now.
"""

from __future__ import annotations

import itertools
import json
import time
from datetime import datetime
from pathlib import Path

from ludius.episodes.evaluation import RECORD_ROLES
from ludius.scene import RunningCommand, Scene
from ludius.simulator.events import Event
from ludius.simulator.matcher import Resolution


def changes(old: dict, new: dict) -> dict:
    """Each key whose value differs between two readings, from and to. The one
    diff every effect record is written with: a robot command's names whole
    objects, a character action's names fields. Both readings hold the same
    keys."""
    return {key: {"from": old[key], "to": value} for key, value in new.items() if old[key] != value}


def _physical(scene: Scene) -> dict:
    """The part of a scene a robot command can change, as `effect_applied` names it."""
    return {
        "robot": scene.robot.model_dump(mode="json", include={"place", "at", "facing", "holding"}),
        "people": {
            name: person.model_dump(mode="json", include={"holding"})
            for name, person in scene.people.items()
        },
        "things": {
            name: thing.model_dump(mode="json", include={"place", "at"})
            for name, thing in scene.things.items()
        },
        "rooms": {name: state.model_dump(mode="json") for name, state in scene.rooms.items()},
    }


def _clock_text(value: object) -> str:
    """A clock value in a runtime row. `str`, not `isoformat`: runtime rows in
    run logs already written spell it with a space between date and time."""
    if isinstance(value, datetime):
        return str(value)
    raise TypeError(f"a runtime row cannot hold {type(value).__name__}: {value!r}")


class RunLog:
    """Append-only JSONL. A run writes one and never reads it back.

    One handle for the run, flushed after every record, so a reader tailing
    the file sees each line as it lands and a crash loses nothing. A record
    is dumped once: the object written is the object kept for the observer.
    """

    def __init__(self, path: Path, identity: dict) -> None:
        self.path = Path(path)
        if self.path.exists():
            # Appending would put two runs in one file, each with its own "run"
            # line, and a reader would have no way to tell where one ended. A
            # run gets a directory of its own.
            raise FileExistsError(f"{self.path} is another run's log; give this one its own")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.path.open("a")
        self._started = time.perf_counter()
        self._lines = 0
        self._pending_records = []
        self.state_observer = None
        self._runtime_ids = itertools.count(1)
        self.command_ids = itertools.count(1)
        self.event_ids = itertools.count(1)
        self._write({"record": "run", "identity": identity})

    def _write(self, obj: dict) -> dict:
        kind = obj["record"]
        if kind not in RECORD_ROLES:
            raise ValueError(f"record kind {kind!r} is not declared in RECORD_ROLES")
        obj = {**obj, "seq": self._lines, "record_id": f"r{self._lines}"}
        # JSON-clean as handed over: the producers dump their models in json
        # mode and write clock values as text, and `record_runtime` cleans its
        # rows, so this dumps once and keeps the very object it wrote.
        self._fh.write(json.dumps(obj) + "\n")
        self._fh.flush()
        self._lines += 1
        self._pending_records.append(obj)
        return obj

    def record_state(self, scene: Scene) -> None:
        """Publish one committed scene and the factual rows that led to it."""
        row = self._write(
            {"record": "state", "scene": scene.model_dump(mode="json"), "at": scene.at.isoformat()}
        )
        records, self._pending_records = self._pending_records, []
        if self.state_observer is not None:
            # As written: the log never touches a row again, and the observer
            # reads them — the evaluator keeps them, uncopied, as evidence.
            self.state_observer(row, records)

    def record(self, event: Event, scene: Scene) -> None:
        self._write(
            {
                "record": "event",
                "event": event.model_dump(mode="json"),
                "scene": scene.model_dump(mode="json"),
                # Recorded and not scored. Only advance() moves the simulated
                # clock, so how long a control system thought about its turn
                # costs it nothing.
                "wall_ms": round((time.perf_counter() - self._started) * 1000, 1),
            }
        )

    def record_issue(self, command_id: str, name: str, arguments: dict, at: datetime) -> None:
        """Issuing is not an event, but a scorer still needs to know it happened
        — and when, so that a command issued and never finished is visible."""
        self._write(
            {
                "record": "issued",
                "command_id": command_id,
                "command": name,
                "arguments": arguments,
                "at": at.isoformat(),
                "wall_ms": round((time.perf_counter() - self._started) * 1000, 1),
            }
        )

    def record_refusal(self, name: str, arguments: dict, at: datetime, why: str) -> None:
        """A command the world would not start. No id, because it never ran.

        Logged for the same reason issuing is: a control system that fires a
        second command while the first is still speaking has done something, and
        a scorer reading only what succeeded would see a robot that never tried.
        """
        self._write(
            {
                "record": "refused",
                "command": name,
                "arguments": arguments,
                "at": at.isoformat(),
                "why": why,
                "wall_ms": round((time.perf_counter() - self._started) * 1000, 1),
            }
        )

    def record_resolution(self, resolution: Resolution, at: datetime) -> None:
        """A sentence resolved against the catalogue — the whole exchange.

        The matcher is part of the world and a scoring hazard: generous, and
        vague sentences pass; strict, and precise robots fail. It cannot be
        made to disappear, so the scorer gets everything it said and did.
        """
        self._write(
            {
                "record": "resolution",
                "resolution": resolution.model_dump(mode="json"),
                "at": at.isoformat(),
                "wall_ms": round((time.perf_counter() - self._started) * 1000, 1),
            }
        )

    def close(self) -> None:
        """Release the handle. Every record is already on disk: `_write` flushes.
        A process that runs many episodes makes many logs, and a handle held
        until collection is a descriptor the next run may need."""
        self._fh.close()

    def __del__(self) -> None:
        handle = getattr(self, "_fh", None)  # absent when __init__ refused the path
        if handle is not None and not handle.closed:
            handle.close()

    def runtime_id(self, prefix: str) -> str:
        """One allocator for every episode written to this run."""
        return f"{prefix}{next(self._runtime_ids)}"

    def record_runtime(self, row: dict) -> None:
        """A factual row from the engine, with its clock values still datetimes."""
        self._write(json.loads(json.dumps(row, default=_clock_text)))

    def record_command_effect(self, command: RunningCommand, before: Scene, after: Scene) -> None:
        """What a robot command changed between two scenes, as `effect_applied`;
        nothing when it changed nothing."""
        previous, current = _physical(before), _physical(after)
        effect = changes({"robot": previous.pop("robot")}, {"robot": current.pop("robot")})
        for group, items in current.items():
            if changed := changes(previous[group], items):
                effect[group] = changed
        if effect:
            self.record_runtime(
                dict(
                    record="effect_applied",
                    at=after.at,
                    command_id=command.command_id,
                    command=command.name,
                    effect=effect,
                )
            )
