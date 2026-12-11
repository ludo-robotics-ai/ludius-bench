"""One line per record, in the order the loop processed them.

`write` appends one JSON line and flushes. It assigns the `seq`, and what is too
big for a line (an image's bytes, a decision's `input` and `output`) goes to a
file beside the journal, the line keeping the path, relative to the run. So a
run directory can be moved whole and nothing in it points outside.

There is no hash chain, no index, and no reader here. The files are the data
product: a scorer, a viewer, a training exporter each read them with their own
code, outside this tree.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .record import Image, ImageBytes, Record, Text


class Journal:
    """One session's file. Created exclusively, so two processes cannot share one."""

    def __init__(self, path: Path) -> None:
        self.path = path
        #: The run directory — every path in the file is relative to it.
        self.run = path.parent
        #: Where what is too big for a line goes: `<run>/session-NNNN/`.
        self.files = path.with_suffix("")
        # A dangling symlink also reserves the sibling spill path.
        if self.files.exists() or self.files.is_symlink():
            raise FileExistsError(f"session spill path already exists: {self.files}")
        self._file = path.open("x", encoding="utf-8")
        self._next_seq = 0

    @classmethod
    def create(cls, path: Path) -> Journal:
        """Open a new session file. An existing one raises: a journal is never appended to."""
        return cls(path)

    def write(self, record: Record) -> Record:
        """Stamp, spill what is too big, write one line, flush. Returns the record as written."""
        seq = self._next_seq
        try:
            stamped = self._spill(record.with_seq(seq))
            line = json.dumps(_jsonable(stamped), ensure_ascii=False)
        except Exception:
            # A record the journal cannot write leaves nothing of itself behind: the
            # spilled files go — including a spill that failed halfway, on its second
            # image or its second file — and the seq stays free for the line that does
            # get written. Raised on, because failing to journal is not survivable.
            self._unspill(seq)
            raise
        self._file.write(line + "\n")
        self._file.flush()
        self._next_seq += 1  # a seq belongs to a line that exists
        return stamped

    def close(self) -> None:
        """Close the file. A journal of a process that died is simply never closed."""
        self._file.close()

    # ── what is too big for a line ──────────────────────────────────────────────

    def _spill(self, record: Record) -> Record:
        """Bytes out to files, paths back in. The record returned names files, never data."""
        changes: dict[str, Any] = {}
        if record.observation is not None:
            parts = self._images_out(record.observation.parts, record.seq)
            if parts != record.observation.parts:
                changes["observation"] = dataclasses.replace(record.observation, parts=parts)
        if record.kind == "decision":
            payload = dict(record.payload)
            # Both are turned into bytes before either is written: what a decision
            # carries can fail to serialise, and a half-written pair would leave a
            # file on disk that no line ever names.
            exchange = {name: _json_bytes(payload[name]) for name in ("input", "output")}
            for name, data in exchange.items():
                payload[name] = self._write_file(f"{record.seq:06d}-{name}.json", data)
            changes["payload"] = payload
        return dataclasses.replace(record, **changes) if changes else record

    def _images_out(self, parts: tuple, seq: int) -> tuple:
        """Every `ImageBytes` becomes a file and an `Image` path. An `Image` is already written."""
        out = []
        for i, part in enumerate(parts):
            if isinstance(part, ImageBytes):
                out.append(Image(self._write_file(f"{seq:06d}-{i}.{part.suffix}", part.data)))
            else:
                out.append(part)
        return tuple(out)

    def _write_file(self, name: str, data: bytes) -> str:
        self.files.mkdir(exist_ok=True)
        (self.files / name).write_bytes(data)
        return f"{self.files.name}/{name}"

    def _unspill(self, seq: int) -> None:
        """Remove what this seq spilled. Its own files, because every name begins with it."""
        if self.files.is_dir():
            for spilled in self.files.glob(f"{seq:06d}-*"):
                spilled.unlink()


# ── the shape on disk ───────────────────────────────────────────────────────────


def _json_bytes(value: Any) -> bytes:
    """What goes in a file beside the journal: the same shape, laid out to be read."""
    return json.dumps(_jsonable(value), ensure_ascii=False, indent=1).encode("utf-8")


def _jsonable(value: Any) -> Any:
    """The record as JSON: dataclasses become objects, tuples arrays, and nothing else passes.

    A part says which it is by its one key — `text` or `image` — and an image is
    always a path by the time it is written. Anything this does not know raises:
    a journal line that quietly dropped a field would be worse than no line.
    """
    match value:
        case str() | int() | float() | bool() | None:
            return value
        case Text():
            return {"text": value.text}
        case Image():
            return {"image": value.path}
        case ImageBytes():
            raise TypeError(
                "image bytes reached the line: they belong to an observation, "
                "which the journal spills to a file first"
            )
        case bytes() | bytearray():
            raise TypeError(
                "bytes reached the line: whatever carries them belongs in a file beside "
                "the journal, named by the line"
            )
        case _ if dataclasses.is_dataclass(value) and not isinstance(value, type):
            # Field by field, never `dataclasses.asdict`: that one recurses on its own and
            # would flatten a part into its fields, losing which of the two it was. A field
            # the record does not carry — an event has no `observation` until the loop takes
            # it in — is left out rather than written as null.
            fields = ((f.name, getattr(value, f.name)) for f in dataclasses.fields(value))
            return {name: _jsonable(v) for name, v in fields if v is not None}
        case Mapping():
            # A payload goes down as its maker built it, nulls and all: the harness
            # carries a payload and does not edit one, and a key its maker meant to
            # write as null says something a missing key does not — a decision with
            # no reasoning item is `"reasoning": null`, not a decision whose
            # reasoning went missing. Only the envelope leaves its absent fields out.
            return {str(k): _jsonable(v) for k, v in value.items()}
        case Sequence():
            return [_jsonable(v) for v in value]
        case _:
            raise TypeError(f"{type(value).__name__} is not something a journal line can hold")
