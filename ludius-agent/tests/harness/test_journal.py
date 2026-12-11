"""One line per record, and what is too big for a line."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ludius_agent.harness.journal import Journal
from ludius_agent.harness.record import (
    Call,
    Decision,
    Image,
    ImageBytes,
    Line,
    Message,
    Observation,
    Record,
    Result,
    Text,
    Usage,
    decision,
    results,
    session_close,
    summary,
)

JPEG = b"\xff\xd8\xff\xe0 not really a jpeg, but bytes all the same"


def journal(run: Path, n: int = 0) -> Journal:
    return Journal.create(run / f"session-{n:04d}.jsonl")


def event(summary: str = "Emily spoke", display: str = "Could you bring a soda?", **kw) -> Record:
    kw.setdefault("payload", {"display": display})
    return Record(kind="event", summary=summary, **kw)


def lines(j: Journal) -> list[dict]:
    return [json.loads(line) for line in j.path.read_text(encoding="utf-8").splitlines()]


def test_a_session_file_is_created_exclusively(tmp_path: Path) -> None:
    journal(tmp_path)
    with pytest.raises(FileExistsError):
        journal(tmp_path)


def test_the_journal_assigns_seq_in_the_order_it_wrote(tmp_path: Path) -> None:
    j = journal(tmp_path)
    written = [j.write(event(f"event {n}")) for n in range(3)]
    assert [r.seq for r in written] == [0, 1, 2]
    assert [line["seq"] for line in lines(j)] == [0, 1, 2]


def test_one_line_per_record_flushed_as_it_goes(tmp_path: Path) -> None:
    j = journal(tmp_path)
    j.write(event())
    # The file is readable now, not at close: `tail -f` is the operator's view.
    assert len(lines(j)) == 1
    j.write(Record(kind="finish_session", summary="quiet for 5 min", payload={"quiet_for": 300}))
    assert [line["summary"] for line in lines(j)] == ["Emily spoke", "quiet for 5 min"]


def test_a_line_holds_what_the_record_held_and_leaves_out_what_it_did_not(tmp_path: Path) -> None:
    j = journal(tmp_path)
    j.write(event(wake=True, t_world="09:00:05"))
    j.write(session_close())
    heard, closed = lines(j)
    assert heard == {
        "seq": 0,
        "kind": "event",
        "summary": "Emily spoke",
        "payload": {"display": "Could you bring a soda?"},
        "t_world": "09:00:05",
        "wake": True,
    }
    assert "wake" not in closed
    assert "t_world" not in closed


def test_the_envelope_drops_what_it_lacks_and_a_payload_keeps_its_own_nulls(
    tmp_path: Path,
) -> None:
    j = journal(tmp_path)
    j.write(decision(Decision(text="Nothing to do."), input=(), output=None))
    payload = lines(j)[0]["payload"]
    # A decision with no reasoning item is "reasoning": null, not a decision
    # whose reasoning went missing. The same for a provider that reported no usage.
    assert payload["reasoning"] is None
    assert payload["usage"] is None
    # A decision's two files are written whatever they hold, so the line's shape
    # does not depend on what the provider happened to answer.
    assert payload["output"] == "session-0000/000000-output.json"
    assert (tmp_path / payload["output"]).read_text() == "null"
    # The envelope, though, leaves out what this record does not carry.
    assert "observation" not in lines(j)[0]
    assert "t_world" not in lines(j)[0]


def test_an_images_bytes_are_written_once_and_the_line_names_the_path(tmp_path: Path) -> None:
    j = journal(tmp_path)
    scene = Observation(t="09:00:07", parts=(ImageBytes(JPEG), Text("room=hall")))
    written = j.write(event(observation=scene))

    where = tmp_path / "session-0000" / "000000-0.jpg"
    assert where.read_bytes() == JPEG
    assert written.observation.parts[0] == Image("session-0000/000000-0.jpg")
    assert lines(j)[0]["observation"] == {
        "t": "09:00:07",
        "parts": [{"image": "session-0000/000000-0.jpg"}, {"text": "room=hall"}],
    }
    # No copy of the bytes in the line itself.
    assert "\\xff" not in j.path.read_text(encoding="utf-8")


def test_an_image_already_written_is_not_written_again(tmp_path: Path) -> None:
    j = journal(tmp_path)
    scene = Observation(t="09:00:02", parts=(Image("session-0000/000000-0.jpg"),))
    j.write(results([Result("c1", True, "started")], elapsed_ms=14).with_observation(scene))
    assert not (tmp_path / "session-0000").exists(), "nothing spilled, so no directory"


def test_a_decisions_exchange_goes_beside_the_journal(tmp_path: Path) -> None:
    j = journal(tmp_path)
    rendered = (Message(role="user", parts=(Image("session-0000/000000-0.jpg"), Text("hi"))),)
    raw = {"id": "resp_1", "output": [{"type": "message"}]}
    d = Decision(
        text="Acknowledge, then find one.",
        calls=(Call("c1", "say", {"text": "Sure"}),),
        context_ratio=0.31,
        usage=Usage(input=900, output=40),
        latency_ms=830,
    )
    written = j.write(decision(d, input=rendered, output=raw))

    assert written.payload["input"] == "session-0000/000000-input.json"
    assert written.payload["output"] == "session-0000/000000-output.json"
    assert lines(j)[0]["payload"]["input"] == "session-0000/000000-input.json"

    read_back = json.loads((tmp_path / "session-0000" / "000000-input.json").read_text())
    assert read_back == [
        {
            "role": "user",
            "parts": [{"image": "session-0000/000000-0.jpg"}, {"text": "hi"}],
            "calls": [],
            "ok": True,
        }
    ]
    assert json.loads((tmp_path / "session-0000" / "000000-output.json").read_text()) == raw
    assert lines(j)[0]["payload"]["calls"] == [
        {"id": "c1", "tool": "say", "args": {"text": "Sure"}}
    ]
    assert lines(j)[0]["payload"]["usage"] == {"input": 900, "output": 40, "cached": 0}


def test_every_path_is_relative_to_the_run_so_it_can_be_moved_whole(tmp_path: Path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    j = journal(run)
    scene = Observation(t="09:00:07", parts=(ImageBytes(JPEG),))
    j.write(event(observation=scene))
    j.write(decision(Decision(text="…"), input=(), output=None))
    j.close()

    written = j.path.read_text(encoding="utf-8")
    assert str(tmp_path) not in written, "no absolute path reaches the file"
    moved = tmp_path / "elsewhere"
    run.rename(moved)
    for line in [
        json.loads(one) for one in (moved / "session-0000.jsonl").read_text().splitlines()
    ]:
        for named in _paths(line):
            assert (moved / named).exists(), named


NAMES_A_FILE = ("image", "input", "output")


def _paths(value) -> list[str]:
    """Every path a journal line names: an image part, and a decision's two files."""
    found: list[str] = []
    if isinstance(value, dict):
        for key, inner in value.items():
            if key in NAMES_A_FILE and isinstance(inner, str):
                found.append(inner)
            found += _paths(inner)
    elif isinstance(value, list):
        for inner in value:
            found += _paths(inner)
    return found


def test_a_suffix_names_a_file_type_so_a_spill_cannot_leave_the_run() -> None:
    assert ImageBytes(JPEG).suffix == "jpg"
    assert ImageBytes(JPEG, suffix="png").suffix == "png"
    for not_a_type in ("../../escape", "jpg/../..", ".jpg", ""):
        with pytest.raises(ValueError, match="names a file type"):
            ImageBytes(JPEG, suffix=not_a_type)


def test_a_record_that_cannot_be_written_leaves_nothing_of_itself_behind(tmp_path: Path) -> None:
    j = journal(tmp_path)
    with pytest.raises(TypeError, match="not something a journal line can hold"):
        j.write(decision(Decision(text="…"), input=(), output={"raw": object()}))
    assert not (tmp_path / "session-0000").exists(), "no file no line names"
    assert lines(j) == []

    # The same when the record spilled an image first and failed on the rest of it.
    scene = Observation(t="09:00:07", parts=(ImageBytes(JPEG),))
    with pytest.raises(TypeError, match="not something a journal line can hold"):
        j.write(event(observation=scene, payload={"display": "…", "when": object()}))
    assert list((tmp_path / "session-0000").iterdir()) == []

    # And the seq it did not use is still free for the record that does get written.
    written = j.write(event(observation=Observation(t="09:00:09", parts=(ImageBytes(JPEG),))))
    assert written.seq == 0
    assert written.observation.parts[0] == Image("session-0000/000000-0.jpg")
    assert [line["seq"] for line in lines(j)] == [0]


def test_a_spill_that_fails_halfway_leaves_nothing_either(tmp_path: Path, monkeypatch) -> None:
    # A disk that fills up between one image and the next: the only way to reach it
    # is from inside, so the test stands where the failure would.
    j = journal(tmp_path)
    written: list[str] = []
    keep_writing = j._write_file

    def fills_up(name: str, data: bytes) -> str:
        written.append(name)
        if len(written) == 2:
            raise OSError("no room on the device")
        return keep_writing(name, data)

    monkeypatch.setattr(j, "_write_file", fills_up)
    two = Observation(t="09:00:08", parts=(ImageBytes(JPEG), ImageBytes(JPEG, suffix="png")))
    with pytest.raises(OSError, match="no room"):
        j.write(event(observation=two))

    assert written == ["000000-0.jpg", "000000-1.png"], "it failed on the second"
    assert list((tmp_path / "session-0000").iterdir()) == [], "and the first one went too"


def test_what_a_line_cannot_hold_raises_rather_than_being_dropped(tmp_path: Path) -> None:
    j = journal(tmp_path)
    with pytest.raises(TypeError, match="bytes reached the line"):
        j.write(Record(kind="event", summary="a photo", payload={"display": "…", "raw": JPEG}))
    with pytest.raises(TypeError, match="image bytes reached the line"):
        j.write(Record(kind="event", summary="a photo", payload={"part": ImageBytes(JPEG)}))
    with pytest.raises(TypeError, match="not something a journal line can hold"):
        j.write(Record(kind="event", summary="…", payload={"when": object()}))


def test_a_summary_line_goes_down_whole(tmp_path: Path) -> None:
    j = journal(tmp_path)
    folded = Line(role="user", parts=(Text("… the first 40 lines"),), source_seq=12)
    j.write(summary(folded, folded=40, covers=(12, 51)))
    payload = lines(j)[0]["payload"]
    assert payload["folded"] == 40
    assert payload["covers"] == [12, 51]
    assert payload["line"] == {
        "role": "user",
        "parts": [{"text": "… the first 40 lines"}],
        "source_seq": 12,
        "calls": [],
        "ok": True,
    }, "a line's own absent fields go, like any dataclass's"


def test_a_line_keeps_the_worlds_own_words(tmp_path: Path) -> None:
    j = journal(tmp_path)
    j.write(event(display="소다 하나 가져다 줄래?\n(09:00:00 · emotion: neutral)"))
    written = j.path.read_text(encoding="utf-8")
    assert written.count("\n") == 1, "a record is one line, whatever it contains"
    assert "소다" in written, "not escaped into ascii"


def test_an_orphaned_spill_directory_prevents_journal_creation(tmp_path):
    spill = tmp_path / "session-0000"
    spill.mkdir()
    existing = spill / "000000-input.json"
    existing.write_bytes(b"previous session input")

    with pytest.raises(FileExistsError, match="session-0000"):
        journal(tmp_path)

    assert existing.read_bytes() == b"previous session input"
    assert not (tmp_path / "session-0000.jsonl").exists()
