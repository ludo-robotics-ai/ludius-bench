"""The envelope, and the payload keys the harness names."""

from __future__ import annotations

import dataclasses

import pytest

from ludius_agent.harness.record import (
    KINDS,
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
    ToolDecl,
    UnknownKind,
    Usage,
    decision,
    results,
    session_close,
    summary,
)

SCENE = Observation(t="09:00:07", parts=(Image("session-0000/000018-0.jpg"), Text("room=hall")))
# What `step` hands `decision()`: the messages render made, and the answer as it came.
RENDERED = (Message(role="user", parts=(Text("Could you bring me a soda?"),)),)
RAW = {"id": "resp_1", "output": [{"type": "message"}]}


def an_event(**kw) -> Record:
    return Record(kind="event", summary="Emily spoke", payload={"display": "hi"}, **kw)


def test_the_six_kinds_and_no_others() -> None:
    assert {
        "event",
        "finish_session",
        "summary",
        "decision",
        "results",
        "session_close",
    } == KINDS
    with pytest.raises(UnknownKind):
        Record(kind="heartbeat", summary="…")


def test_only_the_kinds_that_carry_a_field_may_carry_it() -> None:
    assert an_event(wake=True).wake is True
    assert an_event(t_world="09:00:05").t_world == "09:00:05"
    assert Record(kind="results", summary="…", observation=SCENE).observation is SCENE

    with pytest.raises(ValueError, match="wake"):
        Record(kind="finish_session", summary="quiet", wake=True)
    with pytest.raises(ValueError, match="observation"):
        Record(kind="finish_session", summary="quiet", observation=SCENE)
    with pytest.raises(ValueError, match="t_world"):
        Record(kind="decision", summary="…", t_world="09:00:05")


def test_a_record_is_frozen_and_stamping_makes_a_copy() -> None:
    r = an_event()
    assert r.seq is None
    stamped = r.with_seq(12)
    assert (stamped.seq, r.seq) == (12, None)
    with pytest.raises(dataclasses.FrozenInstanceError):
        r.seq = 3  # type: ignore[misc]


def test_what_a_record_carries_cannot_be_written_to_afterwards() -> None:
    # The sender keeps its own dict; the record does not share it.
    sent = {"display": "Could you bring me a soda?"}
    r = Record(kind="event", summary="Emily spoke", payload=sent)
    stamped = r.with_seq(12)
    sent["display"] = "something else entirely"
    assert stamped.payload["display"] == "Could you bring me a soda?"

    # And nobody can write through the record either ; not to a payload,
    # not to a tool's arguments or its schema.
    with pytest.raises(TypeError):
        stamped.payload["display"] = "…"  # type: ignore[index]
    with pytest.raises(TypeError):
        Call("c1", "say", {"text": "hi"}).args["text"] = "…"  # type: ignore[index]
    with pytest.raises(TypeError):
        ToolDecl("say", "…", {"type": "object"}).schema["type"] = "…"  # type: ignore[index]

    assert stamped.payload == {"display": "Could you bring me a soda?"}


def test_the_scene_is_the_loops_to_attach_and_it_dates_only_results() -> None:
    # An event says when the world made it, even when it waited behind a step.
    event = an_event(t_world="09:00:05").with_observation(SCENE)
    assert (event.t_world, event.observation) == ("09:00:05", SCENE)
    # Results say when the batch returned, which is the scene's own time.
    batch = results([Result("c1", True, "done")], elapsed_ms=14).with_observation(SCENE)
    assert batch.t_world == SCENE.t
    assert SCENE.t == "09:00:07"


def test_the_payload_keys_the_harness_names() -> None:
    d = Decision(
        text="Acknowledge, then find one.",
        calls=(Call("c1", "say", {"text": "Sure"}),),
        context_ratio=0.31,
        usage=Usage(input=900, output=40),
        latency_ms=830,
    )
    # Made before the journal runs, so it carries the objects; journaling makes them paths.
    made = decision(d, input=RENDERED, output=RAW)
    assert made.context_ratio == 0.31
    assert made.calls == d.calls
    assert made.payload["input"] is RENDERED
    assert made.payload["output"] is RAW

    line = Line(role="user", parts=(Text("… so far"),), source_seq=12)
    folded = summary(line, folded=40, covers=(12, 51))
    assert (folded.line, folded.folded) == (line, 40)

    assert session_close().payload == {"reason": "finish_session"}


def test_a_records_summary_is_one_line_a_person_can_read() -> None:
    d = Decision(text="…", calls=(Call("c1", "say", {}), Call("c2", "search", {})))
    assert decision(d, input=RENDERED, output=RAW).summary == "decision: say, search"
    assert decision(Decision(text="…"), input=(), output=None).summary == "decision: no calls"

    rs = [Result("c1", True, "started"), Result("c2", False, "Error: no such room")]
    assert results(rs, elapsed_ms=14).summary == "results: 2 call(s) in 14 ms, 1 refused"

    assert session_close().summary
    assert "\n" not in session_close().summary


def test_a_part_is_text_or_an_image() -> None:
    assert Observation(t="09:00:00").parts == ()
    with pytest.raises(TypeError, match="Text, Image or ImageBytes"):
        Observation(t="09:00:00", parts=("just a string",))  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="Text or Image"):
        Line(role="user", parts=(b"\xff\xd8",), source_seq=0)  # type: ignore[arg-type]


def test_only_an_observation_may_hold_an_images_bytes() -> None:
    # Bytes live between observe() and the journal, and nowhere else.
    scene = Observation(t="09:00:00", parts=(ImageBytes(b"\xff\xd8"),))
    assert scene.parts[0].suffix == "jpg"
    # A line or a message holding bytes would be an image that escaped being
    # written once, so neither will take one.
    for holder in (
        lambda p: Line(role="user", parts=(p,), source_seq=0),
        lambda p: Message(role="user", parts=(p,)),
    ):
        assert holder(Image("session-0000/000000-0.jpg"))
        with pytest.raises(TypeError, match="Text or Image, not ImageBytes"):
            holder(ImageBytes(b"\xff\xd8"))
