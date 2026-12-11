import json
from datetime import datetime

import pytest
from serve_double import World, png

from ludius_agent import binding as b
from ludius_agent.environment.wire import parse_event

from .test_commands import build


async def test_each_observation_fetches_its_panorama_and_is_journaled(tmp_path):
    world = World()
    async with await build(world, panorama=True) as env:
        inbox = b.Inbox()
        env.attach(inbox)
        initial = inbox.get_nowait()
        paths_before = list(world.paths)
        first = env.observe()
        for _ in range(10):
            assert env.observe() is first
        assert world.paths == paths_before
        assert first.parts[1:] == (
            b.ImageBytes(world.image, "png"),
            b.Text("Faces recognized: none"),
        )
        world.state["clock"]["time"] = "08:03:00"
        world.state["room"] = "kitchen"
        world.state["held"] = {"left": False, "right": True}
        world.state["busy"] = ["legs", "vacuum"]
        event = parse_event({**world.opening, "event_id": "e2", "time": "2026-08-24T08:01:00"})
        await env.ingest(event)
        delivered = inbox.get_nowait()
        current = env.observe()
        assert current.t == "2026-08-24T08:03:00"
        state = json.loads(current.parts[0].text)
        assert state["holding"] == {"left": False, "right": True}
        assert state["busy"] == ["legs", "vacuum"]
        # Serve keys each observation anew, so every refresh fetches its view.
        assert [path for _, path in world.paths if path.startswith("/view/")] == [
            "/view/first",
            "/view/first/faces",
            "/view/first",
            "/view/first/faces",
        ]
        journal = b.Journal.create(tmp_path / "session.jsonl")
        try:
            stamped = [
                journal.write(initial.with_observation(first)),
                journal.write(delivered.with_observation(current)),
            ]
        finally:
            journal.close()
        assert stamped[1].t_world == "2026-08-24T08:01:00"
        assert stamped[1].observation.t == "2026-08-24T08:03:00"
        for record in stamped:
            picture = record.observation.parts[1]
            assert isinstance(picture, b.Image)
            assert picture.path.endswith(".png")
            assert (tmp_path / picture.path).read_bytes() == world.image
        assert len((tmp_path / "session.jsonl").read_text().splitlines()) == 2


async def test_new_view_downloaded_and_null_refreshes_clock(tmp_path):
    world = World()
    async with await build(world, panorama=True) as env:
        world.state["view"] = "/view/second"
        world.image = png("blue")
        event = await env.client.advance(datetime.fromisoformat("2026-08-24T08:04:00"))
        await env.ingest(event)
        assert env.observe().t == "2026-08-24T08:04:00"
        assert env.observe().parts[1].data == png("blue")
        assert [path for _, path in world.paths if path.startswith("/view/")] == [
            "/view/first",
            "/view/first/faces",
            "/view/second",
            "/view/second/faces",
        ]


@pytest.mark.parametrize(
    "face_boxes,people", [(True, "cyan box: Emily"), (False, "Faces recognized: Emily")]
)
async def test_served_faces_are_named_in_text_and_boxed_only_when_drawing(face_boxes, people):
    world = World()
    world.faces = [{"person": "emily", "box": [10, 10, 30, 40]}]
    async with await build(world, panorama=True, face_boxes=face_boxes) as env:
        _, image, text = env.observe().parts
        assert text == b.Text(people)
        assert isinstance(image, b.ImageBytes)
        assert (image.data == world.image) is not face_boxes


async def test_speech_record_names_the_speaker_the_server_named(tmp_path):
    async with await build(World()) as env:
        inbox = b.Inbox()
        env.attach(inbox)
        record = inbox.get_nowait()
        assert record.summary == record.payload["display"] == "Emily: Hello"
        assert record.payload["speaker"] == "emily"
        assert not {"voice_label", "utterance_id", "observation_id"} & set(record.payload)


async def test_a_line_heard_partway_says_the_rest_was_out_of_earshot(tmp_path):
    world = World()
    world.opening["output"] = {"text": "Since you're", "speaker": "mina", "heard": "partway"}
    async with await build(world) as env:
        inbox = b.Inbox()
        env.attach(inbox)
        record = inbox.get_nowait()
        assert record.summary == "Mina: Since you're [the rest was out of earshot]"
        assert record.payload["heard"] == "partway"


@pytest.mark.parametrize(
    "trigger,line",
    [("doorbell", "You hear the doorbell ring."), ("fall", "You see someone fall.")],
)
async def test_a_trigger_reads_as_what_the_robot_perceives(tmp_path, trigger, line):
    world = World()
    world.opening.update(trigger=trigger, output={})
    async with await build(world) as env:
        inbox = b.Inbox()
        env.attach(inbox)
        record = inbox.get_nowait()
        assert record.summary == record.payload["display"] == line
        assert record.payload["output"] == {}


async def test_an_unknown_trigger_is_refused():
    world = World()
    world.opening.update(trigger="smoke", output={})
    with pytest.raises(ValueError, match="unsupported trigger 'smoke'"):
        await build(world)


@pytest.mark.parametrize(
    "output,reason",
    [
        ({"text": "Hello", "speaker_embedding": {"space": "v1", "values": [1.0]}}, "output"),
        ({"text": "Hello", "speaker_embedding": "v1"}, "named speaker"),
        ({"text": "Hello", "speaker": " "}, "named speaker"),
        ({"text": "Hello", "speaker": "emily", "heard": "mostly"}, "partway"),
    ],
)
async def test_speech_without_a_named_speaker_is_refused(output, reason):
    world = World()
    world.opening["output"] = output
    with pytest.raises(ValueError, match=reason):
        await build(world)


async def test_tools_and_observations_do_not_read_or_expose_oracles():
    world = World()
    async with await build(world) as env:
        assert {t.name for t in env.tools} == {
            "say",
            "search",
            "moveto",
            "turnto",
            "pickup",
            "place",
            "put_inside",
            "handover",
            "receive",
            "knock",
            "stop",
            "room_device",
            "memory_fetch",
            "gesture",
        }
        assert "not audible" in next(t.description for t in env.tools if t.name == "say")
        material = repr(env.tools) + repr(env.observe())
        for hidden in (
            "benchmark",
            "scenario",
            "ground_truth",
            "server_command_id",
            "/identity",
            "/log",
        ):
            assert hidden not in material
        assert not any(path in ("/identity", "/log") for _, path in world.paths)


@pytest.mark.parametrize(
    "field,value",
    [
        ("running", "c1"),
        ("room", 7),
        ("held", []),
        ("held", {"right": True}),
        ("held", {"left": "cup", "right": False}),
        ("busy", "legs"),
        ("busy", [7]),
        ("position", ["x", 2]),
        ("view", "/unexpected"),
    ],
)
async def test_malformed_observation_aborts(field, value):
    world = World()
    world.state[field] = value
    with pytest.raises((ValueError, TypeError)):
        await build(world)


async def test_duplicate_event_aborts_instead_of_delivering_twice(tmp_path):
    world = World()
    async with await build(world) as env:
        inbox = b.Inbox()
        env.attach(inbox)
        inbox.get_nowait()
        with pytest.raises(ValueError, match="more than once"):
            await env.ingest(parse_event(world.opening))
        assert inbox.empty()


async def test_clock_owner_reads_typed_state_without_parsing_model_text():
    world = World()
    async with await build(world) as env:
        assert env.state.at == datetime.fromisoformat("2026-08-24T08:00:00")
        await env.call((b.Call("model-call", "say", {"text": "hello"}),))
        assert env.state.running == ("c1",)
        assert env.state.room == "living-room"


@pytest.mark.parametrize(
    "clock",
    [
        None,
        [],
        "2026-08-24T08:00:00",
        {},
        {"date": "2026-08-24", "time": "08:00:00"},
        {"date": "2026-08-24", "time": "08:00:00", "day": 7},
        {"date": 20260824, "time": "08:00:00", "day": "Monday"},
        {"date": "2026-08-24", "time": 80000, "day": "Monday"},
    ],
)
async def test_malformed_clock_aborts_and_poisons_environment(clock):
    world = World()
    async with await build(world) as env:
        previous = env.state
        world.state["clock"] = clock
        with pytest.raises(ValueError, match="observation clock"):
            await env.ingest(None)
        assert env.state is previous
        with pytest.raises(RuntimeError, match="failed"):
            await env.call((b.Call("after-failure", "say", {"text": "hello"}),))
        assert not world.calls


async def test_jpeg_views_reach_the_model_as_jpeg():
    world = World()
    async with await build(world, panorama=True, face_boxes=False, jpeg_views=True) as env:
        image = env.observe().parts[1]
        assert image.suffix == "jpg" and image.data[:3] == b"\xff\xd8\xff"
