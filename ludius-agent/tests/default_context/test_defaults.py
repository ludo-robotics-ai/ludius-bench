from datetime import datetime

from environment_connection.test_commands import build
from inbox.fakes import FakeCompactor, FakePolicy
from serve_double import World, png, speech

from ludius_agent import binding as b
from ludius_agent.context import (
    COMPACTION_SYSTEM,
    PLAIN_IMAGE_BUDGET,
    PLAIN_SYSTEM,
    SYSTEM,
    NoCompaction,
    attend_for,
    earlier_scenes,
    render_for,
)
from ludius_agent.environment.robot_tools import TOOLS
from ludius_agent.environment.toolset import DefaultToolset
from ludius_agent.environment.wire import Trigger

ATTEND = attend_for(DefaultToolset())


async def test_session_keeps_environment_display_and_original_observations(tmp_path):
    world = World()
    inbox = b.Inbox()
    async with await build(world, panorama=True) as env:
        env.attach(inbox)
        journal = b.Journal.create(tmp_path / "session.jsonl")
        render = render_for(env)
        session = b.Session(
            env=env,
            policy=FakePolicy(),
            attend=ATTEND,
            render=render,
            compactor=FakeCompactor(),
            journal=journal,
            inbox=inbox,
        )
        try:
            first = session.take(inbox.get_nowait())
            first_image = first.observation.parts[1]

            world.state["view"] = "/view/second"
            world.image = png("blue")
            await env.ingest(
                Trigger(
                    event_id="e2",
                    time=datetime.fromisoformat(world.now),
                    trigger="speech",
                    output=speech("Goodbye"),
                )
            )
            second = session.take(inbox.get_nowait())
            second_image = second.observation.parts[1]

            assert first.payload["display"] == first.summary
            assert second.payload["display"] == second.summary
            assert session.transcript[0].parts == (*first.observation.parts, b.Text(first.summary))
            assert session.transcript[1].parts == (
                *second.observation.parts,
                b.Text(second.summary),
            )
            assert (tmp_path / first_image.path).read_bytes() == png()
            assert (tmp_path / second_image.path).read_bytes() == world.image

            messages = render(session.transcript, env.tools)
            assert messages[0].parts == (
                b.Text(SYSTEM.replace("$ENVIRONMENT_CONTEXT", env.environment_context)),
            )
            assert [part for part in messages[1].parts if isinstance(part, b.Image)] == [
                second_image
            ]
            words = [part.text for part in messages[1].parts if isinstance(part, b.Text)]
            rendered = "\n".join(words)
            assert "Emily: Hello" in rendered and "Emily: Goodbye" in rendered
            assert words.count("[image omitted]") == 1
            assert [word for word in words if word != "[image omitted]"] == [
                part.text
                for line in session.transcript
                for part in line.parts
                if isinstance(part, b.Text)
            ]
        finally:
            journal.close()


def test_default_context_configuration_and_compactor_keep_complete_tool_groups():
    assert {tool.name for tool in TOOLS} - DefaultToolset.quiet == {"memory_fetch", "stop"}
    calls = (
        b.Call("voice", "say", {"text": "hello"}),
        b.Call("again", "say", {"text": "again"}),
    )
    records = (
        b.Record("event", "speech", payload={"display": "hello"}, wake=True, seq=1),
        b.Record(
            "decision",
            "decision",
            payload={"text": "checking", "calls": calls},
            seq=2,
        ),
        b.Record(
            "results",
            "results",
            payload={
                "results": (
                    b.Result("voice", True, "started"),
                    b.Result("again", False, "resource held"),
                )
            },
            seq=3,
        ),
        b.Record("decision", "decision", payload={"text": "done"}, seq=4),
    )
    transcript = ()
    wakes = []
    for record in records:
        lines, wake = ATTEND(transcript, record)
        transcript += lines
        wakes.append(wake)

    assert wakes == [True, False, True, False]
    assert [line.role for line in transcript] == ["user", "assistant", "tool", "tool", "assistant"]
    assert transcript[1].calls == calls
    assert [line.call_id for line in transcript[2:4]] == ["voice", "again"]
    cut = b.ModelCompactor(object(), system=COMPACTION_SYSTEM).cut(transcript, transcript)
    assert cut == 4
    assert transcript[cut].role == "assistant"


async def test_a_plain_context_is_one_sentence_every_frame_and_the_past_whole():
    scenes = [
        {
            "on": "2026-08-24",
            "at": "07:00",
            "place": "kitchen",
            "turns": [
                {"kind": "story", "text": "Emily came down early."},
                {"speaker": "Emily", "kind": "say", "text": "I drink oat milk."},
                {"speaker": "Ludi", "kind": "action", "text": "hands Emily the carton"},
            ],
        }
    ]
    past = earlier_scenes(scenes)
    assert earlier_scenes([]) == ""
    assert past.endswith(
        "Date: Monday 2026-08-24, 07:00, kitchen\n"
        "What happened: Emily came down early.\n"
        "Emily: I drink oat milk.\n"
        "Ludi: (action) hands Emily the carton"
    )
    frame = b.Image("frame.png")
    transcript = tuple(b.Line("user", (frame, b.Text(f"scene {i}")), i) for i in range(31))
    async with await build(World()) as env:
        plain = render_for(env, system=PLAIN_SYSTEM, image_budget=PLAIN_IMAGE_BUDGET, past=past)(
            transcript, env.tools
        )
        assert plain[0].parts == (
            b.Text(PLAIN_SYSTEM.replace("$ENVIRONMENT_CONTEXT", env.environment_context + past)),
        )
        assert sum(isinstance(part, b.Image) for part in plain[1].parts) == 30
        ours = render_for(env)(transcript, env.tools)
        assert sum(isinstance(part, b.Image) for part in ours[1].parts) == 1


def test_no_compaction_never_reaches_its_threshold():
    compactor = NoCompaction()
    assert isinstance(compactor, b.Compactor)
    assert compactor.threshold > 1e9 and compactor.hard_limit > 1e9
