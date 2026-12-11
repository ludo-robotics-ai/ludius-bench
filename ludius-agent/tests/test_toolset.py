"""A toolset named by `--tools`: loaded once in config, driven by the environment, recorded."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest
from environment_connection.clock_world import at
from environment_connection.test_commands import build
from serve_double import World
from test_cli import run_args
from test_evaluation import config

from ludius_agent import binding as b
from ludius_agent.context import attend_for
from ludius_agent.environment.robot_tools import MEMORY_FETCH
from ludius_agent.environment.toolset import ServedToolset, load
from ludius_agent.runner import cli
from ludius_agent.runner.records import provenance

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "talk_and_walk.py"
RENDER = b.default_render(environment_context="Public test environment.")


async def test_the_example_toolset_runs_through_the_tools_flag(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "test-provider-secret")
    configs = []
    monkeypatch.setattr(cli, "evaluate", configs.append)
    assert cli.main([*run_args(tmp_path), "--tools", str(EXAMPLE)]) == 0
    (chosen,) = configs
    world = World()
    inbox = b.Inbox()
    async with await build(world, toolset=chosen.toolset) as env:
        assert [tool.name for tool in env.tools] == ["say", "walk", "memory_fetch"]
        env.attach(inbox)
        list(inbox.drain())
        said, walked, wrong = await env.call(
            (
                b.Call("s", "say", {"text": "Hello"}),
                b.Call("w", "walk", {"room": "kitchen"}),
                b.Call("x", "walk", {"to": "kitchen"}),
            )
        )
        assert world.calls[-2:] == [
            (world.now, "say", {"text": "Hello"}),
            (world.now, "moveto", {"room": "kitchen"}),
        ]
        assert [said.content, walked.content] == ["Started c1.", "Started c2."]
        decision = b.Line("assistant", (), 1, calls=(b.Call("s", "say", {"text": "Hello"}),))
        started = b.Record("results", "started", payload={"results": (said,)}, seq=2)
        assert not attend_for(chosen.toolset)((decision,), started)[1]
        assert (wrong.ok, json.loads(wrong.content)["reason"]) == (
            False,
            "walk takes one string, room",
        )
        world.events.append(world.complete("c2", "failed") | {"reason": "blocked"})
        await env.ingest(await env.client.advance())
        (event,) = inbox.drain()
        assert event.payload["display"] == "walk c2 ended: blocked"


def test_a_toolset_file_is_checked_when_it_is_loaded(tmp_path):
    with pytest.raises(ValueError, match=r"default, served or a \.py file"):
        load("defualt")
    with pytest.raises(FileNotFoundError):
        load(str(tmp_path / "absent.py"))
    empty = tmp_path / "empty.py"
    empty.write_text("TOOLS = None\n")
    with pytest.raises(ValueError, match="defines no module-level TOOLSET"):
        load(str(empty))
    wrong = tmp_path / "wrong.py"
    wrong.write_text("TOOLSET = object()\n")
    with pytest.raises(TypeError, match="TOOLSET is a object, not a Toolset"):
        load(str(wrong))
    with pytest.raises(TypeError, match="load result"):
        config(tmp_path, tools="served")


def test_every_episode_runs_the_toolset_the_run_loaded(tmp_path):
    run = config(tmp_path, tools=load(str(EXAMPLE)))
    episode = replace(run, run=run.run / "episodes" / "e1")
    assert episode.toolset is run.toolset


@pytest.mark.parametrize(
    ("memory", "extra"),
    [
        (True, (b.ToolDecl("memory_fetch", "", {}),)),
        (True, (MEMORY_FETCH,)),
        (False, (MEMORY_FETCH,)),
    ],
)
async def test_a_toolset_places_the_environments_memory_fetch_once_or_not_at_all(memory, extra):
    class Misplacing(ServedToolset):
        def declare(self, schemas, memory):
            return (*super().declare(schemas, memory), *extra)

    recall = (lambda query: []) if memory else None
    with pytest.raises(ValueError, match="MEMORY_FETCH once with memory"):
        await build(World(), toolset=Misplacing(), recall=recall)


def test_provenance_names_the_builtin_or_the_file_and_its_bytes(tmp_path):
    def recorded(**kwargs):
        values = provenance(config(tmp_path, **kwargs), at(7200), render=RENDER, tools=())
        return values["toolset"], values["context"]["quiet_tools"]

    assert recorded()[0] == {"builtin": "default"}
    assert recorded(tools=load("served"))[0] == {"builtin": "served"}
    assert recorded(tools=load(str(EXAMPLE))) == (
        {"path": str(EXAMPLE), "sha256": hashlib.sha256(EXAMPLE.read_bytes()).hexdigest()},
        ["say", "walk"],
    )
