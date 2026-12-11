"""Final composition over stateful HTTP with real sessions and an injected model."""

import asyncio
import json
import socket
from dataclasses import replace

import httpx
import pytest
from environment_connection.clock_world import ClockWorld, at
from inbox.fakes import FakeCompactor, FakePolicy

from ludius_agent import binding as b
from ludius_agent.environment import ServeClient
from ludius_agent.environment.async_client import AsyncServeClient
from ludius_agent.environment.toolset import load
from ludius_agent.runner import evaluation as e


def model(name="actor"):
    return b.Model(
        "openai_responses",
        name,
        100000,
        8000,
        "low",
        True,
        "auto",
        "test-private-key",
        "http://model.test/v1",
    )


def memory_model():
    return b.Model(
        "openai_responses",
        "writer",
        100000,
        8000,
        "medium",
        False,
        "none",
        "k",
        "http://model.test/v1",
    )


SCENES = [
    {
        "on": "2026-08-24",
        "at": "07:00",
        "place": "kitchen",
        "turns": [{"speaker": "Emily", "kind": "say", "text": "I drink oat milk."}],
    }
]
GLM = "openrouter/z-ai/glm-5.3-flash"
REMEMBERED = [{"id": "m1", "text": "Emily drinks oat milk.", "learned_on": "2026-08-24"}]


@pytest.fixture(autouse=True)
def benchmark_endpoint(monkeypatch):
    monkeypatch.setenv("LUDIUS_LLM_BASE_URL", "https://llm.test/v1")
    monkeypatch.setenv("LUDIUS_LLM_API_KEY", "test-benchmark-key")


def config(tmp_path, **kwargs):
    kwargs.setdefault("no_renderer", True)
    return e.RunConfig(tmp_path / "run", "emily-alone", model(), model("aux"), **kwargs)


class Served:
    base_url = "http://world"

    def __init__(self, world):
        self.world = world
        self.stopped = False
        self.launched = None

    def require_alive(self):
        assert not self.stopped

    def client(self):
        def handle(request):
            if request.url.path == "/identity":
                return httpx.Response(
                    200,
                    json={
                        "scenario": "emily-alone",
                        "ends_at": at(7200).isoformat(),
                        "episodes": [{"day": "Monday", "episode": self.launched["episode"]}],
                    },
                )
            if request.url.path == "/history":
                return httpx.Response(200, json={"scenes": SCENES})
            if request.url.path == "/log":
                assert self.world.closed
                return httpx.Response(200, content=b'{"record":"run"}\n  verbatim\n')
            raise AssertionError(request.url.path)

        return ServeClient(self.base_url, transport=httpx.MockTransport(handle))

    def stop(self):
        self.stopped = True


def setup(monkeypatch, tmp_path, *, events=(3600,), policy=None, week=("only",), **kwargs):
    """`served` and `world` are the first episode's; `served.runs` is every launch, in order."""
    kwargs.setdefault("no_renderer", False)

    def fresh():
        world = ClockWorld(events=events)
        world.closed = False
        world.close_error = None
        return Served(world)

    served = fresh()
    served.runs = runs = []
    config_kwargs = kwargs

    def launch(scenario, path, **kwargs):
        assert path.is_dir()
        assert kwargs["render_width"] == config_kwargs.get("render_width", 1920)
        runs.append(fresh() if runs else served)
        runs[-1].launched = kwargs
        return runs[-1]

    monkeypatch.setattr(e, "launch", launch)
    monkeypatch.setattr(e, "list_episodes", lambda scenario, ludius_root, timeout: week)

    def client(*args, **kwargs):
        world = (runs[-1] if runs else served).world
        value = AsyncServeClient(
            "http://world", timeout=1, transport=httpx.MockTransport(world.handle)
        )
        close = value.aclose

        async def closing():
            await close()
            world.closed = True
            if world.close_error:
                raise world.close_error

        value.aclose = closing
        return value

    monkeypatch.setattr(e, "AsyncServeClient", client)
    policy = policy or FakePolicy()
    roots = []

    def policy_factory(path, model):
        roots.append(path)
        return policy

    monkeypatch.setattr(e, "ModelPolicy", policy_factory)
    monkeypatch.setattr(e, "ModelCompactor", lambda model, system: FakeCompactor())
    served.remembered = []

    async def remember(scenes, *, model, cache, work):
        served.remembered.append((scenes, model.name, cache, work))
        (work / "store").mkdir(parents=True)
        return {"memories": REMEMBERED, "identity": {"model": model.name}, "resumed_at": 0}

    monkeypatch.setattr(e, "remember", remember)
    served.recalled = []

    def recall(memories):
        def answer(query):
            served.recalled.append(query)
            return [{k: v for k, v in m.items() if k != "id"} for m in memories]

        return answer

    monkeypatch.setattr(e, "Recall", recall)
    return config(tmp_path, **kwargs), served.world, served, policy, roots


def status(path):
    return json.loads((path / "status.json").read_text())


def only(cfg):
    return cfg.run / "episodes" / "only"


ABSENT = b.Call("absent", "stop", {"call_id": "absent"})


def test_one_session_context_images_and_archive_last(monkeypatch, tmp_path):
    policy = FakePolicy(
        b.Decision("wait"),
        b.Decision("stop", calls=(ABSENT,)),
        b.Decision("wait"),
    )
    cfg, world, served, policy, roots = setup(
        monkeypatch, tmp_path, policy=policy, render_width=2048, human_model=GLM
    )
    e.evaluate(cfg)
    run = only(cfg)
    assert status(cfg.run) == {"state": "complete", "episodes": {"only": "complete"}}
    assert status(run)["state"] == "complete" and status(run)["policy_calls"] == 3
    assert served.stopped and world.closed
    assert roots == [run / "harness"]
    assert len(list((run / "harness").glob("session-*.jsonl"))) == 1
    images = list((run / "harness").rglob("*.png"))
    assert images and all(p.read_bytes() == world.image for p in images)
    assert (run / "benchmark/run.jsonl").read_bytes() == b'{"record":"run"}\n  verbatim\n'
    provenance = json.loads((run / "provenance.json").read_text())
    assert (provenance["render_width"], provenance["human_model"]) == (2048, GLM)
    assert provenance["actor"]["name"] == "actor"
    assert provenance["aux"]["name"] == "aux"
    assert "test-private-key" not in json.dumps(provenance)
    assert all("ends_at" not in str(messages) for messages in policy.seen)
    context = "The house has the following rooms: bedroom-1, kitchen, living-room. Rooms with curtains: bedroom-1, living-room. Rooms with a television: living-room. Use these exact room names when navigating, searching or switching a room's devices."
    assert all(context in messages[0].parts[0].text for messages in policy.seen)
    assert context in json.dumps(provenance["context"]["system"])
    decisions = []
    for journal in (run / "harness").glob("session-*.jsonl"):
        for line in journal.read_text().splitlines():
            record = json.loads(line)
            if record["kind"] == "decision":
                decisions.append(record)
    assert decisions
    assert all(
        context in (run / "harness" / record["payload"]["input"]).read_text()
        for record in decisions
    )


def test_same_instant_budget_forfeits_without_advancing(monkeypatch, tmp_path):
    policy = FakePolicy(b.Decision("stop", calls=(ABSENT,)))
    cfg, world, served, _, _ = setup(monkeypatch, tmp_path, policy=policy, same_instant_limit=2)
    e.evaluate(cfg)
    assert status(only(cfg))["state"] == "complete" and status(only(cfg))["policy_calls"] == 2
    assert ("POST", "/forfeit") in world.paths
    assert not world.bounds
    assert world.closed and served.stopped
    assert (only(cfg) / "benchmark/run.jsonl").exists()


def test_cleanup_failure_prevents_complete_and_is_secret_free(monkeypatch, tmp_path):
    cfg, world, served, _, _ = setup(monkeypatch, tmp_path)
    world.close_error = RuntimeError("secret provider response")
    with pytest.raises(RuntimeError):
        e.evaluate(cfg)
    written = (only(cfg) / "status.json").read_text()
    assert '"failed"' in written and "secret" not in written
    assert served.stopped


def test_total_budget_does_not_reset_with_world_time(monkeypatch, tmp_path):
    cfg, world, served, _, _ = setup(monkeypatch, tmp_path, total_policy_limit=1)
    e.evaluate(cfg)
    assert status(only(cfg))["state"] == "complete"
    assert ("POST", "/forfeit") in world.paths
    assert world.bounds and world.closed and served.stopped


@pytest.mark.parametrize(
    "changes",
    [
        {"same_instant_limit": 0},
        {"total_policy_limit": True},
        {"http_timeout": float("nan")},
        {"episodes": ("fetch-a-soda", "fetch-a-soda")},
        {"memory": 1},
        {"memory": model()},
        {"scenario": "../escape"},
        {"render_width": 0},
        {"render_width": -2},
        {"render_width": 1921},
        {"render_width": True},
        {"render_width": 2048.0},
    ],
)
def test_invalid_settings_rejected_before_boot(tmp_path, changes):
    with pytest.raises((ValueError, TypeError)):
        replace(config(tmp_path), **changes)


async def test_repeated_cancellation_joins_memory_and_http(monkeypatch, tmp_path):
    cfg, world, served, policy, _ = setup(monkeypatch, tmp_path)
    cfg.run.mkdir()
    policy.holding = asyncio.Event()
    task = asyncio.create_task(e.execute(cfg, at(7200), served))
    await policy.asked.wait()
    task.cancel()
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert world.closed
    assert not [t for t in asyncio.all_tasks() if t is not asyncio.current_task() and not t.done()]


def test_cutoff_keeps_unfinished_commands_and_delivers_exact_event(monkeypatch, tmp_path):
    policy = FakePolicy(
        b.Decision(
            "start",
            calls=(b.Call("voice", "say", {"text": "Hello"}), ABSENT),
        ),
        b.Decision("wait"),
    )
    cfg, world, _served, _, _ = setup(monkeypatch, tmp_path, policy=policy, events=(7200,))
    e.evaluate(cfg)
    assert world.running == {"c1": "say"}
    assert len(policy.seen) == 3  # mixed batch wakes before the final event
    assert len(world.calls) == 1
    assert world.now == at(7200).isoformat()
    assert world.bounds[-1] == at(7200)


def test_primary_archive_and_stop_failures_all_survive(monkeypatch, tmp_path):
    cfg, world, served, policy, _ = setup(monkeypatch, tmp_path)
    policy.raises = ValueError("provider-private-text")

    def failed_archive(*args):
        assert world.closed
        raise OSError("archive-private-text")

    def failed_stop():
        served.stopped = True
        raise RuntimeError("cleanup-private-text")

    monkeypatch.setattr(e, "archive", failed_archive)
    served.stop = failed_stop
    with pytest.raises(BaseExceptionGroup):
        e.evaluate(cfg)
    assert status(only(cfg))["failures"] == ["ValueError", "OSError", "RuntimeError"]
    assert status(only(cfg))["state"] == "failed" and served.stopped


def test_http_cleanup_keeps_primary_failure(monkeypatch, tmp_path):
    cfg, world, served, policy, _ = setup(monkeypatch, tmp_path)
    policy.raises = ValueError("provider-private-text")
    world.close_error = OSError("close-private-text")
    with pytest.raises(BaseExceptionGroup):
        e.evaluate(cfg)
    assert status(only(cfg))["failures"] == ["ValueError", "OSError"]
    assert world.closed and served.stopped


def test_the_people_are_played_by_a_named_model(tmp_path):
    assert config(tmp_path).human_model == "z-ai/glm-5.3-flash"
    with pytest.raises(ValueError, match="plays the people"):
        config(tmp_path, human_model=" ")


@pytest.mark.parametrize("var", ["LUDIUS_LLM_BASE_URL", "LUDIUS_LLM_API_KEY"])
def test_the_benchmark_endpoint_is_checked_before_boot(monkeypatch, tmp_path, var):
    cfg, _world, served, _, _ = setup(monkeypatch, tmp_path)
    monkeypatch.setenv(var, " ")
    with pytest.raises(ValueError, match=var):
        e.evaluate(cfg)
    assert not cfg.run.exists() and not served.runs


def test_cancelled_policy_cannot_be_mistaken_for_normal_taskgroup_exit(monkeypatch, tmp_path):
    cfg, world, served, policy, _ = setup(monkeypatch, tmp_path)
    policy.raises = asyncio.CancelledError()
    with pytest.raises(asyncio.CancelledError):
        e.evaluate(cfg)
    assert status(only(cfg))["state"] == "interrupted" and not status(only(cfg))["complete"]
    assert world.closed and served.stopped


def test_losing_directory_claim_does_not_overwrite_winner(monkeypatch, tmp_path):
    cfg, _world, _served, _, _ = setup(monkeypatch, tmp_path)
    original = e.RunConfig.preflight
    winner = '{"state":"running","owner":"other invocation"}\n'

    def competing_preflight(config):
        original(config)
        config.run.mkdir()
        (config.run / "status.json").write_text(winner)

    monkeypatch.setattr(e.RunConfig, "preflight", competing_preflight)
    with pytest.raises(FileExistsError):
        e.evaluate(cfg)
    assert (cfg.run / "status.json").read_text() == winner


def test_owned_failed_boot_keeps_status_and_log(monkeypatch, tmp_path):
    cfg = config(tmp_path)

    def failed_launch(scenario, path, **kwargs):
        (path / "serve.log").write_text("failed boot record")
        raise RuntimeError("boot failed")

    monkeypatch.setattr(e, "launch", failed_launch)
    monkeypatch.setattr(e, "list_episodes", lambda scenario, ludius_root, timeout: ("only",))
    with pytest.raises(RuntimeError):
        e.evaluate(cfg)
    assert (only(cfg) / "serve.log").read_text() == "failed boot record"
    assert status(only(cfg))["state"] == "failed"


def test_a_week_runs_each_episode_on_its_own_server(monkeypatch, tmp_path):
    cfg, _world, served, _, roots = setup(
        monkeypatch, tmp_path, week=("a", "b"), memory=memory_model(), human_model=GLM
    )
    e.evaluate(cfg)
    assert [run.launched["episode"] for run in served.runs] == ["a", "b"]
    assert all(run.launched["history"] and run.stopped for run in served.runs)
    assert [run.launched["human_model"] for run in served.runs] == [GLM, GLM]
    assert served.remembered == [
        (SCENES, "writer", cfg.run / "memory", cfg.run / "episodes" / name / "memory")
        for name in ("a", "b")
    ]
    written = json.loads((cfg.run / "episodes/a/memory/remembered.json").read_text())
    assert written == {
        "scenes": 1,
        "memories": REMEMBERED,
        "identity": {"model": "writer"},
        "resumed_at": 0,
    }
    assert roots == [cfg.run / "episodes" / name / "harness" for name in ("a", "b")]
    for name in ("a", "b"):
        assert status(cfg.run / "episodes" / name)["state"] == "complete"
        assert (cfg.run / "episodes" / name / "benchmark/run.jsonl").exists()
    assert status(cfg.run) == {
        "state": "complete",
        "episodes": {"a": "complete", "b": "complete"},
    }


def test_a_rerun_writes_on_from_its_first_runs_memory(monkeypatch, tmp_path):
    first = tmp_path / "first" / "memory"
    cfg, _world, served, _, _ = setup(
        monkeypatch, tmp_path, week=("a", "b"), episodes=("b",), memory=memory_model(),
        memory_cache=first,
    )  # fmt: skip
    e.evaluate(cfg)
    assert [cache for _, _, cache, _ in served.remembered] == [first]


def test_chosen_episodes_run_alone_and_without_memory_when_asked(monkeypatch, tmp_path):
    cfg, _world, served, _, _ = setup(monkeypatch, tmp_path, week=("a", "b"), episodes=("b",))
    e.evaluate(cfg)
    assert [(run.launched["episode"], run.launched["history"]) for run in served.runs] == [
        ("b", False)
    ]
    assert not served.remembered
    assert status(cfg.run) == {"state": "complete", "episodes": {"b": "complete"}}


def test_an_episode_outside_the_week_is_rejected_before_the_claim(monkeypatch, tmp_path):
    cfg, _world, served, _, _ = setup(monkeypatch, tmp_path, week=("a", "b"), episodes=("c",))
    with pytest.raises(ValueError, match="not in emily-alone's week"):
        e.evaluate(cfg)
    assert not cfg.run.exists() and not served.runs


def test_a_failed_episode_does_not_cost_the_next(monkeypatch, tmp_path):
    cfg, _world, served, _, _ = setup(monkeypatch, tmp_path, week=("a", "b"))
    launch = e.launch

    def failing_first(scenario, path, **kwargs):
        if kwargs["episode"] == "a":
            raise RuntimeError("boot failed")
        return launch(scenario, path, **kwargs)

    monkeypatch.setattr(e, "launch", failing_first)
    with pytest.raises(RuntimeError, match="boot failed"):
        e.evaluate(cfg)
    assert [run.launched["episode"] for run in served.runs] == ["b"]
    assert status(cfg.run / "episodes" / "b")["state"] == "complete"
    assert status(cfg.run) == {"state": "failed", "episodes": {"a": "failed", "b": "complete"}}


def test_an_interruption_stops_the_week(monkeypatch, tmp_path):
    cfg, _world, served, policy, _ = setup(monkeypatch, tmp_path, week=("a", "b"))
    policy.raises = asyncio.CancelledError()
    with pytest.raises(asyncio.CancelledError):
        e.evaluate(cfg)
    assert [run.launched["episode"] for run in served.runs] == ["a"]
    assert status(cfg.run) == {
        "state": "interrupted",
        "episodes": {"a": "interrupted", "b": "pending"},
    }


def test_memory_fetch_is_answered_from_the_memory_written_before_the_episode(monkeypatch, tmp_path):
    ask = b.Call("look", "memory_fetch", {"query": "what does Emily drink"})
    policy = FakePolicy(b.Decision("look", calls=(ask,)), b.Decision("wait"))
    cfg, _world, served, policy, _ = setup(
        monkeypatch, tmp_path, policy=policy, memory=memory_model()
    )
    e.evaluate(cfg)
    assert served.recalled == ["what does Emily drink"]
    assert any("Emily drinks oat milk." in str(messages) for messages in policy.seen)


def test_history_in_prompt_reads_the_past_whole_and_offers_no_memory_tool(monkeypatch, tmp_path):
    cfg, _world, served, policy, _ = setup(monkeypatch, tmp_path, history_in_prompt=True)
    e.evaluate(cfg)
    assert served.launched["history"] and not served.remembered
    assert all("Emily: I drink oat milk." in m[0].parts[0].text for m in policy.seen)
    provenance = json.loads((only(cfg) / "provenance.json").read_text())
    assert provenance["history_in_prompt"]
    assert "memory_fetch" not in {tool["name"] for tool in provenance["tools"]}
    with pytest.raises(ValueError, match="replaces memory"):
        config(tmp_path, history_in_prompt=True, memory=memory_model())


def test_plain_context_and_served_tools_run_without_a_compactor(monkeypatch, tmp_path):
    cfg, _world, _served, policy, _ = setup(
        monkeypatch, tmp_path, plain_context=True, tools=load("served")
    )

    def unused(model, system):
        raise AssertionError("a plain context builds no compactor")

    monkeypatch.setattr(e, "ModelCompactor", unused)
    e.evaluate(cfg)
    assert status(only(cfg))["state"] == "complete"
    system = policy.seen[0][0].parts[0].text
    assert system.startswith("You are Ludi, a household robot living with the people in this home.")
    assert "How acting works" not in system
    provenance = json.loads((only(cfg) / "provenance.json").read_text())
    assert "open_curtains" in {tool["name"] for tool in provenance["tools"]}
    assert provenance["context"] | {"system": None} == {
        "system": None,
        "image_budget": 30,
        "image_format": "jpeg",
        "compaction": False,
        "quiet_tools": provenance["context"]["quiet_tools"],
    }


def test_an_attached_serve_is_finished_and_not_started(monkeypatch, tmp_path):
    cfg, _world, served, _, _ = setup(monkeypatch, tmp_path)
    cfg = replace(cfg, serve_url="http://serve:8770")

    def started(*args, **kwargs):
        raise AssertionError("an attached run starts no serve")

    monkeypatch.setattr(e, "launch", started)
    monkeypatch.setattr(e, "list_episodes", started)
    served.launched = {"episode": "only"}
    monkeypatch.setattr(e, "attach", lambda url, scenario: (served, ("only",)))
    # The serve holds the benchmark's endpoint, not this process.
    monkeypatch.delenv("LUDIUS_LLM_BASE_URL")
    monkeypatch.delenv("LUDIUS_LLM_API_KEY")
    (only(cfg) / "simulator").mkdir(parents=True)
    e.evaluate(cfg)
    assert served.stopped
    assert status(only(cfg))["state"] == "complete"
    record = json.loads((only(cfg) / "provenance.json").read_text())
    assert (record["ludius_source_sha256"], record["serve_url"]) == (None, "http://serve:8770")


def test_attach_holds_the_serve_to_the_scenario(monkeypatch):
    from ludius_agent.runner import launcher

    def handle(request):
        assert request.url.path == "/identity"
        return httpx.Response(200, json={"scenario": "other", "episodes": []})

    monkeypatch.setattr(
        launcher,
        "ServeClient",
        lambda url, timeout: ServeClient(url, transport=httpx.MockTransport(handle)),
    )
    with pytest.raises(RuntimeError, match="not 'emily-alone'"):
        launcher.attach("http://serve:8770", "emily-alone")


def test_an_attached_serve_keeps_its_own_human_model(tmp_path):
    with pytest.raises(ValueError, match="--human-model"):
        config(tmp_path, serve_url="http://serve:8770", human_model=GLM)


def test_an_attached_serve_is_alive_while_it_answers_nothing(monkeypatch):
    from ludius_agent.runner import launcher

    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen()
        port = busy.getsockname()[1]
        launcher.AttachedServe(f"http://127.0.0.1:{port}").require_alive()
    with pytest.raises(RuntimeError, match="is gone"):
        launcher.AttachedServe(f"http://127.0.0.1:{port}").require_alive()
