"""The runner's outer ring, without a live process.

The path pin is the important one: the launcher names a path into another
project, and the pin lives in the component that reads it: this test is where
a move of ludius or its serve breaks first.
"""

from __future__ import annotations

import json

import httpx
import pytest
from serve_double import World

from ludius_agent.environment import ServeClient
from ludius_agent.runner import archive, require_ludius_root


def test_the_ludius_path_pin() -> None:
    root = require_ludius_root()
    # The checkout, and serve inside it: the module the launch
    # command names. Moving either breaks here, not at a dead boot.
    assert (root / "pyproject.toml").is_file()
    assert (root / "serve" / "__main__.py").is_file()


def test_archive_keeps_the_record(tmp_path) -> None:
    world = World()
    world.identity = {"scenario": "scripted", "house_key": "abc"}
    world.log_lines = [{"record": "run", "identity": {"scenario": "scripted"}}]
    with ServeClient("http://serve", transport=httpx.MockTransport(world.handle)) as client:
        kept = archive(client, tmp_path / "run")
        assert kept == tmp_path / "run" / "benchmark"
        assert kept.joinpath("run.jsonl").read_bytes() == client.log()
        assert json.loads(kept.joinpath("identity.json").read_text()) == world.identity

        # A rerun is a new run in a new directory — the same rule the
        # benchmark's own log enforces on its side.
        with pytest.raises(FileExistsError):
            archive(client, tmp_path / "run")


def test_a_failed_archive_does_not_block_the_retry(tmp_path) -> None:
    """benchmark/ existing always means the archive completed.

    A fetch that dies partway leaves only staging debris, never the completed
    marker — so the retry goes through instead of being refused by the wreck
    of the first attempt.
    """
    broken = ServeClient(
        "http://serve",
        transport=httpx.MockTransport(lambda request: httpx.Response(500, json={"detail": "x"})),
    )
    with broken, pytest.raises(httpx.HTTPStatusError):
        archive(broken, tmp_path)
    assert not (tmp_path / "benchmark").exists()

    with ServeClient("http://serve", transport=httpx.MockTransport(World().handle)) as client:
        kept = archive(client, tmp_path)
        assert kept.joinpath("run.jsonl").is_file()


def test_failed_boot_retains_cleanup_failure(monkeypatch, tmp_path):
    from ludius_agent.runner import launcher

    monkeypatch.setattr(launcher.subprocess, "Popen", lambda *a, **kw: object())

    def boot(*args):
        raise ValueError("boot detail")

    def stop(self):
        self._log.close()
        raise OSError("cleanup detail")

    monkeypatch.setattr(launcher, "_wait_until_ready", boot)
    monkeypatch.setattr(launcher.LaunchedServe, "stop", stop)
    (tmp_path / "run").mkdir()
    with pytest.raises(BaseExceptionGroup) as error:
        launcher.launch("emily-alone", tmp_path / "run", ludius_root=require_ludius_root())
    assert [type(e) for e in error.value.exceptions] == [ValueError, OSError]


def test_launch_passes_width_episode_history_and_human_model(monkeypatch, tmp_path):
    from ludius_agent.runner import launcher

    captured = []

    class Process:
        def poll(self):
            return 0

    def spawn(command, **kwargs):
        import socket

        fd = int(command[command.index("--fd") + 1])
        assert kwargs["pass_fds"] == (fd,)
        # No env given: serve inherits this environment, the benchmark's endpoint included.
        assert "env" not in kwargs
        with (
            socket.fromfd(fd, socket.AF_INET, socket.SOCK_STREAM) as reserved,
            socket.socket() as contender,
            pytest.raises(OSError),
        ):
            contender.bind(reserved.getsockname())
        captured.append(command)
        return Process()

    monkeypatch.setattr(launcher.subprocess, "Popen", spawn)
    monkeypatch.setattr(launcher, "_wait_until_ready", lambda *args: None)
    with launcher.launch(
        "emily-alone", tmp_path, ludius_root=require_ludius_root(), render_width=2048
    ):
        assert captured[0][captured[0].index("--width") + 1] == "2048"
        assert captured[0][captured[0].index("--human-model") + 1] == "z-ai/glm-5.3-flash"
        assert not {"--episode", "--history"} & set(captured[0])
    (tmp_path / "one").mkdir()
    with launcher.launch(
        "emily-alone",
        tmp_path / "one",
        ludius_root=require_ludius_root(),
        episode="introduction",
        history=True,
        human_model="openrouter/z-ai/glm-5.3-flash",
    ):
        command = captured[1]
        assert command[command.index("--human-model") + 1] == "openrouter/z-ai/glm-5.3-flash"
        assert command[command.index("--run-dir") + 1] == str(
            (tmp_path / "one/simulator").resolve()
        )
        assert command[command.index("--episode") + 1] == "introduction"
        assert command[: command.index("python")] == [
            *("uv", "run", "--frozen"),
            *("--group", "ui"),
        ]
        assert "--history" in command


def test_spawn_failure_releases_socket_and_log(monkeypatch, tmp_path):
    import socket

    from ludius_agent.runner import launcher

    captured = {}

    def spawn(command, **kwargs):
        fd = kwargs["pass_fds"][0]
        with socket.fromfd(fd, socket.AF_INET, socket.SOCK_STREAM) as listener:
            captured["address"] = listener.getsockname()
        captured["log"] = kwargs["stdout"]
        raise OSError("spawn failed")

    monkeypatch.setattr(launcher.subprocess, "Popen", spawn)
    with pytest.raises(OSError, match="spawn failed"):
        launcher.launch("emily-alone", tmp_path, ludius_root=require_ludius_root())
    assert captured["log"].closed
    with socket.socket() as listener:
        listener.bind(captured["address"])


def listing(monkeypatch, stdout, returncode=0):
    import subprocess

    from ludius_agent.runner import launcher

    asked = []

    def run(command, **kwargs):
        asked.append((command, kwargs["cwd"], kwargs["timeout"]))
        return subprocess.CompletedProcess(command, returncode, stdout, "no such scenario")

    monkeypatch.setattr(launcher.subprocess, "run", run)
    return launcher, asked


def test_list_episodes_asks_serve_for_the_week(monkeypatch):
    week = [{"day": "Monday", "episode": "introduction"}, {"day": "Tuesday", "episode": "soda"}]
    launcher, asked = listing(monkeypatch, json.dumps(week))
    assert launcher.list_episodes("emily-alone", require_ludius_root(), timeout=45) == (
        "introduction",
        "soda",
    )
    command, cwd, timeout = asked[0]
    assert timeout == 45
    assert command[-3:] == ["--scenario", "emily-alone", "--list-episodes"]
    assert "memory" not in command and cwd == require_ludius_root()


def test_list_episodes_rejects_a_failed_or_empty_listing(monkeypatch):
    launcher, _ = listing(monkeypatch, "", returncode=2)
    with pytest.raises(RuntimeError, match="no such scenario"):
        launcher.list_episodes("absent", require_ludius_root(), timeout=45)
    launcher, _ = listing(monkeypatch, "[]")
    with pytest.raises(ValueError, match="no usable week"):
        launcher.list_episodes("emily-alone", require_ludius_root(), timeout=45)


def test_serve_writes_where_scoring_reads(monkeypatch, tmp_path):
    """Everything scoring reads of an episode folder sits under one folder
    (ludius's `tests/golden/episode/`), and that folder is serve's `--run-dir`."""
    from ludius_agent.runner import launcher

    golden = require_ludius_root() / "tests" / "golden" / "episode"
    (top,) = {path.relative_to(golden).parts[0] for path in golden.rglob("*") if path.is_file()}
    commands = []

    class Process:
        def poll(self):
            return 0

    monkeypatch.setattr(
        launcher.subprocess, "Popen", lambda command, **_: commands.append(command) or Process()
    )
    monkeypatch.setattr(launcher, "_wait_until_ready", lambda *args: None)
    with launcher.launch("emily-alone", tmp_path, ludius_root=require_ludius_root()):
        pass
    command = commands[0]
    assert command[command.index("--run-dir") + 1] == str((tmp_path / top).resolve())
