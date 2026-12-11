"""Starts one benchmark process and owns its lifetime.

One episode is one serve process: launch it, wait
for `/identity` to answer for the right scenario, hand out clients, shut it
down. The ludius checkout is this repository's own `ludius/`, supplied
explicitly or relative to the working directory and validated before anything
is spawned. Its prerequisites (the venv, the assets, the installed week) are
ludius's README's to describe, not this module's to install: a boot that dies
for missing them leaves the reason in the episode's `serve.log`.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import time
from pathlib import Path
from types import TracebackType
from typing import IO
from urllib.parse import urlsplit

import httpx

from ludius_agent.environment import ServeClient
from ludius_agent.runner.config import HUMAN_MODEL, NAME
from ludius_agent.runner.interrupts import Interrupts

# Where ludius's own model calls go (its `chat.BASE_URL_VAR` and
# `chat.KEY_VAR`); the served process inherits them from this one. The seam is
# HTTP, so they are named here.
BENCHMARK_ENDPOINT = ("LUDIUS_LLM_BASE_URL", "LUDIUS_LLM_API_KEY")


#: How serve starts in the checkout; ludius's README uses the same line.
_SERVE = ["uv", "run", "--frozen", "--group", "ui", "python", "-m", "serve"]


_POLL_SECONDS = 0.5
_STOP_SECONDS = 10.0


def _tail(path: Path, size: int) -> str:
    """The file's last `size` bytes — a dead uv sync can leave megabytes."""
    with path.open("rb") as fh:
        fh.seek(0, 2)
        fh.seek(max(0, fh.tell() - size))
        return fh.read().decode(errors="replace")


class LaunchedServe:
    """One live serve process: its URL, its clients, and its shutdown."""

    def __init__(self, process: subprocess.Popen, base_url: str, log: IO[bytes]) -> None:
        self._process = process
        self._log = log
        self.base_url = base_url

    def client(self) -> ServeClient:
        return ServeClient(self.base_url, timeout=30)

    def require_alive(self) -> None:
        if self._process.poll() is not None:
            raise RuntimeError("serve exited during evaluation")

    def stop(self) -> None:
        if self._process.poll() is None:
            self._process.terminate()
            try:
                self._process.wait(_STOP_SECONDS)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait()
        self._log.close()

    def __enter__(self) -> LaunchedServe:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.stop()


class AttachedServe:
    """A serve started outside this process, as in a container beside it: its
    URL, its clients, and the call that ends it."""

    def __init__(self, base_url: str) -> None:
        self.base_url = base_url.rstrip("/")

    def client(self) -> ServeClient:
        return ServeClient(self.base_url, timeout=30)

    def require_alive(self) -> None:
        # A connection, not a request: serve answers nothing while it renders
        # (a CPU panorama took 95 s), but the kernel still accepts the
        # connection. A serve that has gone refuses it.
        address = urlsplit(self.base_url)
        port = address.port or (443 if address.scheme == "https" else 80)
        try:
            socket.create_connection((address.hostname, port), timeout=10).close()
        except OSError as error:
            raise RuntimeError(f"serve at {self.base_url} is gone: {error}") from error

    def stop(self) -> None:
        httpx.post(f"{self.base_url}/finish", timeout=30).raise_for_status()


def attach(base_url: str, scenario: str) -> tuple[AttachedServe, tuple[str, ...]]:
    """The serve at `base_url`, held to `scenario`, and the episodes it runs."""
    served = AttachedServe(base_url)
    with served.client() as client:
        identity = client.identity()
    _require_scenario(identity, scenario)
    return served, tuple(row["episode"] for row in identity["episodes"])


def _require_scenario(identity: dict, scenario: str) -> None:
    if identity["scenario"] != scenario:
        raise RuntimeError(f"the server is running {identity['scenario']!r}, not {scenario!r}")


def require_benchmark_endpoint() -> None:
    """The benchmark's own endpoint set in this environment, or a crash before
    any boot: a served process without it fails on its first model call."""
    missing = [var for var in BENCHMARK_ENDPOINT if not os.environ.get(var, "").strip()]
    if missing:
        raise ValueError(f"the benchmark's models need {' and '.join(missing)}")


def launch(
    scenario: str,
    run_dir: Path,
    *,
    ludius_root: Path,
    episode: str | None = None,
    history: bool = False,
    no_renderer: bool = False,
    render_width: int = 1920,
    ready_timeout: float = 120.0,
    human_model: str = HUMAN_MODEL,
    interrupts: Interrupts | None = None,
) -> LaunchedServe:
    """Boot serve for one scenario and wait until `/identity` answers for it.

    `human_model` is the model serve has play the people.
    `episode` serves that one week entry alone; `history` has the server
    answer `/history` with the week's earlier scenes, and refuses the boot when
    the scenario's `grading.json` lacks a scene's dialogue.

    `ludius_root` and `render_width` are validated by the caller
    (`RunConfig`, `require_ludius_root`). The caller must exclusively claim
    `run_dir` before launch. The server's own
    output lands there as `serve.log`, so a dead boot leaves its reason on
    disk rather than in a lost pipe.
    """
    log_path = run_dir / "serve.log"
    log = log_path.open("xb")
    command = [*_SERVE, "--scenario", scenario]
    command += ["--width", str(render_width)]
    command += ["--run-dir", str(run_dir.resolve() / "simulator")]
    command += ["--human-model", human_model]
    if episode is not None:
        command += ["--episode", episode]
    if history:
        command.append("--history")
    if no_renderer:
        command.append("--no-renderer")
    try:
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
            process = subprocess.Popen(
                [*command, "--fd", str(listener.fileno())],
                pass_fds=(listener.fileno(),),
                cwd=ludius_root,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
    except BaseException:
        if interrupts is not None:
            interrupts.cleaning = True
        # A spawn that never happened (uv missing, permissions) still owns
        # the handle it was given.
        log.close()
        raise

    served = LaunchedServe(process, f"http://127.0.0.1:{port}", log)
    try:
        _wait_until_ready(served, scenario, log_path, ready_timeout)
    except BaseException as primary:
        if interrupts is not None:
            interrupts.cleaning = True
        # Whatever refused the boot — the deadline, a dead process, a wrong
        # scenario, or something unexpected — must not orphan the process or
        # its log handle.
        try:
            served.stop()
        except BaseException as cleanup:
            raise BaseExceptionGroup("serve boot and cleanup failed", [primary, cleanup]) from None
        raise
    return served


def list_episodes(scenario: str, ludius_root: Path, *, timeout: float) -> tuple[str, ...]:
    """The scenario's week in run order, asked of ludius itself.

    This suite never imports the benchmark, so the week is read through the
    serve module a run is served by. Nothing is built and no house is loaded.
    Bounded like every other wait on that checkout: a first `uv run` there can
    sync an environment, and a stuck one must not hang a run that has not begun.
    """
    listed = subprocess.run(
        [*_SERVE, "--scenario", scenario, "--list-episodes"],
        cwd=ludius_root,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if listed.returncode != 0:
        raise RuntimeError(f"serve could not list {scenario!r}:\n{listed.stderr[-2000:]}")
    week = json.loads(listed.stdout)
    names = tuple(entry["episode"] for entry in week)
    # Each name becomes a run directory, so it is held to a slug here.
    if (
        not names
        or len(set(names)) != len(names)
        or not all(NAME.fullmatch(name) for name in names)
    ):
        raise ValueError(f"{scenario!r} lists no usable week: {names}")
    return names


def _wait_until_ready(
    served: LaunchedServe, scenario: str, log_path: Path, ready_timeout: float
) -> None:
    deadline = time.monotonic() + ready_timeout
    while True:
        if served._process.poll() is not None:
            tail = _tail(log_path, 2000)
            raise RuntimeError(
                f"serve exited {served._process.returncode} before it answered; "
                f"its output is {log_path}:\n{tail}"
            )
        try:
            answer = httpx.get(f"{served.base_url}/identity", timeout=2.0)
        except httpx.TransportError:
            # Not up yet. The deadline is what bounds this, and a dead process
            # is caught above — polling is the mechanism, not a fallback.
            answer = None
        if answer is not None:
            # A non-2xx here is NOT "still booting": serve binds its socket
            # only after the Benchmark is built (serve/__main__.py boots, then
            # uvicorn runs), so a listener answering errors is the wrong
            # server on the port — crash with its status, not a full wait.
            answer.raise_for_status()
            _require_scenario(answer.json(), scenario)
            return
        if time.monotonic() > deadline:
            raise RuntimeError(
                f"serve gave no answer within {ready_timeout:.0f}s; its output is {log_path}"
            )
        time.sleep(_POLL_SECONDS)
