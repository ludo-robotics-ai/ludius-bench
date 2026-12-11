"""Serve one scenario headless: the four-call router and nothing else.

    uv run --frozen --group ui python -m serve --scenario emily-alone
    uv run --frozen --group ui python -m serve --scenario emily-alone --episode introduction
    uv run --frozen --group ui python -m serve --scenario emily-alone --list-episodes

This command line is serve's contract — an eval runner launches
exactly this. Unlike the debug page there is no scenario switching, no jump and
no reset: one process is one run, and a new run is a new process. A scenario
that cannot build crashes the boot, so a launcher reads the exit rather than
a half-alive server.
"""

from __future__ import annotations

import argparse
import json
import socket
from pathlib import Path

import uvicorn
from fastapi import FastAPI

from ludius.capabilities import (
    COMPONENT,
    HUMAN_MODEL,
    Benchmark,
    RenderConfig,
    build,
    load_scenario,
    parse_human_model,
)
from serve import benchmark_router, new_run_dir


def make_app(bench: Benchmark) -> FastAPI:
    app = FastAPI()
    app.include_router(benchmark_router(lambda: bench))

    @app.post("/finish")
    async def finish() -> dict:
        # How a runner that did not start this process (a container beside it)
        # ends the run; a runner that did start it stops the process instead.
        app.state.server.should_exit = True
        return {"finishing": True}

    return app


def boot(argv: list[str] | None = None) -> tuple[FastAPI, Benchmark, argparse.Namespace]:
    """Arguments to a running app — everything but the port binding, so the
    suite can drive the booted door without a socket."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scenario", required=True, help="the scenario to run")
    selection = ap.add_mutually_exclusive_group()
    selection.add_argument(
        "--first-episode", help="begin at this episode within the validated scenario"
    )
    selection.add_argument("--episode", help="run this one episode and end the run with it")
    selection.add_argument(
        "--list-episodes",
        action="store_true",
        help="print the week in run order as JSON and exit; nothing is built",
    )
    address = ap.add_mutually_exclusive_group()
    address.add_argument("--port", type=int, default=8770)
    address.add_argument("--fd", type=int, help="inherit a bound loopback TCP socket")
    ap.add_argument(
        "--host", default="127.0.0.1", help="the address --port binds; 0.0.0.0 in a container"
    )
    ap.add_argument("--width", type=int, default=RenderConfig.model_fields["width"].default)
    ap.add_argument("--samples", type=int, default=RenderConfig.model_fields["samples"].default)
    ap.add_argument("--no-renderer", action="store_true", help="serve the loop without Blender")
    ap.add_argument(
        "--history",
        action="store_true",
        help="answer /history from the scenario's grading.json (its successful dialogues)",
    )
    ap.add_argument(
        "--human-model",
        type=parse_human_model,
        default=HUMAN_MODEL,
        help="the model that plays the people: their reactions, the lines they compose "
        "and the checks on those lines, named by its OpenRouter id or by a name ending "
        "in '/' and that id (default %(default)s); the matcher's model is fixed",
    )
    ap.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="where this run's log lands (default: tmp/serve/<scenario>-<stamp>/)",
    )
    args = ap.parse_args(argv)
    if args.fd is not None and args.host != "127.0.0.1":
        ap.error("--host binds --port; an inherited --fd socket is already bound")
    if args.list_episodes:
        week = load_scenario(args.scenario).file.week
        print(json.dumps([{"day": entry.day, "episode": entry.episode} for entry in week]))
        raise SystemExit(0)
    run_dir = args.run_dir or new_run_dir(COMPONENT / "tmp" / "serve", args.scenario)
    bench = build(
        args.scenario,
        run_dir,
        config=RenderConfig(width=args.width, samples=args.samples),
        with_renderer=not args.no_renderer,
        first_episode=args.episode or args.first_episode,
        last_episode=args.episode,
        with_history=args.history,
        human_model=args.human_model,
    )
    return make_app(bench), bench, args


def main() -> None:
    app, bench, args = boot()
    print(f"run: {bench.run_dir}", flush=True)
    if args.fd is None:
        print(f"four calls -> http://{args.host}:{args.port}", flush=True)
        app.state.server = uvicorn.Server(
            uvicorn.Config(app, host=args.host, port=args.port, workers=1)
        )
        app.state.server.run()
    else:
        with socket.socket(fileno=args.fd) as listener:
            if listener.family != socket.AF_INET or listener.type != socket.SOCK_STREAM:
                raise ValueError("--fd requires a bound loopback TCP socket")
            host, port = listener.getsockname()
            if host != "127.0.0.1" or port == 0:
                raise ValueError("--fd requires a bound loopback TCP socket")
            print(f"four calls -> http://{host}:{port}", flush=True)
            app.state.server = uvicorn.Server(uvicorn.Config(app, workers=1))
            app.state.server.run(sockets=[listener])


if __name__ == "__main__":
    main()
