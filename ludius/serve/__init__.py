"""Serve: the four-call surface, served.

A control system that is a machine reaches the benchmark through these routes
and nothing else — the same four calls `ludius.capabilities` hands a Python
caller and, at `/environment`, public room metadata and the household's week-long norms, `/history`
(the week's earlier scenes) for a run built with them, plus what a runner needs around a run: `/identity` (what run this is)
and `/log` (the run's own record, fetched for archiving). The log carries the
unmasked ground truth, so an evaluation must never hand `/log` or `/identity`
to the system under evaluation — that discipline is the runner's, not this
server's, because a run stopped early still has to be archivable.

`debug_ui` mounts this same router and adds its operator screens on top, so
the four-call plumbing exists once. The headless entry is `python -m serve`.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from ludius.capabilities import (
    Benchmark,
    CommandInvalid,
    CommandRefused,
    EpisodeOver,
    InvalidUntil,
    NoHistory,
    NoRenderer,
)


def new_run_dir(root: Path, scenario: str) -> Path:
    """A run folder under `root` named by the scenario and the time to the
    microsecond: two boots in one second must not share a log, which refuses
    to write over a run."""
    return root / f"{scenario}-{datetime.now():%Y%m%d-%H%M%S-%f}"


def benchmark_router(bench: Callable[[], Benchmark]) -> APIRouter:
    """The routes over a live Benchmark.

    `bench` is a callable because the debug page rebuilds its Benchmark in place
    (switch, jump, reset); every request reads the current one. All handlers
    are `async def` for the reason the debug page's were: bpy is main-thread
    only, so everything stays on the event loop.
    """
    router = APIRouter()

    @router.get("/environment")
    async def environment() -> dict:
        return bench().environment()

    @router.get("/commands")
    async def commands() -> dict:
        return bench().command_schemas()

    @router.get("/observation")
    async def observation() -> dict:
        # The surface, pure — no operator context. The week's structure is the
        # evaluation's own secret; the debug page header derives it outside and
        # serves it on a route of its own.
        return bench().scene_observation()

    @router.get("/event")
    async def event() -> dict:
        return {"event": bench().event()}

    @router.post("/issue")
    async def issue(command: dict) -> dict:
        try:
            return bench().issue(command)
        except CommandRefused as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except CommandInvalid as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/advance")
    async def advance(body: dict | None = None) -> dict:
        # `until` is the engine's brake: no event at or before it means a null
        # event with the clock parked there. The debug page posts no body; a
        # control system that measures quiet posts {"until": <isoformat>}.
        until = body.get("until") if body else None
        try:
            # TypeError beside ValueError: fromisoformat answers a non-string
            # bound ({"until": 123}) with TypeError, and that is the same bad
            # request, not a server error. `is not None`, not truthiness: an
            # explicit empty bound is a bad bound, never "no bound".
            bound = datetime.fromisoformat(until) if until is not None else None
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        try:
            return {"event": bench().advance(bound)}
        except InvalidUntil as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/forfeit")
    async def forfeit() -> dict:
        try:
            return {"event": bench().forfeit()}
        except EpisodeOver as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @router.get("/identity")
    async def identity() -> dict:
        return bench().identity()

    @router.get("/log")
    async def log() -> FileResponse:
        # The run so far, as the bytes the scorer will read. The log is
        # append-only and every write closes the file, so fetching mid-run is
        # safe and fetching after the last advance is the whole record.
        return FileResponse(bench().log.path, media_type="application/x-ndjson")

    @router.get("/view/{key}")
    async def view(key: str) -> FileResponse:
        try:
            return FileResponse(bench().view_path(key), media_type="image/png")
        except NoRenderer as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @router.get("/view/{key}/faces")
    async def view_faces(key: str) -> dict:
        try:
            return {"faces": bench().view_faces(key)}
        except NoRenderer as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @router.get("/history")
    async def history() -> dict:
        try:
            return {"scenes": bench().history()}
        except NoHistory as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    return router
