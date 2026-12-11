"""The debug page: a person drives a rollout by hand, and reads a scenario.

    uv run --frozen --group ui python -m debug_ui.server [--scenario emily-alone]
        [--human-model openrouter/z-ai/glm-5.3-flash]

One process holds one simulator — bpy is main-thread only, so live Benchmark
and render calls stay on uvicorn's event loop. Read-only scenario listing runs
in a worker thread; the live Benchmark is rebuilt in place when the operator
switches scenario.

Four things this page needs that the four calls do not give:
  * `/scenarios` — every scenario on disk (the component's own, plus any the
    generator wrote under scenarios/generated), with whether the runtime can
    load its complete stored week.
  * `/week` — the selected scenario's whole week: each episode's yields and
    requires, resolved into the plant→payoff links that make it a week and not
    seven days. This is read straight off the scenario files; the simulator
    never sees it.
  * `/ground_truth` — the active episode's reference trajectory and grading
    contract, read from grading.json for the operator, never replayed as actions.
  * `/operator/evaluation` shows the live run's evaluation projection and saved
    scoring attempts. It is read-only and never enters the robot surface.

The four-call surface itself — /commands /observation /event /issue /advance
/view, plus /identity and /log — is mounted from `serve/`, so its
plumbing exists once. `/episode_context` is the page's own: the header's
orientation, derived from the files and the clock, deliberately not on the
surface a control system sees.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from datetime import datetime, time, timedelta
from pathlib import Path

import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import ValidationError

from ludius.capabilities import (
    COMPONENT,
    HUMAN_MODEL,
    Benchmark,
    RenderConfig,
    build,
    load_scenario,
    parse_human_model,
    scenario_dirs,
)
from ludius.scenarios import (
    AXES,
    GRADING,
    KEY,
    WEEKDAYS,
    AxesFile,
    GradingFile,
    KeyFile,
    Scenario,
)
from serve import benchmark_router, new_run_dir

STATIC = Path(__file__).parent / "static"


def _sidecar(model, scenario: Scenario, name: str):
    """The sidecar `name` beside the scenario, read through `model`, or None when
    the scenario has none."""
    path = scenario.root / name
    if not path.is_file():
        return None
    try:
        return model.load(path)
    except (json.JSONDecodeError, UnicodeError, OSError) as error:
        raise HTTPException(status_code=409, detail=f"Cannot read {name}: {error}") from error
    except ValidationError as error:
        wrong = "; ".join(
            ": ".join([*([".".join(map(str, e["loc"]))] if e["loc"] else []), e["msg"]])
            for e in error.errors(include_url=False, include_input=False)
        )
        raise HTTPException(status_code=409, detail=f"Invalid {name}: {wrong}") from error


def ground_truth(scenario: Scenario, episode: str) -> dict:
    """Read the optional evaluator artifact without adding it to robot observations."""
    if episode not in scenario.episodes:
        raise HTTPException(status_code=404, detail=f"unknown episode: {episode}")
    result = {
        "scenario": scenario.file.id,
        "episode": episode,
        "status": "unavailable",
        "grading": None,
    }
    grading = _sidecar(GradingFile, scenario, GRADING)
    if grading is None:
        return {**result, "reason": "This scenario has no grading.json reference artifact."}
    row = grading.by_episode().get(episode)
    if row is None:
        return {**result, "reason": "No grading contract is recorded for this episode."}
    result["grading"] = row.model_dump(mode="json", exclude_unset=True)
    if not row.scored:
        # Published weeks leave many unscored rows without a reason; they are
        # still unscored, and the page shows them as such.
        return {**result, "status": "unscored", "reason": row.reason}
    if row.gt_trajectory is None:
        return {**result, "reason": "No GT trajectory is recorded for this episode."}
    return {**result, "status": "available"}


def _item_chip(item, day_index: int) -> dict:
    """One yields/requires item as a chip: its kind, a short label, and the key
    the placement checker matches it by on the day it lands (`match_key`)."""
    if item.kind == "identity":
        label = f"id:{item.person}"
    elif item.kind == "situation":
        label = f"sit:{item.person}:{item.id}{item.at}"
    else:
        label = f"{item.kind[:4]}:{item.person}:{item.id}"
    key = "|".join(str(part) for part in item.match_key(day_index))
    return {"kind": item.kind, "label": label, "key": key}


def week_structure(scenario: Scenario) -> dict:
    """The whole week, with yields/requires resolved into plant→payoff links.

    Mirrors the placement checker's matching: an item with no time matches by
    identity; a situation matches on its resolved absolute day, so a Tuesday
    +3d plant and a Friday +0d payoff line up.
    """
    # The written order IS the run order — the loader refuses a week whose
    # entries run backwards or overlap (placement's running-order check, pinned
    # by test_scenario's calendar-runs-forward and windows-may-not-overlap
    # cases). Both the offered/used computation below and Live.episode_context()
    # lean on that; re-sorting here would only hide a file the loader would
    # never accept.
    order = list(scenario.file.week)
    # The axis tags beside the episodes (which social capability each probes),
    # if the generator wrote them. Read here, shown by the page, never simulated.
    axes = _sidecar(AxesFile, scenario, AXES)
    axes = axes.model_dump(mode="json", exclude_unset=True) if axes else {}
    # Resolve every item to a match key that carries the day where it matters.
    grading = _sidecar(GradingFile, scenario, GRADING)
    unscored = {row.episode for row in grading.episodes if not row.scored} if grading else set()
    offered: dict[str, int] = {}  # match key -> earliest day it is yielded
    episodes = []
    for entry in order:
        day_i = WEEKDAYS.index(entry.day)
        ep = scenario.episodes[entry.episode]

        yields = [_item_chip(item, day_i) for item in ep.yields]
        requires = [_item_chip(item, day_i) for item in ep.requires]
        for y in yields:
            offered.setdefault(y["key"], day_i)
        episodes.append(
            {
                "day": entry.day,
                "day_index": day_i,
                "id": ep.id,
                "axis": axes.get(ep.id),
                "scored": ep.id not in unscored,
                "hours": list(ep.window()),
                "user_models": {
                    owner: model.model_dump(mode="json") for owner, model in ep.user_models.items()
                },
                "norms": list(ep.norms),
                "rules": list(ep.rules),
                "setup": ep.setup.model_dump(mode="json", exclude_none=True),
                "evaluation": ep.evaluation.model_dump(mode="json", exclude_none=True)
                if ep.evaluation
                else None,
                "termination": ep.termination.model_dump(mode="json", exclude_none=True)
                if ep.termination
                else None,
                "yields": yields,
                "requires": requires,
                "people": [
                    {"person": p.person, "at": p.at, "occupation": p.occupation} for p in ep.people
                ],
            }
        )

    # Second pass: annotate each requires with the day its hint was offered, and
    # each yields with whether a later episode leans on it. This is the graph.
    used: set[str] = set()
    for ep in episodes:
        for r in ep["requires"]:
            src = offered.get(r["key"])
            r["from_day"] = WEEKDAYS[src] if src is not None and src < ep["day_index"] else None
            if r["from_day"] is not None:
                used.add(r["key"])
    for ep in episodes:
        for y in ep["yields"]:
            y["used"] = y["key"] in used

    # Optional hidden cast profiles are for the operator, never the robot.
    key = _sidecar(KeyFile, scenario, KEY)
    key = key.model_dump(mode="json", exclude_unset=True) if key else {}

    return {
        "id": scenario.file.id,
        "starts": scenario.file.starts.isoformat(),
        "cast": list(scenario.cast),
        "relationship": key.get("relationship"),
        "cast_profiles": key.get("cast", {}),
        "household_norms": scenario.file.week_norms(),
        "room_use": key.get("room_use", {}),
        "runnable": True,
        "weekdays": list(WEEKDAYS),
        "episodes": episodes,
    }


# --- the one live simulator ----------------------------------------------


class Live:
    """Holds the one live Benchmark and rebuilds it when the scenario changes.

    The debug page rides the core runtime — build() is the one assembly door, and
    the week runner is the one the benchmark itself runs. What the debug page adds
    is operator orientation, derived here from the scenario files and the
    clock: the four-call surface carries no episode metadata, because the
    week's structure is the evaluation's own secret and the debug page is not the
    robot.
    """

    def __init__(
        self,
        config: RenderConfig,
        with_renderer: bool,
        runs_root: Path,
        human_post=None,
        human_model: str = HUMAN_MODEL,
    ) -> None:
        self.config = config
        self.with_renderer = with_renderer
        self.human_post = human_post
        self.human_model = human_model
        # The caller says where runs land — main() picks the page's own tmp/,
        # tests their tmp_path — so driving never writes outside it.
        self.runs_root = runs_root
        self.scenario_id: str | None = None
        self.scenario: Scenario | None = None
        self.bench: Benchmark | None = None

    def _run_dir(self, scenario_id: str) -> Path:
        # A jump or reset rebuilds within the second the run started in.
        return new_run_dir(self.runs_root, scenario_id)

    def _build(self, scenario_id: str) -> None:
        human_options = {"human_model": self.human_model}
        if self.human_post is not None:
            human_options["human_post"] = self.human_post
        try:
            bench = build(
                scenario_id,
                self._run_dir(scenario_id),
                config=self.config,
                with_renderer=self.with_renderer,
                **human_options,
            )
        except LookupError as missing:
            raise HTTPException(status_code=404, detail=str(missing)) from missing
        except FileNotFoundError as unbaked:
            raise HTTPException(status_code=409, detail=str(unbaked)) from unbaked
        self._replace(bench)
        self.scenario = bench.scenario
        self.scenario_id = scenario_id

    def _replace(self, bench: Benchmark) -> None:
        """Make `bench` the live run and close the log of the one it replaces."""
        if self.bench is not None:
            self.bench.log.close()
        self.bench = bench

    def run(self, scenario_id: str) -> dict:
        # Already live and warm: reuse it rather than reloading the robot and
        # reheating the render cache, which is ~100 s the browser should not pay
        # every time the page opens on the scenario that is already running.
        if scenario_id == self.scenario_id and self.bench is not None:
            return {"note": f"{scenario_id} already live"}
        self._build(scenario_id)
        return {"note": f"driving {scenario_id} live", "episodes": len(self.scenario.file.week)}

    def jump(self, episode: str) -> None:
        """Start the run over from that episode, to the end of the week — a
        jump is a starting point, not an isolation, so clicking the first
        episode is the whole week again. Via fresh(), so the house and the
        Blender session carry over instead of reloading (~100 s a jump must
        not cost)."""
        try:
            bench = self.require().fresh(self._run_dir(self.scenario_id), first_episode=episode)
        except KeyError as missing:
            raise HTTPException(status_code=404, detail=str(missing)) from missing
        self._replace(bench)

    def reset(self) -> None:
        """The current selection over again — the whole week, or from the
        episode a jump chose. Run dirs accumulate on purpose: each is a run's
        record (its log, its resolutions), and the expensive state lives
        elsewhere (the render cache is house-scoped, the Blender session
        carries over)."""
        self._replace(self.require().fresh(self._run_dir(self.scenario_id)))

    def episode_context(self) -> dict:
        """Which entry of the written week the clock sits in — for the
        operator's header, computed off the files and the scene's instant.
        Nothing here touches the four-call surface the control system sees
        (the week's structure stays the evaluation's secret), and nothing
        recomputes a full observation on a polled endpoint. The reset target
        alone also reads the run's manifest — identity(), the runner-side
        door, a cheap dict over the already-composed plan — because only the
        run knows what a jump selected."""
        scenario = self.scenario
        now = self.require().sim.scene.at
        week = list(scenario.file.week)
        current = 0
        for i, entry in enumerate(week):
            day = scenario.file.starts + timedelta(days=WEEKDAYS.index(entry.day))
            start_min, _ = scenario.episodes[entry.episode].window()
            if datetime.combine(day, time()) + timedelta(minutes=start_min) <= now:
                current = i
        entry = week[current]
        # Where a reset lands: the current selection's opening, read off the
        # run's own manifest (identity lists exactly the selected entries) —
        # not wherever the clock is now.
        first = self.require().identity()["episodes"][0]["episode"]
        # The manifest's entries are a slice of the written week by
        # construction (Benchmark selects them from it), and never empty — a
        # range that selects nothing is refused at construction. So a miss
        # here is a broken Benchmark — crash saying so, not as a bare
        # StopIteration, which a coroutine would garble into an unrelated
        # RuntimeError.
        hits = [i for i, e in enumerate(week) if e.episode == first]
        if not hits:
            raise RuntimeError(
                f"the run's first episode {first!r} is not in {scenario.file.id}'s week"
            )
        # hits[0] is the run's actual start even if the week repeats the id:
        # a jump to a name the week places twice is refused by the selector,
        # and an unjumped run starts at the week's first entry.
        at = hits[0]
        start_min, _ = scenario.episodes[first].window()
        return {
            "episode": entry.episode,
            "episode_day": entry.day,
            "episode_index": current,
            "episode_count": len(week),
            "reset_to": {
                "episode": first,
                "day": week[at].day,
                "time": f"{start_min // 60:02d}:{start_min % 60:02d}",
                "index": at,
                "count": len(week),
            },
        }

    def require(self) -> Benchmark:
        if self.bench is None:
            raise HTTPException(status_code=409, detail="no scenario is live")
        return self.bench


def _scenario_listing() -> list[dict]:
    """Validate files only; never assemble a Benchmark or reach the renderer."""
    out = []
    for sid in scenario_dirs():
        # Listing reports an invalid artifact explicitly so the operator can
        # inspect the failure while other scenarios remain selectable.
        try:
            scenario = load_scenario(sid)
        except Exception as error:
            out.append({"id": sid, "episodes": None, "runnable": False, "error": str(error)})
        else:
            out.append({"id": sid, "episodes": len(scenario.file.week), "runnable": True})
    return out


def make_app(live: Live) -> FastAPI:
    app = FastAPI(title="ludius debug page", docs_url=None, redoc_url=None)

    @app.get("/", response_class=HTMLResponse)
    async def page() -> str:
        return (STATIC / "index.html").read_text()

    @app.get("/scenarios")
    async def scenarios() -> dict:
        out = await asyncio.to_thread(_scenario_listing)
        return {"scenarios": out, "active": live.scenario_id}

    @app.get("/week")
    async def week(scenario: str) -> dict:
        try:
            return week_structure(load_scenario(scenario))
        except LookupError as missing:
            raise HTTPException(status_code=404, detail=str(missing)) from missing

    @app.post("/run")
    async def run(body: dict) -> dict:
        scenario = body.get("scenario")
        if not scenario:
            raise HTTPException(status_code=400, detail="run needs a 'scenario'")
        return live.run(scenario)

    # --- the four-call surface, mounted from serve ----------------
    # One copy of the plumbing: what a control system sees comes from serve/,
    # and the page's own routes below are what the surface deliberately lacks.
    app.include_router(benchmark_router(live.require))

    @app.get("/episode_context")
    async def episode_context() -> dict:
        return live.episode_context()

    @app.get("/ground_truth")
    async def trajectory(episode: str | None = None) -> dict:
        live.require()
        current = episode if episode is not None else live.episode_context()["episode"]
        return ground_truth(live.scenario, current)

    @app.get("/operator/evaluation")
    async def evaluation() -> dict:
        return live.require().evaluation_results()

    @app.post("/reset")
    async def reset() -> dict:
        live.reset()
        return {"ok": True}

    @app.post("/jump")
    async def jump(body: dict) -> dict:
        episode = body.get("episode")
        if not episode:
            raise HTTPException(status_code=400, detail="jump needs an 'episode'")
        live.jump(episode)  # an unknown episode is jump()'s own KeyError -> 404
        return {"ok": True}

    @app.get("/map")
    async def house_map() -> dict:
        """A top-down of the house drawn from the real walk grid — the 25 cm
        cells a body fits in — with each walkable cell coloured by the room whose
        floor spot is nearest. So rooms show their true shape and relative size
        and tile the house instead of stacking bounding boxes; walls, furniture
        and the body-radius margin stay blank. Plus where the robot and each
        person stand right now. The operator's god-view — the robot reads its own
        position off the image, laid bare because the debug page is not the robot."""
        bench = live.require()
        places = bench.house.places
        grid = bench.sim.world.nav.grid
        scene = bench.sim.scene

        rooms = []
        anchor_xy: list[tuple[float, float]] = []
        anchor_room: list[int] = []
        for i, room in enumerate(places.rooms):
            floors = [(a.at[0], a.at[1]) for a in room.of_kind("floor")]
            cx = sum(p[0] for p in floors) / len(floors)
            cy = sum(p[1] for p in floors) / len(floors)
            rooms.append(
                {"name": room.name, "area": room.floor_area_m2, "index": i, "centroid": [cx, cy]}
            )
            for x, y in floors:
                anchor_xy.append((x, y))
                anchor_room.append(i)

        # Each walkable cell takes the room of its nearest floor spot. A cell is
        # one room's, so the drawing tiles rather than overlaps. numpy so the
        # ~cells x ~anchors nearest-search is a matrix op, not a Python loop.
        ax = np.array(anchor_xy)  # (N, 2)
        aroom = np.array(anchor_room)  # (N,)
        alphabet = "0123456789abcdefghijklmnopqrstuvwxyz"
        cellrooms: list[str] = []
        for iy in range(grid.ny):
            walk = grid.walk[iy]
            ixs = [ix for ix in range(grid.nx) if walk[ix] == "1"]
            row = ["."] * grid.nx
            if ixs:
                cx = grid.x0 + (np.array(ixs) + 0.5) * grid.step
                cy = grid.y0 + (iy + 0.5) * grid.step
                d = (ax[:, 0][None, :] - cx[:, None]) ** 2 + (ax[:, 1][None, :] - cy) ** 2
                for k, ix in enumerate(ixs):
                    row[ix] = alphabet[aroom[int(d[k].argmin())]]
            cellrooms.append("".join(row))

        def at_xy(place, anchor):
            an = places.room(place).anchor(anchor)
            return [an.at[0], an.at[1]]

        occupants = [
            {
                "who": "robot",
                "room": scene.robot.place,
                "xy": at_xy(scene.robot.place, scene.robot.at),
            }
        ]
        away = []
        for name, person in scene.people.items():
            # Out of the house (at work, out): no room, so not on the map — the
            # map is who is home, which is exactly what a person walking in sees.
            if person.place is None or person.at is None:
                away.append(name)
                continue
            occupants.append(
                {"who": name, "room": person.place, "xy": at_xy(person.place, person.at)}
            )
        return {
            "rooms": rooms,
            "grid": {
                "x0": grid.x0,
                "y0": grid.y0,
                "step": grid.step,
                "nx": grid.nx,
                "ny": grid.ny,
                "cellrooms": cellrooms,
            },
            "occupants": occupants,
            "away": away,
            "episode": live.episode_context()["episode"],
        }

    return app


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scenario", default="emily-alone", help="the scenario to drive live at boot")
    ap.add_argument("--width", type=int, default=RenderConfig.model_fields["width"].default)
    ap.add_argument("--samples", type=int, default=RenderConfig.model_fields["samples"].default)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument(
        "--human-model",
        type=parse_human_model,
        default=HUMAN_MODEL,
        help="the model that plays the people, named as serve --human-model names it",
    )
    ap.add_argument("--no-renderer", action="store_true", help="serve the loop without Blender")
    args = ap.parse_args()

    live = Live(
        RenderConfig(width=args.width, samples=args.samples),
        not args.no_renderer,
        runs_root=COMPONENT / "debug_ui" / "tmp",
        human_model=args.human_model,
    )
    print(f"boot: {live.run(args.scenario)['note']}", flush=True)

    print(f"debug page -> http://127.0.0.1:{args.port}", flush=True)
    uvicorn.run(
        make_app(live),
        host="127.0.0.1",
        port=args.port,
        workers=1,
    )


if __name__ == "__main__":
    main()
