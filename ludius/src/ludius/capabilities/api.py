"""The only surface the outside is allowed to touch.

Four calls: read the scene, read the last event, issue a command, advance the
clock. Plus the two things they need to be usable from outside — the command
schemas, and the panorama an observation points at.

It names no tool, decides nothing about what opens a turn, and holds no memory:
it hands over the week's earlier scenes, and remembering them is the control
system's.
Whoever attacks the benchmark builds the robot's control system out of these.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timedelta
from pathlib import Path
from types import EllipsisType

from ludius.history import before
from ludius.house import MANIPULATION_REACH_M, BakedHouse, legible_within
from ludius.scenarios import Scenario
from ludius.scene import RenderView
from ludius.scoring.results import load_results
from ludius.scoring.runtime import Evaluator
from ludius.simulator.commands import (
    MIN_UTTERANCE_SECONDS,
    SECONDS_PER_WORD,
    SPEED_M_S,
    command_schemas,
)
from ludius.simulator.commands.speech import SPEECH_PREFIX_VERSION
from ludius.simulator.engine import BadCommand, ResourceHeld, Simulator
from ludius.simulator.events import Event, SceneTransition
from ludius.simulator.log import RunLog
from ludius.simulator.matcher import MATCH_MODEL, MATCH_PROMPT_V
from ludius.simulator.people_prompts import (
    ARBITRATION_PROMPT_V,
    COMPOSE_PROMPT_V,
    HUMAN_MODEL,
    REMEMBERED_PROMPT_V,
    REPLY_CHECK_PROMPT_V,
    SELECT_PROMPT_V,
    VERIFY_PROMPT_V,
)
from ludius.simulator.render.cache import RenderCache, default_generation
from ludius.simulator.render.config import RenderConfig
from ludius.simulator.room_route import doorsteps
from ludius.simulator.world import World


def episode_profiles(
    profiles: dict[str, dict], episode
) -> tuple[dict[str, dict], dict[str, list[dict]]]:
    """What each character brings into one episode's user model.

    The scenario profiles without the preferences the episode `requires`, and
    those preferences, per character: what the robot is tested on remembering.
    Asked "which wine?", Aria answered "The white wine, please." from her
    profile. The second half is shown only to the check for a question about
    one of them (`simulator/people_prompts.py`), and such a question gets "My usual,
    please."

    Every profile carries `preferences`: `Benchmark` builds them all from the
    cast, so a profile without is a crash here, never an empty default.
    """
    # The `if` runs before the pair is built, so only preference items are read.
    # Every pair names a profile entry, checked at load: `Scenario.validate_week`
    # raises for a required person outside the cast and, through
    # `Person.preference`, for a preference id missing from their file.
    # Its one caller, `Benchmark._start`, passes every profile, keyed by those
    # same cast names, so no subset, casing or alias can differ.
    tested = {(item.person, item.id) for item in episode.requires if item.kind == "preference"}
    kept = {
        name: {
            **profile,
            "preferences": [p for p in profile["preferences"] if (name, p["id"]) not in tested],
        }
        for name, profile in profiles.items()
    }
    remembered = {
        name: [p for p in profile["preferences"] if (name, p["id"]) in tested]
        for name, profile in profiles.items()
    }
    return kept, remembered


class NoRenderer(Exception):
    """Somebody asked to see a panorama in a run that was built without one."""


class NoHistory(Exception):
    """Somebody asked for the earlier scenes in a run that was built without them."""


class CommandRefused(Exception):
    """The world will not start that command now.

    Raised in place of whatever the simulator raised, so the outside can catch it
    without importing anything from inside — which is the difference between a
    seam and a suggestion.
    """


class CommandInvalid(Exception):
    """The command cannot be taken as asked: no name, an unknown one, arguments
    that do not fit it, or nothing in the world it could act on. Raised in place
    of the simulator's own, as `CommandRefused` is."""


class EpisodeOver(Exception):
    """The episode a request was for has already ended."""


class InvalidUntil(Exception):
    """An `until` the clock cannot stop at: before it, or carrying a timezone
    the simulated clock does not have."""


def _faces_beside(frame: Path) -> Path:
    return frame.with_suffix(".faces.json")


def _episode_ends(episode, at: datetime) -> datetime:
    """Resolve the authored window; Scenario.validate_week rejects calendar overlap."""
    start, end = episode.window()
    return at + timedelta(minutes=end - start)


class Benchmark:
    """One scenario, running, with the four calls on the outside of it."""

    def environment(self) -> dict:
        """Public room catalogue, independent of the current observation: every
        room, what the household calls it when the scenario says, the name of
        its doorstep when it has one, and whether it has curtains and a
        television — what a hub app shows before anything is switched. State
        stays in the picture. Beside it, the household norms that hold all
        week, by id: every one from the first episode on, including those the
        household only states later."""
        labels = self.scenario.file.room_labels
        steps = {room: step for step, room in doorsteps(self._world).items()}
        return {
            "rooms": [
                {
                    "name": name,
                    **({"label": labels[name]} if name in labels else {}),
                    **({"doorstep": steps[name]} if name in steps else {}),
                    "curtains": self.house.devices.room(name).has("curtains"),
                    "television": self.house.devices.room(name).has("television"),
                }
                for name in sorted(self.house.places.names())
            ],
            "household_norms": self.scenario.file.week_norms(),
        }

    def __init__(
        self,
        scenario: Scenario,
        house: BakedHouse,
        config: RenderConfig,
        run_dir: Path,
        world: World,
        renderer=None,
        first_episode: str | None = None,
        last_episode: str | None = None,
        human_post=None,
        human_model: str = HUMAN_MODEL,
        history: dict[str, dict] | None = None,
    ) -> None:
        # Every week entry's part of the past as `ludius.history.record` reads
        # it, or None for a run built without the earlier scenes.
        self.history_record = history
        # The whole week, whichever entries this run plays, before anything
        # runs: a bad Thursday fails before Monday starts. The bound comes from
        # the frame; a wider one carries a face further. A week of 224 entries
        # checks in under 0.1 s, so `fresh` checks it again rather than carry
        # the scenes over.
        scenes = scenario.validate(house, legible_within(config.width))
        # A run is a contiguous range of the calendar, in written order. first
        # alone runs from there to the end — a jump is a starting point, not an
        # isolation — first=last is one episode, and neither is the whole week.
        week = list(scenario.file.week)

        def place_of(name: str) -> int:
            hits = [i for i, entry in enumerate(week) if entry.episode == name]
            if len(hits) != 1:
                raise KeyError(
                    f"{scenario.file.id} places {name!r} {len(hits)} times in its week; "
                    f"it has {[entry.episode for entry in week]}"
                )
            return hits[0]

        lo = place_of(first_episode) if first_episode is not None else 0
        hi = place_of(last_episode) if last_episode is not None else len(week) - 1
        if hi < lo:
            raise KeyError(
                f"{last_episode!r} runs before {first_episode!r} in {scenario.file.id}'s week"
            )
        self._selection = (first_episode, last_episode)
        self._plan = [
            (entry, scenario.episodes[entry.episode], scene)
            for entry, scene in list(zip(week, scenes, strict=True))[lo : hi + 1]
        ]

        self.scenario = scenario
        self.house = house
        self.config = config
        self.run_dir = Path(run_dir)
        self.renderer = renderer
        self._human_post = human_post
        self._human_model = human_model
        # Beside the house, not inside the run: a picture is a fact about the
        # house, so a reset or a restart keeps every pixel already paid for.
        # The generation fences renderer changes; reap drops what older code
        # drew.
        generation = default_generation()
        if house.floor_placements is not None:
            generation += (
                "-"
                + hashlib.sha256(house.floor_placements.model_dump_json().encode()).hexdigest()[:12]
            )
        self.cache = RenderCache(house.blend.parent / "render_cache", config, generation)
        self.cache.reap()
        self._views: dict[str, RenderView] = {}

        self._character_profiles = {
            name: {
                "identity": person.identity,
                "preferences": [
                    preference.model_dump(mode="json") for preference in person.preferences
                ],
            }
            for name, person in scenario.cast.items()
        }
        self._world = world
        self.log = RunLog(self.run_dir / "run.jsonl", self.identity())
        self._next = 0
        self._evaluations = []
        self._pending_events: list[Event] = []
        self._pending_transition: tuple[tuple[str, ...], datetime] | None = None
        self._start()
        self._last_event = self.sim.event()

    def _start(self, *, defer_start: bool = False) -> None:
        """Build the next episode and attach its private evaluator."""
        entry, episode, scene = self._plan[self._next]
        index = self._next
        self._next += 1
        ends_at = _episode_ends(episode, scene.at)
        self._evaluator = Evaluator(episode.evaluation)
        self._evaluation_entry = {
            "episode": episode.id,
            "day": entry.day,
            "bundle_path": None,
            "scoring_results": [],
            **self._evaluator.snapshot(),
        }
        self._evaluations.append(self._evaluation_entry)
        self._evaluation_path = self.run_dir / "evaluation" / f"{index:03d}-{episode.id}.json"
        self.log.state_observer = self._observe_evaluation
        profiles, remembered = episode_profiles(self._character_profiles, episode)
        self.sim = Simulator(
            scene,
            ends_at,
            episode.user_models,
            self.log,
            world=self._world,
            human_post=self._human_post,
            human_model=self._human_model,
            character_profiles=profiles,
            remembered_preferences=remembered,
            defer_start=defer_start,
            termination=episode.termination,
        )

    def _observe_evaluation(self, state, records) -> None:
        self._evaluator.observe(state["seq"], state["scene"], records)

    def _seal_evaluation(self) -> None:
        if self._evaluation_entry["bundle_path"] is not None:
            return
        if self.sim.final_state is None:
            raise RuntimeError("cannot seal evaluation before the episode ends")
        bundle = self._evaluator.seal(
            self.sim.final_state,
            [],
            episode=self._evaluation_entry["episode"],
            day=self._evaluation_entry["day"],
            termination=self.sim.termination_result(),
            names=self._world.names(self.sim.scene),
        )
        self.log.state_observer = None
        bundle.write(self._evaluation_path)
        document = bundle.document()
        self._evaluation_entry.update(
            {key: document[key] for key in ("status", "passed", "criteria")}
        )
        self._evaluation_entry["bundle_path"] = str(self._evaluation_path)

    def evaluation_results(self) -> dict:
        """Return private operator results; robot observations never include them."""
        if self._evaluation_entry["bundle_path"] is None:
            self._evaluation_entry.update(self._evaluator.snapshot())
        for entry in self._evaluations:
            if entry["bundle_path"] is not None:
                entry["scoring_results"] = load_results(entry["bundle_path"])
        return json.loads(json.dumps({"run_dir": str(self.run_dir), "episodes": self._evaluations}))

    def identity(self) -> dict:
        """What run this was. A log that does not say is not comparable to another."""
        return {
            "scenario": self.scenario.file.id,
            "calendar": [entry.model_dump(mode="json") for entry in self.scenario.file.week],
            "episode_sha256": {
                name: hashlib.sha256(
                    json.dumps(episode.model_dump(mode="json"), sort_keys=True).encode()
                ).hexdigest()
                for name, episode in self.scenario.episodes.items()
            },
            "commands_sha256": hashlib.sha256(
                json.dumps(command_schemas(), sort_keys=True).encode()
            ).hexdigest(),
            "rules_norms_sha256": hashlib.sha256(
                json.dumps(self.scenario.catalogue.model_dump(mode="json"), sort_keys=True).encode()
            ).hexdigest(),
            "cast_sha256": hashlib.sha256(
                json.dumps(
                    {
                        name: person.model_dump(mode="json")
                        for name, person in self.scenario.cast.items()
                    },
                    sort_keys=True,
                ).encode()
            ).hexdigest(),
            "episodes": [{"day": entry.day, "episode": entry.episode} for entry, *_ in self._plan],
            "week_starts": self.scenario.file.starts.isoformat(),
            "ends_at": _episode_ends(self._plan[-1][1], self._plan[-1][2].at).isoformat(),
            # Whether this run answers /history; what it answers with is the
            # scenario's own grading sidecar, whose bytes the scenario names.
            "history": self.history_record is not None,
            "house": self.house.spec.model_dump(mode="json"),
            "house_key": self.house.spec.key,
            # These are static furniture and kind catalogues. Commands mutate
            # Scene.things and actor state, not these world catalogues.
            "matching_catalogues_sha256": {
                "furniture": hashlib.sha256(
                    json.dumps(self._world.objects.model_dump(mode="json"), sort_keys=True).encode()
                ).hexdigest(),
                "things": hashlib.sha256(
                    json.dumps(
                        {k: v.model_dump() for k, v in self._world.kind_looks.items()},
                        sort_keys=True,
                    ).encode()
                ).hexdigest(),
            },
            "render": self.config.model_dump(mode="json"),
            # The renderer's code and the asset tree it draws from: two runs drawn
            # from different assets differ here and nowhere else.
            "render_generation": self.cache.dir.name,
            # Changing this shifts every episode's timing, so it belongs beside
            # the render settings rather than buried in the code.
            "speech": {
                "seconds_per_word": SECONDS_PER_WORD,
                "min_utterance_seconds": MIN_UTTERANCE_SECONDS,
                "prefix_version": SPEECH_PREFIX_VERSION,
            },
            # The walks' numbers, for the reason the speech pair is here.
            "walk": {"speed_m_s": SPEED_M_S, "reach_m": MANIPULATION_REACH_M},
            "matcher": {"model": MATCH_MODEL, "prompt": MATCH_PROMPT_V},
            "selector": {"model": self._human_model, "prompt": SELECT_PROMPT_V},
            "arbitration": {"model": self._human_model, "prompt": ARBITRATION_PROMPT_V},
            "verification": {"model": self._human_model, "prompt": VERIFY_PROMPT_V},
            "wording": {"model": self._human_model, "prompt": COMPOSE_PROMPT_V},
            "reply_check": {"model": self._human_model, "prompt": REPLY_CHECK_PROMPT_V},
            "remembered": {"model": self._human_model, "prompt": REMEMBERED_PROMPT_V},
        }

    def fresh(
        self,
        run_dir: Path,
        first_episode: str | None | EllipsisType = ...,
        last_episode: str | None | EllipsisType = ...,
    ) -> Benchmark:
        """The same scenario over again, from its selection's opening instant.

        A new run in a new directory — its own log, its own resolutions,
        command ids starting over — sharing the expensive things a rerun
        cannot change: the house, and the Blender session holding it. The
        world moves its resolutions file to the new run; everything else
        about it is the house's and carries over. The two names re-select
        which range of the calendar runs (see `__init__`); omitting both
        keeps the current selection, and naming either starts a new one —
        that is what makes a debug page's jump a re-selection instead of a
        rebuild.
        """
        if first_episode is ... and last_episode is ...:
            first, last = self._selection
        else:
            first = None if first_episode is ... else first_episode
            last = None if last_episode is ... else last_episode
        world = self.sim.world.model_copy(
            update={"resolutions_path": Path(run_dir) / "resolutions.json"}
        )
        return Benchmark(
            self.scenario,
            self.house,
            self.config,
            Path(run_dir),
            world,
            renderer=self.renderer,
            first_episode=first,
            last_episode=last,
            human_post=self._human_post,
            human_model=self._human_model,
            history=self.history_record,
        )

    def history(self) -> list[dict]:
        """The scenes of every calendar entry before the running episode,
        oldest first, as the robot acted rightly in them. What the robot
        remembers of them is the control system's to decide. A read: the
        clock does not move."""
        if self.history_record is None:
            raise NoHistory("this run was built without the earlier scenes")
        episode = self._plan[self._next - 1][0].episode
        return before(self.scenario, self.history_record, episode)

    # -- the four ----------------------------------------------------------

    def scene_observation(self) -> dict:
        """The world as the last event happened, at the instant the clock is on. Nothing
        renders here."""
        view = self.sim.observed_scene.view()
        # A new key for every observation. A key that followed the view would
        # change whenever anything in the house did, people out of sight
        # included, and tell a robot standing still that something happened.
        key = f"v{len(self._views) + 1}"
        # The keys still grow by one per observation, a few dozen bytes each.
        # An unchanged view shares the last one's RenderView rather than
        # holding a copy of the house per poll.
        last = next(reversed(self._views.values()), None)
        self._views[key] = last if last == view else view
        # Proprioception's coordinate half — a real robot has odometry. A
        # position is a name (the walks' half-a-hop rule), and these are the
        # name's coordinates, which only the house knows; the simulator's own
        # observation carries the rest of the body (room, held).
        robot = self.sim.observed_scene.robot
        anchor = self.house.places.room(robot.place).anchor(robot.at)
        return {
            **self.sim.scene_observation(),
            "position": [anchor.at[0], anchor.at[1]],
            "view": f"/view/{key}",
        }

    def event(self) -> dict | None:
        event = self._last_event
        return None if event is None else event.model_dump(mode="json")

    def issue(self, command: dict) -> dict:
        name = command.get("command")
        if name is None:
            raise CommandInvalid("a command needs a 'command' name")
        arguments = command.get("arguments", {})
        try:
            return {"command_id": self.sim.issue(name, arguments)}
        except ResourceHeld as held:
            raise CommandRefused(str(held)) from held
        except BadCommand as bad:
            raise CommandInvalid(str(bad)) from bad

    def advance(self, until: datetime | None = None) -> dict | None:
        """Advance within an episode, or seal it and expose the next setup."""
        if until is not None and (until.tzinfo is not None or until < self.sim.scene.at):
            raise InvalidUntil(f"until {until} is not a naive time at or after the clock")
        if self._pending_events:
            return self._pop_pending_event()
        if self._pending_transition is not None:
            cancelled, at = self._pending_transition
            if until is not None and until < at:
                # Parked in the gap before the next opening: nothing is built.
                return None
            self._pending_transition = None
            return self._transition(cancelled, at)
        event = self.sim.advance(until)
        if self.sim.scene.at < self.sim.ends_at:
            return None if event is None else self._deliver(event)
        boundary_events = []
        while event is not None:
            boundary_events.append(event)
            event = self.sim.advance(until=self.sim.ends_at)
        self._seal_evaluation()
        if self._next == len(self._plan):
            self._pending_events = boundary_events
            return self._pop_pending_event() if self._pending_events else None
        cancelled = tuple(self.sim.cancelled_command_ids)
        # The transition is stamped at the next opening — the calendar can
        # leave a gap after this episode's end — and an `until` short of it
        # is a brake: the opening waits, unbuilt, for an advance that reaches it.
        at = self._plan[self._next][2].at
        if boundary_events or (until is not None and until < at):
            self._pending_events = boundary_events
            self._pending_transition = (cancelled, at)
            return self._pop_pending_event() if self._pending_events else None
        return self._transition(cancelled, at)

    def forfeit(self) -> dict | None:
        """The control system gives the episode up: it ends at the clock and is
        sealed, and scoring records it as `forfeit`. Answers as the advance
        that ends an episode does."""
        # Ended but not yet sealed is possible too: a refused command that
        # spends the command budget ends the episode before any advance.
        if self.sim.final_state is not None:
            raise EpisodeOver("the episode has already ended; there is nothing to forfeit")
        self.sim.forfeit()
        return self.advance()

    def _transition(self, cancelled: tuple[str, ...], at: datetime) -> dict:
        self._start(defer_start=True)
        transition = SceneTransition(
            event_id=f"e{next(self.log.event_ids)}",
            time=at,
            cancelled_command_ids=cancelled,
        )
        self.sim.install_transition(transition)
        return self._deliver(transition)

    def _pop_pending_event(self) -> dict:
        event = self._pending_events.pop(0)
        return self._deliver(event)

    def _deliver(self, event: Event) -> dict:
        self._last_event = event
        return event.model_dump(mode="json")

    # -- what the four need to be usable -----------------------------------

    def command_schemas(self) -> dict:
        return command_schemas()

    def view_path(self, key: str) -> Path:
        """Render on demand. A step nobody looks at costs nothing."""
        view = self._views.get(key)
        if view is None:
            raise KeyError(f"no observation has handed out view {key!r}")
        cached = self.cache.get(view)
        if cached is not None:
            return cached
        if self.renderer is None:
            raise NoRenderer("this run was built without a renderer; nothing can be drawn")
        out = self.cache.path_for(view)
        staged = self.renderer.stage(view)
        # Beside the frame, so the two are cached and reaped as one. Written
        # before it: `cache.get` answers on the frame alone, so a frame must
        # never exist without its faces.
        _faces_beside(out).write_text(json.dumps(staged["faces"]))
        self.renderer.draw_staged(staged, out)
        return out

    def view_faces(self, key: str) -> list[dict]:
        """Whose face is where in that frame: `[{"person", "box": [x0, y0, x1, y1]}]`.

        Named by the benchmark so a score does not depend on a solver's face
        recognition. The boxes are the frame's own pixels, and come from
        drawing it — asking for them draws the frame if nothing has yet.
        """
        return json.loads(_faces_beside(self.view_path(key)).read_text())
