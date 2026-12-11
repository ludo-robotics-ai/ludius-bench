"""The clock, the queue, and what `advance()` does.

Simulated time does not move in equal steps. `advance()` runs to the next event
and stops there — or, given `until`, no further than that instant. Nothing else
moves the clock — not reading the scene, not issuing a command, not looking at
a picture — so how long a control system thinks costs it nothing.
"""

from __future__ import annotations

import heapq
import itertools
from datetime import datetime, timedelta
from typing import Literal, NamedTuple, get_args

from pydantic import ValidationError

from ludius.episodes.reactions import (
    EpisodeElapsed,
    RobotCommandObserved,
    UserModel,
    validate_dependencies,
    validate_references,
)
from ludius.episodes.termination import Termination
from ludius.house.occupancy import validate_floor_occupancy, validate_robot_motion
from ludius.scene import HANDOVER_GIVE_AT, RunningCommand, Scene
from ludius.scene.vocabulary import HANDS
from ludius.simulator.character_actions import finish as finish_character_action
from ludius.simulator.commands import (
    COMMANDS,
    Command,
    CommandPlan,
    Stop,
    build,
    utterance_seconds,
)
from ludius.simulator.engine.receipts import Receipts
from ludius.simulator.engine.replan import replan_walks
from ludius.simulator.engine.speech_turns import SpeechTurns
from ludius.simulator.engine.termination import TerminationCounter
from ludius.simulator.events import CommandResult, Event, SceneTransition, Trigger
from ludius.simulator.log import RunLog
from ludius.simulator.perception import observes_robot_command
from ludius.simulator.reaction_runtime import ReactionRuntime
from ludius.simulator.speech import SpeechRuntime
from ludius.simulator.world import World


class ResourceHeld(Exception):
    """A command wanted a resource another one is holding. It does not queue."""


class BadCommand(Exception):
    """The control system asked for a command the world cannot take as asked:
    an unknown name, invalid arguments, a target that is not there, or no
    episode to take it in."""


# What can wait in the queue; `_advance` dispatches on it. The engine, the
# reaction runtime and the speech runtime queue them.
DueKind = Literal[
    "episode_start",
    "episode_elapsed",
    "command_observed",
    "checkpoint",
    "transfer",
    "cut",
    "finish",
    "speech_started",
    "speech_progress",
    "speech_delivery",
    "speech_end",
    "action_start",
    "action_finish",
]
DUE_KINDS = frozenset(get_args(DueKind))


class _Due(NamedTuple):
    """One thing waiting to happen. Ordered by when, then by when it was queued."""

    at: datetime
    seq: int
    what: DueKind
    payload: object


# What a running command carries from its plan: the fields the two share. With
# no plan, RunningCommand's own defaults say so.
_PLAN_FIELDS = tuple(sorted(set(CommandPlan.model_fields) & set(RunningCommand.model_fields)))


def _carried_plan(planned: CommandPlan | None) -> dict:
    if planned is None:
        return {}
    carried = {field: getattr(planned, field) for field in _PLAN_FIELDS}
    # A plan that moves nothing (the vacuum's) has no hops, and the running
    # command says so the way a command with no plan does.
    carried["hops"] = planned.hops or None
    return carried


class EngineView:
    """The engine as the reaction, speech and character-action runtimes reach
    it, and nothing more of it: the scene to read, the queue to add to, the log
    to write, each other, and the few changes a character action asks the
    engine to make."""

    def __init__(self, sim: Simulator) -> None:
        self._sim = sim
        self.log = sim.log

    @property
    def scene(self) -> Scene:
        return self._sim.scene

    @property
    def opening(self) -> Scene:
        return self._sim.opening

    @property
    def world(self) -> World:
        return self._sim.world

    @property
    def reactions(self) -> ReactionRuntime:
        return self._sim.reactions

    @property
    def speech(self) -> SpeechRuntime:
        return self._sim.speech

    def enqueue(self, what: DueKind, payload, at=None) -> None:
        self._sim.enqueue(what, payload, at)

    def hearing_scene(self, ahead: timedelta = timedelta(0)) -> Scene:
        return self._sim.hearing_scene(ahead)

    def trigger(self, name: str) -> Trigger:
        """A trigger the robot senses now, with nothing more to say than its name."""
        sim = self._sim
        return Trigger(
            event_id=f"e{next(sim._event_ids)}", time=sim.scene.at, trigger=name, output={}
        )

    def start_speech(self, speaker, text, emotion, source_id, sequence, source_action_id):
        sim = self._sim
        sim._start_speech(speaker, text, emotion, source_id, sequence, source_action_id)

    def act(self, sequence, action, changed: Scene, effect: dict) -> None:
        """Record what a character action changed and commit the scene it made."""
        self._sim._apply_character_action(sequence, action, changed, effect)

    def commit(self) -> None:
        self._sim._commit()

    def hear_from(self, name: str, place: str, at: str, until: datetime) -> None:
        """Until `until`, `name` hears and is heard from where they set off."""
        self._sim.walking[name] = (place, at, until)

    def arrived(self, name: str) -> None:
        """`name`'s walk is over: they hear from where they stand."""
        del self._sim.walking[name]
        self._sim.speech.checkpoint()

    def robot_took_from(self, name: str) -> bool:
        return self._sim.receipts.took_from(name)

    def robot_handed(self, name: str, thing: str) -> bool:
        return self._sim.receipts.handed(name, thing)


class Simulator:
    """One scenario, running. Made once, advanced until it stops giving events."""

    def __init__(
        self,
        scene: Scene,
        ends_at: datetime,
        user_models: dict[str, UserModel],
        log: RunLog,
        world: World,
        human_post=None,
        human_model=None,
        character_profiles: dict[str, dict] | None = None,
        remembered_preferences: dict[str, list[dict]] | None = None,
        defer_start: bool = False,
        termination: Termination | None = None,
    ) -> None:
        self.scene = scene
        # As composed, before anything happened — what a `Moved` condition
        # means by "where the week put it". Frozen, so keeping the reference
        # is keeping the value.
        self.opening = scene
        # A person's move lands as the walk starts, freeing the spot they left, but the walk
        # takes time: until it ends they hear and are heard from where they set off
        # (`hearing_scene`). Each entry is where they set off, as (place, spot), and when the
        # walk ends.
        self.walking: dict[str, tuple[str, str, datetime]] = {}
        self.ending = TerminationCounter(termination, scene.people, scene.at, ends_at)
        validate_floor_occupancy(scene, world.places, world.floor_placements, world.doors)
        validate_dependencies(user_models)
        # Includes speech speaker != listener and listener == model owner.
        validate_references(
            user_models, scene.people, world.places, scene.things, world.floor_placements
        )
        for model in user_models.values():
            for rule in model.reactions:
                if isinstance(rule.on, RobotCommandObserved) and rule.on.command not in COMMANDS:
                    raise ValueError(f"{rule.id}: unknown observed command {rule.on.command}")
        # Authored models are fixed for this episode. Construct a new simulator
        # when replacing them; changing its private reaction state is not a reload.
        self._observed_commands = {
            (rule.on.command, rule.on.phase)
            for model in user_models.values()
            for rule in model.reactions
            if isinstance(rule.on, RobotCommandObserved)
        }
        self.log = log
        # Required for speech perception as well as command planning.
        self.world = world
        self._due: list[_Due] = []
        self._seq = itertools.count()
        self._command_ids, self._event_ids = log.command_ids, log.event_ids
        reaction_options = {}
        if human_post is not None:
            reaction_options["human_post"] = human_post
        if human_model is not None:
            reaction_options["human_model"] = human_model
        self._view = EngineView(self)
        self.reactions = ReactionRuntime(
            self._view,
            user_models,
            {} if character_profiles is None else character_profiles,
            {} if remembered_preferences is None else remembered_preferences,
            **reaction_options,
        )
        self.speech = SpeechRuntime(self._view, user_models)
        self._turns = SpeechTurns(
            self.speech, self.reactions, self.ending, self.enqueue, self._event_ids
        )
        self.receipts = Receipts(self.reactions)
        self._ended = False
        self.final_state: dict | None = None
        self.cancelled_command_ids: list[str] = []
        self.start_pending = True
        # Targets with a stop in flight. The target stays in `running` until
        # its cut resolves, so without this a second stop passed the
        # running-check and the engine later crashed looking for a finish it
        # had already dropped.
        self._stopping: set[str] = set()
        self._readers: dict[str, Command] = {}
        self._last_event: Event | None = None
        # What the robot sees: the scene as the last event happened, or as the clock parked. A
        # reaction at the same instant after the event is the world going on, not the event the
        # robot is shown (multi-party week tue-0240-scene-01: Priya put the bottle down and turned
        # away at 04:15:08, right after her line, and the robot never saw her holding it).
        self.observed_scene = scene
        self.enqueue("episode_start", None)
        for seconds in sorted(
            {
                rule.on.seconds
                for model in user_models.values()
                for rule in model.reactions
                if isinstance(rule.on, EpisodeElapsed)
            }
        ):
            self.enqueue("episode_elapsed", seconds, scene.at + timedelta(seconds=seconds))
        self._commit()
        if not defer_start:
            self.advance(until=scene.at)
            if self._last_event is None:
                self.observed_scene = self.scene

    # -- reading -----------------------------------------------------------

    def scene_observation(self) -> dict:
        """The world at the instant the clock is on. Free, and it moves nothing."""
        return {
            "clock": {
                "date": self.scene.at.date().isoformat(),
                "day": self.scene.weekday,
                "time": self.scene.at.time().isoformat(),
            },
            "running": [c.command_id for c in self.scene.running],
            # Proprioception — whatever a robot reads off its own body is
            # supplied, not inferred (the hand-over rule). The room it is in,
            # and whether each hand is closed on something: a gripper feels
            # that it holds, not what — the what is the robot's own to keep
            # track of, or to look at.
            "room": self.scene.robot.place,
            "held": {hand: hand in self.scene.robot.holding for hand in sorted(HANDS)},
            # What the running commands occupy, by the rule `issue` refuses
            # on, so nothing absent here is refused as busy.
            "busy": sorted(self._occupied()),
        }

    def _occupied(self) -> set[str]:
        # A target with a stop in flight has let go already: its cut resolves
        # at this same instant, and a solver that stops a line to say another
        # does both in one turn.
        return {
            r for c in self.scene.running if c.command_id not in self._stopping for r in c.resources
        }

    def event(self) -> Event | None:
        """The one thing that just happened, or nothing if nothing has."""
        return self._last_event

    def install_transition(self, event: SceneTransition) -> None:
        """Publish the calendar transition before this episode starts."""
        if not self.start_pending or event.time != self.scene.at:
            raise ValueError("transition requires a deferred episode start at the current clock")
        self._last_event = event
        self.observed_scene = self.scene
        self.log.record(event, self.scene)
        self._commit()

    @property
    def pending(self) -> int:
        """How many things will still happen. Zero means the next advance ends the episode.

        Counted against the episode's hours rather than as a queue length: a
        command that would finish after they run out never finishes. The
        advance that reaches `ends_at` logs it interrupted and empties the queue.
        """
        return sum(1 for due in self._due if due.at <= self.ends_at)

    # -- writing -----------------------------------------------------------

    def issue(self, name: str, arguments: dict) -> str:
        try:
            return self._issue(name, arguments)
        except (BadCommand, ResourceHeld):
            self._command_limit()
            self._end_episode()
            raise
        except Exception as error:
            self.log.record_runtime(
                dict(
                    record="runtime_error",
                    at=self.scene.at,
                    operation="issue",
                    command=name,
                    error=str(error),
                )
            )
            raise

    def _issue(self, name: str, arguments: dict) -> str:
        """Start a command. Returns its id; the outcome arrives later as an event."""
        # Everything that can refuse the command is in here, so that all of it is
        # logged the same way. A refusal is a thing the control system did, and a
        # log holding only what the world allowed reads as a robot that never
        # tried. It is re-raised, not swallowed: the caller still has to hear it.
        try:
            if self.start_pending:
                raise ValueError("advance to initialize the episode before issuing commands")
            if self.scene.at >= self.ends_at:
                raise ValueError("episode has ended")
            self.ending.attempt()
            command = build(name, arguments)
            clash = command.RESOURCES & self._occupied()
            if clash:
                raise ResourceHeld(
                    f"{name} needs the {' and '.join(sorted(clash))} — busy with another command"
                )
            if isinstance(command, Stop):
                target = next(
                    (c for c in self.scene.running if c.command_id == command.command_id), None
                )
                if target is None:
                    # The same refusal family as an unknown command name: the
                    # control system asked about something that is not there.
                    raise KeyError(
                        f"stop names {command.command_id!r} and nothing running has it; "
                        f"running are {sorted(c.command_id for c in self.scene.running)}"
                    )
                if target.name == "stop":
                    raise KeyError(
                        f"{command.command_id!r} is a stop, over in the same instant it was "
                        "issued; there is nothing to stop"
                    )
                if command.command_id in self._stopping:
                    raise KeyError(f"{command.command_id!r} is already being stopped")
            # Last among the refusals: a plan can call the matcher, and the
            # cheap checks above should refuse first. A sentence matching
            # nothing raises KeyError out of here — the same refusal family as
            # naming a command that does not exist.
            planned = command.plan(self.scene, self.world)
        except (KeyError, ValueError, ValidationError, ResourceHeld) as refused:
            self.log.record_refusal(name, arguments, self.scene.at, str(refused))
            self._commit()
            if isinstance(refused, ResourceHeld):
                raise
            raise BadCommand(str(refused)) from refused

        # Deliberately outside the refusal path above: a refusal is the world
        # declining something the control system was entitled to ask for, and a
        # `seconds()` that raises is not that — it is a broken command, and this
        # crashes on it rather than logging it as though the robot had been told
        # no. A line with no words is refused by `build` and logged with the
        # rest, so it does not reach here.
        #
        # Duration still comes before the id: computing it can fail, and an id
        # spent on a command that never started leaves a gap in the command ids
        # that nothing in the log explains.
        seconds = planned.seconds if planned is not None else command.seconds(self.scene)
        command_id = f"c{next(self._command_ids)}"
        ends_at = self.scene.at + timedelta(seconds=seconds)
        running = RunningCommand(
            command_id=command_id,
            name=name,
            arguments={key: value for key, value in arguments.items() if value is not None},
            started_at=self.scene.at,
            ends_at=ends_at,
            resources=command.RESOURCES,
            **_carried_plan(planned),
        )
        if planned is not None and planned.resolution is not None:
            # The matcher is part of the world and a scoring hazard; whatever
            # it said on this sentence goes in the log next to the issue.
            self.log.record_resolution(planned.resolution, self.scene.at)
        self.scene = self.scene.model_copy(update={"running": (*self.scene.running, running)})
        self._readers[command_id] = command
        heapq.heappush(
            self._due, _Due(ends_at, next(self._seq), "finish", (command_id, name, command))
        )
        if isinstance(command, Stop):
            self._stopping.add(command.command_id)
            # The line ends where it is now, not at the next advance: the voice
            # it held is free from here, and a second robot line may start.
            robot_line = self.speech.active.get("robot")
            if robot_line is not None and robot_line.source_id == command.command_id:
                self.speech.close("robot", interrupted=True, reason="stop")
        self.log.record_issue(command_id, name, arguments, self.scene.at)
        target_evidence = {}
        if planned is not None and planned.attempt_target in self.scene.things:
            target_evidence["object_id"] = planned.attempt_target
            holders = [
                actor
                for actor, person in self.scene.people.items()
                if planned.attempt_target in person.holding.values()
            ]
            if holders:
                target_evidence["character"] = holders[0]
        if planned is not None and planned.inserts is not None:
            target_evidence["object_id"] = planned.inserts[1]
            target_evidence["container_id"] = planned.inserts[2]
        self.log.record_runtime(
            dict(
                record="command_started",
                at=self.scene.at,
                command_id=command_id,
                command=name,
                **target_evidence,
            )
        )
        if name == "say":
            self.speech.start("robot", arguments["text"], None, command_id, ends_at)
        # A command back at the instant it began moved nothing a person could
        # see begin: tue-0000-scene-02's "Put it back" fired on a pickup that
        # came back out of reach, and the cup was never in hand.
        if (name, "started") in self._observed_commands and seconds > 0:
            self.enqueue("command_observed", (command_id, name, "started"))
        # Every discrete hop, vacuum leg or transfer is private scheduler work,
        # even when no public event occurs there. Speech can start after a walk
        # was issued.
        for seconds in running.checkpoints():
            checkpoint_at = running.started_at + timedelta(seconds=seconds)
            if checkpoint_at > self.scene.at:
                self.enqueue("checkpoint", command_id, checkpoint_at)
        if running.gives or running.takes_from:
            self.enqueue(
                "transfer",
                command_id,
                running.started_at + (ends_at - running.started_at) * HANDOVER_GIVE_AT,
            )
        self._commit()
        return command_id

    # -- time --------------------------------------------------------------

    def _command_observed(self, command_id, command, phase):
        witnesses = tuple(
            name
            for name in self.scene.people
            if observes_robot_command(self.world, self.scene, command, name)
        )
        return self.reactions.stimulus(
            "robot_command_observed",
            source_id=command_id,
            command_id=command_id,
            command=command,
            phase=phase,
            witnessed_by=witnesses,
        )

    def advance(self, until: datetime | None = None) -> Event | None:
        if until is not None and until < self.scene.at:
            raise ValueError(f"until {until} is before the clock ({self.scene.at})")
        try:
            return self._advance(until)
        except Exception as error:
            self.log.record_runtime(
                dict(
                    record="runtime_error", at=self.scene.at, operation="advance", error=str(error)
                )
            )
            raise

    def _advance(self, until: datetime | None = None) -> Event | None:
        """Run to the next event and return it, or to the bound and return nothing.

        `until` is a brake, not a query: with nothing due at or before it, the
        clock parks there — never past `ends_at` — and nothing is consumed, so
        the next advance still returns the event this one declined to reach. An
        event due exactly at `until` still happens: the event wins the tie.
        Without `until`, no event means no more will happen: the episode is
        over. There is no third kind of event for it, because an episode ending
        is not something that happened in the house.
        """
        bound = self.ends_at if until is None else min(until, self.ends_at)
        while self._due and self._due[0].at <= bound:
            due = heapq.heappop(self._due)
            at = max(due.at, self.scene.at)
            self.scene = self.scene.model_copy(update={"at": at})
            # Freeze [start,end) before any tied discrete command transition.
            stimuli = self._turns.close_ended(at)
            self._interrupt_speech_at_end()
            self._read_running(at)
            self.speech.checkpoint()
            if at >= self.ends_at and due.what in ("episode_start", "action_start"):
                event = None
            elif due.what == "transfer":
                if (received := self.receipts.transfer(self.scene, due.payload)) is not None:
                    stimuli.append(received)
                event = None
            elif due.what in ("checkpoint", "speech_end"):
                event = None
            elif due.what == "speech_started":
                utterance = self.speech.utterances[due.payload]
                stimuli.append(
                    self.reactions.stimulus(
                        "speech_started",
                        source_id=utterance.id,
                        speaker=utterance.speaker,
                        heard_by=tuple(
                            name
                            for name, hearing in utterance.listeners.items()
                            if hearing.eligible_at_start
                        ),
                    )
                )
                event = None
            elif due.what == "command_observed":
                stimuli.append(self._command_observed(*due.payload))
                event = None
            elif due.what == "speech_progress":
                if progress := self.speech.progress(due.payload):
                    stimuli.append(progress)
                event = None
            elif due.what == "episode_start":
                self.start_pending = False
                stimuli.append(
                    self.reactions.stimulus("episode_started", self.log.runtime_id("episode"))
                )
                event = None
            elif due.what == "episode_elapsed":
                stimuli.append(
                    self.reactions.stimulus(
                        "episode_elapsed", self.log.runtime_id("timer"), seconds=due.payload
                    )
                )
                event = None
            elif due.what == "speech_delivery":
                event = self._turns.deliver(at, self._due)
            elif due.what == "action_start":
                event = self.reactions.start_action(*due.payload, stimuli)
            elif due.what == "action_finish":
                finish_character_action(*due.payload, self._view)
                event = None
            else:
                event = self._resolve(due, at, stimuli)
            if event is not None:
                self._last_event = event
                self.observed_scene = self.scene
                self.log.record(event, self.scene)
            self._command_limit()
            bound = min(bound, self.ends_at)
            self._commit()
            if at < self.ends_at:
                for stimulus in stimuli:
                    self.reactions.dispatch(stimulus)
                self.reactions.drain()
                self._turns.queue_next(at, self._due)
            if event is not None:
                return event
        if self.scene.at < bound:
            self.scene = self.scene.model_copy(update={"at": bound})
            self._interrupt_speech_at_end()
            self._read_running(bound)
            self.speech.checkpoint()
            self._commit()
        self._end_episode()
        # Parked on the event's own instant, the robot still sees the event.
        if self.scene.at > self.observed_scene.at:
            self.observed_scene = self.scene
        return None

    def _interrupt_speech_at_end(self) -> None:
        if self.scene.at >= self.ends_at:
            speakers = tuple(self.speech.active)
            for speaker in speakers:
                self.speech.close(speaker, interrupted=True, reason="episode_end")
            people = {
                **self.scene.people,
                **{
                    speaker: self.scene.people[speaker].model_copy(
                        update={"speaking_until": self.scene.at}
                    )
                    for speaker in speakers
                    if speaker in self.scene.people
                },
            }
            self.scene = self.scene.model_copy(update={"people": people})

    def hearing_scene(self, ahead: timedelta = timedelta(0)) -> Scene:
        """The scene as sound meets it: a person still on a walk stands where they set off.
        With `ahead`, a walk that ends within it has already landed: a line started 0.26 s
        before Hannah walked in reached her, though she missed less than its first word
        (multi-party week tue-0940-scene-01, the robot's "Found it")."""
        still = {
            name: (place, at)
            for name, (place, at, until) in self.walking.items()
            if until > self.scene.at + ahead
        }
        if not still:
            return self.scene
        back = {
            name: self.scene.people[name].model_copy(update={"place": place, "at": at})
            for name, (place, at) in still.items()
        }
        return self.scene.model_copy(update={"people": {**self.scene.people, **back}})

    def _end_episode(self):
        if self.scene.at < self.ends_at or self._ended:
            return
        self._ended = True
        self._interrupt_speech_at_end()
        self.reactions.cancel_all()
        self.walking.clear()
        self._turns.end_episode()
        self.reactions.pending.clear()
        self.cancelled_command_ids = [command.command_id for command in self.scene.running]
        for command in self.scene.running:
            self.log.record_runtime(
                dict(
                    record="command_interrupted",
                    at=self.scene.at,
                    command_id=command.command_id,
                    command=command.name,
                    reason="episode_end",
                )
            )
        self.scene = self.scene.model_copy(update={"running": ()})
        self._due.clear()
        self.final_state = self.scene.model_dump(mode="json")
        if self.ending.reason in {"disclosure_complete", "observation_complete"}:
            self.log.record_runtime(dict(record="observation_completed", at=self.scene.at))
        self.log.record_runtime(dict(record="episode_ended", **self.termination_result()))
        self._commit()

    def _commit(self):
        self.log.record_state(self.scene)

    def enqueue(self, what: DueKind, payload, at=None):
        if what not in DUE_KINDS:
            raise ValueError(f"nothing dispatches a due of kind {what!r}")
        heapq.heappush(
            self._due, _Due(self.scene.at if at is None else at, next(self._seq), what, payload)
        )

    def state_transition(self, scene):
        """Action checkpoint seam: close endpoints, commit state, check survivors."""
        try:
            self._state_transition(scene)
        except Exception as error:
            self.log.record_runtime(
                dict(
                    record="runtime_error",
                    at=self.scene.at,
                    operation="state_transition",
                    error=str(error),
                )
            )
            raise

    def _state_transition(self, scene, acted=None):
        """Commit a scene the world changed to. `acted` is the character action
        that changed it — `(character, action id, kind)` — and None from the
        test seam `state_transition`, which writes scenes no action made."""
        validate_floor_occupancy(
            scene, self.world.places, self.world.floor_placements, self.world.doors
        )
        before = self.scene
        self.scene = self.scene.model_copy(update={"at": scene.at})
        stimuli = self._turns.close_ended(scene.at)
        self._interrupt_speech_at_end()
        self.scene = scene
        self._refresh_walks(before)
        if acted is not None:
            self._collide(*acted)
        self.speech.checkpoint()
        self._commit()
        if self.scene.at < self.ends_at:
            for stimulus in stimuli:
                self.reactions.dispatch(stimulus)
            self.reactions.drain()

    def _reader(self, running: RunningCommand) -> Command:
        """The command object a running command was issued as, kept for its
        lifetime: the engine asks it for its reading at every event, and
        building it again each time re-validated its arguments every time. A
        scene that arrives with commands already running — a test's — gets
        them built once, here."""
        reader = self._readers.get(running.command_id)
        if reader is None:
            reader = build(running.name, dict(running.arguments))
            self._readers[running.command_id] = reader
        return reader

    def _collide(self, character: str, action_id: str, kind: str) -> None:
        """End every running command whose premise this character action took
        away: the collision rule (`Command.collision`), in one place. A character action is never
        refused on the robot's account — the robot's commands come from the
        policy, so a race the author never wrote must not end the episode —
        and the command it collides with is cut at this instant, the way a
        stop cuts one, with `Command.collision`'s reason on the run log. The
        walks are not here: `_refresh_walks` replans those."""
        topology = self.world.topology(self.scene)
        for running in self.scene.running:
            if any(d.what == "cut" and d.payload[0] == running.command_id for d in self._due):
                continue
            detail = self._reader(running).collision(topology, running)
            if detail is not None:
                self._cut(
                    running.command_id,
                    running.name,
                    {
                        "reason": "collision",
                        "character": character,
                        "action_id": action_id,
                        "action": kind,
                        "detail": detail,
                    },
                )

    def _cut(self, command_id: str, name: str, cause: dict) -> None:
        """Drop a running command's queued finish, so it never comes back on
        its own, and queue its cut at this instant; `cause` is what the
        `command_interrupted` record says beyond the command."""
        kept = [d for d in self._due if not (d.what == "finish" and d.payload[0] == command_id)]
        heapq.heapify(kept)
        self._due = kept
        self.enqueue("cut", (command_id, name, cause))

    def _refresh_walks(self, before: Scene) -> None:
        ending = self._stopping | {d.payload[0] for d in self._due if d.what == "cut"}
        self.scene, replans = replan_walks(before, self.scene, self.world, self._reader, ending)
        for running, command, resolution, record in replans:
            if resolution is not None:
                self.log.record_resolution(resolution, self.scene.at)
            self._due = [
                due
                for due in self._due
                if not (
                    (due.what == "checkpoint" and due.payload == running.command_id)
                    or (due.what == "finish" and due.payload[0] == running.command_id)
                )
            ]
            heapq.heapify(self._due)
            self.enqueue("finish", (running.command_id, running.name, command), running.ends_at)
            for _, seconds, _ in running.hops:
                hop_at = running.started_at + timedelta(seconds=seconds)
                if hop_at > self.scene.at:
                    self.enqueue("checkpoint", running.command_id, hop_at)
            self.log.record_runtime(record)

    def _start_speech(
        self, speaker, text, emotion, source_id, sequence=None, source_action_id=None
    ):
        ends = self.scene.at + timedelta(seconds=utterance_seconds(text))
        utterance = self.speech.start(speaker, text, emotion, source_id, ends, source_action_id)
        who = self.scene.people[speaker]
        self.scene = self.scene.model_copy(
            update={
                "people": {
                    **self.scene.people,
                    speaker: who.model_copy(update={"speaking_until": ends, "mood": emotion}),
                }
            }
        )
        self.enqueue("speech_end", utterance.id, ends)
        if sequence is not None:
            self._turns.said(utterance.id, sequence)
        return None

    def _apply_character_action(self, sequence, action, changed, effect):
        # Before the record, not after it: `_state_transition` validates the
        # same scene, but by then a `reaction_effect` for a change that never
        # committed would already be in the log. Logging after the commit is
        # not the fix — it would land the effect behind the records the
        # commit's own stimuli produce.
        validate_floor_occupancy(
            changed, self.world.places, self.world.floor_placements, self.world.doors
        )
        self.log.record_runtime(
            dict(
                record="reaction_effect",
                at=self.scene.at,
                character=sequence.character,
                action_id=sequence.action_id,
                source_action_id=action.id,
                effect=effect,
            )
        )
        self._state_transition(changed, (sequence.character, sequence.action_id, action.kind))

    def _read_running(self, at: datetime) -> None:
        """Read every running command at this instant and apply its answer.

        Sorted so two commands' readings land in one order twice; the resource
        rule is what makes that order not matter.
        """
        for running in sorted(self.scene.running, key=lambda c: c.command_id):
            reader = self._reader(running)
            before = self.scene
            candidate = reader.partway(self.world.topology(self.scene), running, at)
            if candidate.robot != before.robot:
                start = self.world.places.room(before.robot.place).anchor(before.robot.at).at
                end = self.world.places.room(candidate.robot.place).anchor(candidate.robot.at).at
                validate_robot_motion(before, start, end, self.world.floor_placements)
            validate_floor_occupancy(
                candidate, self.world.places, self.world.floor_placements, self.world.doors
            )
            self.scene = candidate
            self.log.record_command_effect(running, before, self.scene)

    def _resolve(self, due: _Due, at: datetime, stimuli: list[dict]) -> Event:
        event_id = f"e{next(self._event_ids)}"
        if due.what == "cut":
            # A command ended early, by a stop or a collision. Its reading
            # already ran — the world is exactly where the command got to — so
            # all that is left is taking it out of `running` and handing back
            # the overview's word for a line cut short.
            command_id, name, cause = due.payload
            self._stopping.discard(command_id)
            running = next(c for c in self.scene.running if c.command_id == command_id)
            # Cut after its effect landed — a handover she already holds — it
            # did what it was for, and a stop does not take that back.
            reader = self._reader(running)
            landed = reader.landed(self.scene, running)
            self._readers.pop(command_id, None)
            self.log.record_runtime(
                dict(record="command_interrupted", at=at, command_id=command_id, command=name)
                | cause
            )
            self.scene = self.scene.model_copy(
                update={
                    "running": tuple(c for c in self.scene.running if c.command_id != command_id)
                }
            )
            return CommandResult(
                event_id=event_id,
                time=at,
                command_id=command_id,
                command=name,
                output="success" if landed else "failed",
                # The robot's own stop is a reason it has, and so is a thing
                # taken from in front of its hand; any other collision's is not.
                reason=None
                if landed
                else "stopped"
                if cause["reason"] == "stop"
                else reader.COLLISION_REASONS.get(cause["action"]),
            )
        if due.what == "finish":
            command_id, name, command = due.payload
            self._readers.pop(command_id, None)
            # Taken before it leaves `running`: the finish needs what the plan
            # wrote on it — a walk's outcome — and the command object itself
            # holds only arguments.
            ended = next(c for c in self.scene.running if c.command_id == command_id)
            if isinstance(command, Stop):
                # The engine's half of stopping, written once for every command
                # there will ever be: drop the target's queued finish so it
                # never comes back on its own, and queue the cut at this same
                # instant. One race is legitimate — the target can be due to
                # end at the very instant the stop was issued, and its finish
                # holds the older queue ticket, so it resolves first as a
                # normal end. The stop then finds its work already done: the
                # goal state holds, so it succeeds, and no cut is queued.
                target = command.command_id
                dropped = next(
                    (d for d in self._due if d.what == "finish" and d.payload[0] == target),
                    None,
                )
                if dropped is None:
                    self._stopping.discard(target)
                else:
                    self._cut(target, dropped.payload[1], {"reason": "stop"})
            self.scene = self.scene.model_copy(
                update={
                    "running": tuple(c for c in self.scene.running if c.command_id != command_id)
                }
            )
            before = self.scene
            self.scene, output = command.finish(self.scene, ended)
            self.log.record_command_effect(ended, before, self.scene)
            event = CommandResult(
                event_id=event_id,
                time=at,
                command_id=command_id,
                command=name,
                output=output,
                # The plan's own word keeps its reason; a word the world
                # changed under the command (a cup taken mid-reach, a body a
                # walk tracks gone from view) has none.
                reason=command.REASONS.get(output)
                if output == ended.outcome and ended.tracks is None
                else None,
            )
            if output == "success":
                self._finished(ended, stimuli)
            return event

        raise RuntimeError(f"unknown due kind {due.what}")

    def _finished(self, ended: RunningCommand, stimuli: list[dict]) -> None:
        """What people perceive of a command that finished successfully: the
        finish a reaction listens for, and a knock heard through its door.
        Failed and cut commands have no finished-observation contract."""
        if (ended.name, "finished") in self._observed_commands:
            stimuli.append(self._command_observed(ended.command_id, ended.name, "finished"))
        if ended.name == "knock":
            door = next(d for d in self.world.doors.leaves if d.id == ended.door_id)
            stimuli.append(
                self.reactions.stimulus(
                    "robot_knock_finished",
                    source_id=ended.command_id,
                    command_id=ended.command_id,
                    room_id=door.rooms[1 - door.rooms.index(self.scene.robot.place)],
                    door_id=ended.door_id,
                )
            )

    @property
    def ends_at(self) -> datetime:
        return self.ending.ends_at

    def termination_result(self):
        return self.ending.result(self.scene.at)

    def forfeit(self) -> None:
        """End the episode now. Nothing due at this instant runs: an event
        handled after the forfeit could still name another reason."""
        if self._ended:
            raise ValueError("the episode has already ended")
        self.ending.forfeit(self.scene.at)
        self._end_episode()

    def _command_limit(self):
        self.ending.command_limit(self.scene.at, bool(self.scene.running))
