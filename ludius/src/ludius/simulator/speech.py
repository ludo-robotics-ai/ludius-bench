"""Canonical utterances for robot, opening, and reaction speech.

Full sentences are delivered after uninterrupted normal completion; a robot
that lost the speaker partway is given the words it heard, marked `heard: partway`.
A line reaches the robot once nobody else within its earshot has the turn
(`engine.speech_turns`).
"""

from dataclasses import asdict, dataclass
from datetime import datetime, timedelta

from ludius.episodes.reactions import SpeechProgress, SpeechStarted
from ludius.simulator.commands.speech import SECONDS_PER_WORD, spoken_prefix
from ludius.simulator.perception import hearing_between


@dataclass
class Hearing:
    eligible_at_start: bool
    uninterrupted: bool
    first_failure_at: datetime | None = None
    first_failure_reason: str | None = None


@dataclass
class Utterance:
    id: str
    speaker: str
    text: str
    emotion: str | None
    started_at: datetime
    ends_at: datetime
    source_id: str
    listeners: dict[str, Hearing]
    status: str = "speaking"
    source_action_id: str | None = None


class SpeechRuntime:
    def __init__(self, engine, models):
        """`engine` is the engine's `EngineView`, the only part of it this runtime reaches."""
        self.engine = engine
        # Whose lines a reaction listens to as they start, and word by word.
        self.observed_speakers = {
            rule.on.speaker
            for model in models.values()
            for rule in model.reactions
            if isinstance(rule.on, SpeechStarted)
        }
        self.progress_speakers = {
            rule.on.speaker
            for model in models.values()
            for rule in model.reactions
            if isinstance(rule.on, SpeechProgress)
        }
        self.utterances: dict[str, Utterance] = {}
        self.active: dict[str, Utterance] = {}

    def _record(self, kind, utterance, **extra):
        row = dict(
            record=kind,
            at=self.engine.scene.at,
            utterance_id=utterance.id,
            speaker=utterance.speaker,
            source_id=utterance.source_id,
            source_action_id=utterance.source_action_id,
            **extra,
        )
        self.engine.log.record_runtime(row)
        if utterance.speaker != "robot" and kind != "hearing_checkpoint":
            self.engine.reactions.observe(
                utterance.speaker,
                {
                    key: value
                    for key, value in row.items()
                    if key
                    not in {
                        "listeners",
                        "heard_by",
                        "heard_text",
                        "listener",
                        "eligible_at_start",
                        "uninterrupted",
                        "first_failure_at",
                        "first_failure_reason",
                    }
                },
            )

    def start(self, speaker, text, emotion, source_id, ends_at, source_action_id=None):
        if speaker in self.active:
            raise RuntimeError(f"{speaker} already speaking")
        at = self.engine.scene.at
        listeners = {}
        # Who hears a line is who is in earshot as its first word is said.
        heard_from = self.engine.hearing_scene(ahead=timedelta(seconds=SECONDS_PER_WORD))
        for actor in ("robot", *self.engine.scene.people):
            if actor == speaker:
                continue
            result = hearing_between(self.engine.world, heard_from, speaker, actor)
            listeners[actor] = Hearing(
                result.audible, result.audible, None if result.audible else at, result.reason
            )
        utterance = Utterance(
            self.engine.log.runtime_id("u"),
            speaker,
            text,
            emotion,
            at,
            ends_at,
            source_id,
            listeners,
        )
        utterance.source_action_id = source_action_id
        self.utterances[utterance.id] = utterance
        self.active[speaker] = utterance
        if speaker in self.observed_speakers:
            self.engine.enqueue("speech_started", utterance.id)
        if speaker in self.progress_speakers:
            for count in range(1, len(text.split())):
                self.engine.enqueue(
                    "speech_progress",
                    utterance.id,
                    at + timedelta(seconds=count * SECONDS_PER_WORD),
                )
        self._record(
            "utterance_started",
            utterance,
            text=text,
            emotion=emotion,
            ends_at=ends_at,
            listeners={a: asdict(h) for a, h in listeners.items()},
        )
        return utterance

    def progress(self, utterance_id):
        utterance = self.utterances[utterance_id]
        if utterance.status != "speaking":
            return None
        heard_by = tuple(
            name for name, hearing in utterance.listeners.items() if hearing.uninterrupted
        )
        if not heard_by:
            return None
        return self.engine.reactions.stimulus(
            "speech_progress",
            source_id=utterance.id,
            utterance_id=utterance.id,
            speaker=utterance.speaker,
            heard_by=heard_by,
            text=spoken_prefix(
                utterance.text, (self.engine.scene.at - utterance.started_at).total_seconds()
            ),
        )

    def checkpoint(self):
        for utterance in self.active.values():
            # Within its first word a line is still heard from where `start` placed everyone.
            first_word = utterance.started_at + timedelta(seconds=SECONDS_PER_WORD)
            scene = self.engine.hearing_scene(
                ahead=max(first_word - self.engine.scene.at, timedelta(0))
            )
            for actor, hearing in utterance.listeners.items():
                if not hearing.uninterrupted:
                    continue
                result = hearing_between(self.engine.world, scene, utterance.speaker, actor)
                if not result.audible:
                    hearing.uninterrupted = False
                    hearing.first_failure_at = self.engine.scene.at
                    hearing.first_failure_reason = result.reason
                    self._record("hearing_checkpoint", utterance, listener=actor, **asdict(hearing))

    def close(self, speaker, *, interrupted=False, reason=None):
        utterance = self.active.pop(speaker)
        utterance.status = "interrupted" if interrupted else "finished"
        heard_by = tuple(a for a, h in utterance.listeners.items() if h.uninterrupted)
        at = self.engine.scene.at
        spoken = spoken_prefix(utterance.text, (at - utterance.started_at).total_seconds())
        received = {
            actor: (
                spoken_prefix(
                    utterance.text,
                    ((hearing.first_failure_at or at) - utterance.started_at).total_seconds(),
                )
                if hearing.eligible_at_start
                else ""
            )
            for actor, hearing in utterance.listeners.items()
        }
        self._record(
            "utterance_" + utterance.status,
            utterance,
            reason=reason,
            heard_by=heard_by,
            spoken_text=spoken,
            heard_text=received,
            listeners={a: asdict(h) for a, h in utterance.listeners.items()},
        )
        if interrupted:
            return None
        for actor in heard_by:
            if actor != "robot":
                self.engine.reactions.observe(
                    actor,
                    dict(
                        kind="heard",
                        at=self.engine.scene.at,
                        utterance_id=utterance.id,
                        source_id=utterance.source_id,
                        source_action_id=utterance.source_action_id,
                        speaker=speaker,
                        text=utterance.text,
                    ),
                )
        return self.engine.reactions.stimulus(
            "speech_finished",
            source_id=utterance.id,
            utterance_id=utterance.id,
            speaker=speaker,
            heard_by=heard_by,
        )
