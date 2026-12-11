"""When a line the robot heard reaches it: once it is the robot's turn.

Someone who answers a line the moment it ends has taken the turn, and so has
anyone still talking within the robot's earshot: the line waits until they
finish, and so does every line behind it. Delivered at once, a request let the
robot set off on it while the next request was being said, and walk out of
earshot of that one. A speaker going straight on with the next line of the same
reaction holds nothing, so a short correction reaches the robot before the
reason that follows it.

A line the robot walked out of earshot of is the words it heard, marked cut;
trigger outputs are strings. A heard termination counts a line from here, when
the robot has it.
"""

from __future__ import annotations

from collections import deque
from datetime import datetime

from ludius.episodes.reactions import SayAction
from ludius.simulator.commands.speech import spoken_prefix
from ludius.simulator.engine.termination import TerminationCounter
from ludius.simulator.events import Trigger
from ludius.simulator.reaction_runtime import ActionSequence, ReactionRuntime
from ludius.simulator.speech import SpeechRuntime, Utterance


class SpeechTurns:
    """`enqueue` is the engine's; `due` handed to a method is the engine's
    queue as it stands, read and never changed."""

    def __init__(
        self,
        speech: SpeechRuntime,
        reactions: ReactionRuntime,
        ending: TerminationCounter,
        enqueue,
        event_ids,
    ) -> None:
        self._speech = speech
        self._reactions = reactions
        self._ending = ending
        self._enqueue = enqueue
        self._event_ids = event_ids
        # Lines the robot heard end, oldest first, each with the reaction that
        # said it, waiting for their turn to reach it: `deliver`.
        self._waiting: deque[tuple[Utterance, ActionSequence | None]] = deque()
        # The reaction saying each line still under way.
        self._said_by: dict[str, ActionSequence] = {}

    def said(self, utterance_id: str, sequence: ActionSequence) -> None:
        """A reaction started this line."""
        self._said_by[utterance_id] = sequence

    def end_episode(self) -> None:
        self._said_by.clear()

    def close_ended(self, at: datetime) -> list[dict]:
        """Close every line over by `at`, queue the robot's hearing of each one
        it heard, and finish the action that said it. Returns the stimuli."""
        stimuli = []
        for speaker, utterance in tuple(self._speech.active.items()):
            if utterance.ends_at <= at:
                stimulus = self._speech.close(speaker)
                sequence = self._said_by.pop(utterance.id, None)
                if speaker != "robot" and _robot_heard(utterance):
                    self._waiting.append((utterance, sequence))
                    self._enqueue("speech_delivery", None)
                if stimulus is not None:
                    stimuli.append(stimulus)
                    self._ending.exchange(stimulus, at)
                if sequence is not None:
                    self._reactions.finish_action(sequence)
        return stimuli

    def deliver(self, at: datetime, due) -> Trigger | None:
        """The oldest line the robot heard end, once it is the robot's turn."""
        if not self._waiting or self._floor_taken(at, due):
            return None
        utterance = self._waiting.popleft()[0]
        whole = utterance.listeners["robot"].uninterrupted
        if whole:
            self._ending.heard(utterance.source_action_id, at)
        return Trigger(
            event_id=f"e{next(self._event_ids)}",
            time=at,
            trigger="speech",
            output={
                "text": _robot_heard(utterance),
                "speaker": utterance.speaker,
                **({} if whole else {"heard": "partway"}),
            },
        )

    def queue_next(self, at: datetime, due) -> None:
        """Queue a delivery when the floor came free here, or a line still
        waits behind the one just delivered."""
        if (
            self._waiting
            and not self._floor_taken(at, due)
            and all(d.what != "speech_delivery" for d in due)
        ):
            self._enqueue("speech_delivery", None)

    def _floor_taken(self, at: datetime, due) -> bool:
        """Another reaction than the oldest waiting line's has the turn: a
        line of it the robot can hear is under way, or it is due to start now
        with a line still to say. A look or gesture before that line takes no
        time, so the turn is held through it."""
        own = self._waiting[0][1]
        return any(
            speaker != "robot"
            and line.listeners["robot"].uninterrupted
            and self._said_by.get(line.id) is not own
            for speaker, line in self._speech.active.items()
        ) or any(
            d.what == "action_start"
            and d.at <= at
            and d.payload[0] is not own
            and any(isinstance(a, SayAction) for a in d.payload[0].actions[d.payload[1] :])
            for d in due
        )


def _robot_heard(utterance: Utterance) -> str:
    """The words of a finished line the robot heard: all of it, the words
    before it lost the speaker, or none when it never had them."""
    hearing = utterance.listeners["robot"]
    if hearing.uninterrupted:
        return utterance.text
    if not hearing.eligible_at_start:
        return ""
    lost = (hearing.first_failure_at - utterance.started_at).total_seconds()
    return spoken_prefix(utterance.text, lost)
