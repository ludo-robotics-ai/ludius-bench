"""When an episode ends, and what it counts on the way there.

The episode's own limits (`Termination`) move its end earlier: a time limit
and a completed observation at the start, a spent command budget when the
last admitted command is over, a dialogue limit and a heard disclosure as
they happen, and a forfeit at once. The engine asks this object when the episode ends and tells it
what it counts; it never reads the limits itself.
"""

from __future__ import annotations

from datetime import datetime, timedelta

from ludius.episodes.termination import Termination


class TerminationCounter:
    def __init__(self, termination: Termination | None, people, start: datetime, ends_at):
        self.termination = termination
        self.ends_at = ends_at
        self.reason = "calendar_window"
        self.command_attempts = 0
        self.dialogue_exchanges = 0
        self._heard_actions = set()
        self._awaiting_partner = False
        if termination is None:
            return
        termination.validate_people(people)
        deadline = start + timedelta(seconds=termination.max_simulated_seconds)
        if deadline < self.ends_at:
            self.ends_at = deadline
            self.reason = "time_limit"
        if termination.observation_seconds is not None:
            deadline = start + timedelta(seconds=termination.observation_seconds)
            # Completed observation is evidence even at a safety boundary.
            if deadline <= self.ends_at:
                self.ends_at = deadline
                self.reason = "observation_complete"

    def attempt(self) -> None:
        """Count one command the robot tried, or refuse it past the budget."""
        if self.termination is None:
            return
        # This is an execution-attempt bound: stop and refused requests count too.
        if self.command_attempts >= self.termination.max_robot_commands:
            raise ValueError("episode command budget exhausted; advance to its boundary")
        self.command_attempts += 1

    def command_limit(self, at: datetime, running: bool) -> None:
        if (
            self.termination is not None
            and self.command_attempts >= self.termination.max_robot_commands
            and not running
            and at < self.ends_at
        ):
            # The last admitted robot command finishes, then all remaining episode work
            # ends at that boundary. Character speech gets the usual interrupted record.
            self.ends_at = at
            self.reason = "command_limit"

    def forfeit(self, at: datetime) -> None:
        """The control system gave the episode up: it ends now."""
        self.ends_at = at
        self.reason = "forfeit"

    def heard(self, source_action_id: str | None, at: datetime) -> None:
        """The robot heard a whole line said by this action."""
        if self.termination is None or self.termination.after_heard is None:
            return
        target = self.termination.after_heard
        if source_action_id not in target.action_ids:
            return
        self._heard_actions.add(source_action_id)
        if self._heard_actions == set(target.action_ids):
            deadline = at + timedelta(seconds=target.grace_seconds)
            # The full grace interval counts even when a safety boundary ties it.
            if deadline <= self.ends_at:
                self.ends_at = deadline
                self.reason = "disclosure_complete"

    def exchange(self, stimulus: dict, at: datetime) -> None:
        """A line finished: the robot's to the partner, or the partner's answer."""
        if self.termination is None or self.termination.dialogue_partner is None:
            return
        partner = self.termination.dialogue_partner
        if stimulus["speaker"] == "robot" and partner in stimulus["heard_by"]:
            self._awaiting_partner = True
        elif (
            stimulus["speaker"] == partner
            and "robot" in stimulus["heard_by"]
            and self._awaiting_partner
        ):
            self._awaiting_partner = False
            self.dialogue_exchanges += 1
            if self.dialogue_exchanges >= self.termination.max_dialogue_exchanges:
                self.ends_at = min(self.ends_at, at)
                self.reason = "dialogue_limit"

    def result(self, at: datetime) -> dict:
        return {
            "reason": self.reason,
            "command_attempts": self.command_attempts,
            "dialogue_exchanges": self.dialogue_exchanges,
            "at": at.isoformat(),
            "limits": None
            if self.termination is None
            else self.termination.model_dump(mode="json"),
        }
