"""The middle of a handover: the instant a thing changes hands between the
robot and a person.

A `handover` or a `receive` transfers at one checkpoint, part-way through. The
person perceives it there, as a stimulus, once per command. What the robot has
taken from whom and put in whose hand is kept for the run, because a person's
script cannot see either (`character_actions._scripted`).
"""

from __future__ import annotations

from ludius.scene import Scene
from ludius.simulator.reaction_runtime import ReactionRuntime


class Receipts:
    def __init__(self, reactions: ReactionRuntime) -> None:
        self._reactions = reactions
        self._transferred: set[str] = set()
        self._took_from: set[str] = set()
        self._handed: set[tuple[str, str]] = set()

    def transfer(self, scene: Scene, command_id: str) -> dict | None:
        """The stimulus for a command's transfer checkpoint; None when the
        command is gone or its transfer already happened."""
        running = next((c for c in scene.running if c.command_id == command_id), None)
        if running is None or command_id in self._transferred:
            return None
        if running.takes_from is not None:
            person, _hers, thing, hand = running.takes_from
            if scene.robot.holding.get(hand) != thing:
                raise RuntimeError(f"{command_id}: take checkpoint did not take {thing}")
            self._transferred.add(command_id)
            self._took_from.add(person)
            return self._reactions.stimulus(
                "character_gave_object",
                source_id=command_id,
                command_id=command_id,
                character=person,
                object_id=thing,
                thing_kind=scene.things[thing].kind,
                received_with=running.receives,
            )
        _hand, thing, person, receiving = running.gives
        if scene.people[person].holding.get(receiving) != thing:
            # This is the one instant the middle happens at, and a receiver
            # who could not take it ended the command before it, through the
            # engine's collision rule: the reading at this instant has transferred.
            raise RuntimeError(f"{command_id}: transfer checkpoint did not transfer {thing}")
        self._transferred.add(command_id)
        self._handed.add((person, thing))
        return self._reactions.stimulus(
            "character_received_object",
            source_id=command_id,
            command_id=command_id,
            character=person,
            object_id=thing,
            thing_kind=scene.things[thing].kind,
            offered_with=running.offers,
        )

    def took_from(self, name: str) -> bool:
        """The robot has taken a held thing from `name`."""
        return name in self._took_from

    def handed(self, name: str, thing: str) -> bool:
        """The robot has put `thing` in `name`'s hand."""
        return (name, thing) in self._handed
