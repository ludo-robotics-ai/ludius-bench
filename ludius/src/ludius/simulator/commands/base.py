"""What every command is: its arguments, its resources, its plan, its reading and
its finish; the plan a walk carries; and the stop, the one command that ends
another."""

from __future__ import annotations

from datetime import datetime
from typing import ClassVar

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ludius.scene import (
    RunningCommand,
    Scene,
)
from ludius.scene.vocabulary import Hand, Offer, PersonHand
from ludius.simulator.matcher import Resolution
from ludius.simulator.topology import Topology
from ludius.simulator.world import World


class Command(BaseModel):
    """What every command is. Subclasses add arguments and nothing else."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    # From a small closed set. Issuing a command that wants one already held
    # raises immediately: it does not queue, and it does not warn.
    RESOURCES: ClassVar[frozenset[str]] = frozenset()
    # The reason a planned outcome word comes back with (`CommandResult.reason`).
    # Only for an outcome the plan itself chose: one that the world changed
    # under the command has none here (`COLLISION_REASONS` below).
    REASONS: ClassVar[dict[str, str]] = {}
    # The reason a `failed` cut by a character action comes back with, keyed by
    # that action's kind (`collision`): what the robot saw happen to what it
    # reached for, never which catalogue id or spot it was.
    COLLISION_REASONS: ClassVar[dict[str, str]] = {}
    # The fixed span the command occupies, in seconds, when it has one. A walk
    # is priced by its plan and a line by its words, so theirs is None and
    # `seconds` is theirs to answer; the rest answer from here. Data as well
    # as timing: the materials document lists it beside the resources.
    SPAN: ClassVar[float | None] = None

    def seconds(self, scene: Scene) -> float:
        if self.SPAN is None:
            raise NotImplementedError(f"{type(self).__name__} is priced by its plan")
        return self.SPAN

    def plan(self, scene: Scene, world: World | None) -> CommandPlan | None:
        """Lay out everything this command will do, before it starts.

        A walk resolves its sentence and routes here; a command that stays put
        returns None and is priced by `seconds` instead. Called inside the
        engine's refusal path, so a KeyError raised here — a sentence matching
        nothing — is logged and re-raised like any other refusal.
        """
        return None

    def partway(self, topology: Topology, running: RunningCommand, at: datetime) -> Scene:
        """The world at this instant, given how long this has been running.

        The engine asks every running command this at every event and applies
        the answer, because the clock stops wherever the next event is and that
        instant is rendered, logged and scored like any other — AGENTS.md,
        "a command that takes time is a sequence of scenes". An empty answer
        (the scene unchanged) is an answer; not implementing this is not, so
        the base raises rather than quietly changing nothing.
        """
        raise NotImplementedError(
            f"{type(self).__name__} occupies a span and cannot say what the world "
            "looks like part-way through it"
        )

    def collision(self, topology: Topology, running: RunningCommand) -> str | None:
        """Why a character's action has just taken this running command's
        premise away, or None while the premise holds.

        The rule for a character action and a running manipulation that meet:
        the character's action stands and the robot's command fails,
        at the instant they meet, with the reason on the run log. The engine
        asks this of every running command after every character action
        commits, with the topology of the scene it committed, and ends a
        command that answers the way a stop ends one. The default is None: a
        walk replans instead (`Simulator._refresh_walks`), and a command that
        moves nothing has no premise to lose. A manipulation's premise is what
        its plan wrote on the running command — `takes`, `rests`, `gives` —
        and this is the one place it is re-read. By the time the finish or the
        middle arrives, the premise has held through every change the world
        made since the plan, or the command is already gone.
        """
        return None

    def landed(self, scene: Scene, running: RunningCommand) -> bool:
        """Whether what this command is for already happened before its finish.

        A command cut after that comes back `success`: a stop cannot take back
        a thing she already holds. Only a command whose reading applies its
        whole effect part-way can answer True; the default is False.
        """
        return False

    def finish(self, scene: Scene, running: RunningCommand) -> tuple[Scene, str]:
        """What the world looks like once this ends, and what comes back."""
        raise NotImplementedError


class CommandPlan(BaseModel):
    """What a command will do, recorded when it starts: timed hops, result, and
    physical effects. Walks, manipulation, the vacuum, gestures and handovers
    all plan this way."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    # Empty only on a plan that moves the robot nowhere — the vacuum's, which
    # times the machine instead; the validator below holds one or the other.
    hops: tuple[tuple[str, float, str], ...] = ()
    outcome: str
    resolution: Resolution | None
    door_id: str | None = None
    search_entered: float | None = None
    search_coverage: tuple[tuple[float, tuple[str, ...]], ...] = ()
    # A field, not the last hop's clock: a pickup stands on one spot for its
    # whole span and still takes seconds.
    seconds: float = Field(ge=0)
    # (hand, thing id, room, anchor) a successful pickup applies at finish —
    # the spot included, because it is the premise the rest of the plan was
    # built on and `collision` re-reads it. Carried on the plan and then on the
    # running command, which the scene records, so the finish reads the choice
    # the duration was priced on instead of deriving it again.
    takes: tuple[Hand, str, str, str] | None = None
    # (hand, thing id, room, anchor, yaw) a successful place applies at finish —
    # `takes` run backwards, carried for the same reason.
    rests: tuple[Hand, str, str, str, float] | None = None
    inserts: tuple[Hand, str, str, str, str] | None = None
    # The hand a handover holds out for `RenderView.offering` to read, or
    # `both`. Set whether or not anything will change hands.
    offers: Offer | None = None
    # (giving hand, thing id, person, receiving hand) a handover applies at the
    # middle of its span — the reading's to apply, not finish's. The middle
    # measures her reach again where she then stands, so the plan carries no
    # spot. None on a handover nobody takes.
    gives: tuple[Hand, str, str, Hand] | None = None
    # A receive's `offers` and `gives`: the hand or hands it reaches out, and
    # (person, her hand, thing id, the robot's hand) it takes at the middle.
    receives: Offer | None = None
    takes_from: tuple[str, PersonHand, str, Hand] | None = None
    # (floor anchor, seconds after issue) the vacuum stands on from then —
    # the machine's timeline, carried for the reason `hops` is. None on
    # every plan but the vacuum's.
    vacuum: tuple[tuple[str, float], ...] | None = None
    # The gesture a gesture command holds for its span, one of
    # `render.robot_poses.GESTURES` — carried to the running command for the reason
    # `offers` is: the arms are posed from it, never written into the scene.
    gesture: str | None = None
    # The catalogue id a walk was planned against — the one match of the
    # sentence it chose, the way `gives` carries the person a handover chose.
    # A character action can move that body, so the engine re-measures this one
    # rather than resolving the sentence again and quietly walking at another.
    # None on a walk planned against no body: a room walk, and a sentence that
    # matched nothing.
    tracks: str | None = None
    # The selected reach target, including a failed grasp: what a pickup or a
    # put_inside reached for, or what a handover held out, whoever took it.
    # None when a pickup or a put_inside is out of reach.
    attempt_target: str | None = None

    @model_validator(mode="after")
    def _a_walks_clock_is_its_last_hop(self) -> CommandPlan:
        """`seconds` was a property of the hops before manipulations needed to
        diverge; for a plan that takes nothing, the two still may not disagree —
        a mis-priced walk would move the clock off its own hop timeline. A
        `failed` attempt is a manipulation too: it stands on one spot, changes
        nothing, and still spends its span."""
        if self.vacuum is not None:
            if self.hops:
                raise ValueError("a vacuum plan drives the machine, not the robot")
            return self
        if not self.hops:
            raise ValueError("a plan with no hops and no vacuum times nothing")
        if (
            self.takes is None
            and self.rests is None
            and self.gives is None
            and self.takes_from is None
            and self.inserts is None
            and self.outcome != "failed"
            and self.seconds != self.hops[-1][1]
        ):
            raise ValueError(
                f"a walk priced at {self.seconds}s whose last hop lands at "
                f"{self.hops[-1][1]}s — the clock and the timeline disagree"
            )
        progress = (() if self.search_entered is None else (self.search_entered,)) + tuple(
            at for at, _ in self.search_coverage
        )
        if any(not 0 <= at <= self.seconds for at in progress):
            raise ValueError("search progress falls outside the planned duration")
        return self


class Stop(Command):
    """End the named command where the world is right now.

    The mechanism is the engine's, written once: drop the target's queued
    finish, read the world at now like any other event does, and hand back the
    target's result with the overview's word for a line cut short — or
    `success` when the target had already `landed`. This class is only the
    argument schema and the instant it takes — which is none, deliberately, so
    the stopped command's result arrives at the same clock reading as the
    stop's own.
    """

    RESOURCES: ClassVar[frozenset[str]] = frozenset()
    SPAN: ClassVar[float] = 0.0

    command_id: str = Field(pattern=r"^c\d+$")

    def partway(self, topology: Topology, running: RunningCommand, at: datetime) -> Scene:
        scene = topology.scene
        return scene

    def finish(self, scene: Scene, running: RunningCommand) -> tuple[Scene, str]:
        return scene, "success"
