"""How a running walk answers a character action that changed the house under it.

A walk, a search and a swing are planned against the scene they started in. A
character action can shut a door, step into the path, move the target or
change what a search has to look at; `replan_walks` plans every such command
again from where it is, and the engine queues what the new plans say.
"""

from __future__ import annotations

from datetime import timedelta
from typing import NamedTuple

from ludius.house import spot_name
from ludius.scene import RunningCommand, Scene
from ludius.simulator.commands import Command, still_in_view
from ludius.simulator.matcher import Resolution
from ludius.simulator.search_route import object_state
from ludius.simulator.world import World


class Replan(NamedTuple):
    """One command planned again: what runs now, the matcher's word on it, and
    the `command_replanned` record."""

    running: RunningCommand
    command: Command
    resolution: Resolution | None
    record: dict


def replan_walks(
    before: Scene, scene: Scene, world: World, reader, ending: set[str]
) -> tuple[Scene, list[Replan]]:
    """The scene with every affected walk replanned, and the replans in order.

    `reader` gives the command object a running command was issued as;
    `ending` holds the ids of commands a stop or a collision is already
    ending, which are left alone."""
    walks = tuple(
        c
        for c in scene.running
        if c.name == "search"
        or (c.name == "moveto" and c.arguments.get("room"))
        # A walk, or a swing, planned against a body a character action can
        # move. `tracks` is the match it chose, and None on one that
        # matched nothing and is already over.
        or (c.name in ("moveto", "turnto") and c.tracks is not None)
    )
    if not walks:
        return scene, []
    # A character action never moves the robot, so one spot answers for
    # both scenes — and it is the spot the replan will plan from.
    here = spot_name(scene.robot.place, scene.robot.at)
    # The walk graph, not the key it hangs on: a door that shuts changes the
    # key and can leave every walk edge as it was, and a replan for
    # nothing is a replan the log records. Both floors are cached, so
    # this is two filters over the edge list, not two graph builds.
    before_movement = world.topology(before).movement_edges(here)
    after_movement = world.topology(scene).movement_edges(here)
    movement_changed = before_movement != after_movement
    # Viewpoints may be outside the selected room, and a sight ray can cross
    # a door that does not border it. Replan on any closed-door change.
    sight_changed = before.closed_doors != scene.closed_doors
    replans = []
    for running in walks:
        # Object changes discard completed coverage even when movement
        # already requires a replan.
        objects_changed = running.name == "search" and object_state(
            before, world, running.arguments["room"]
        ) != object_state(scene, world, running.arguments["room"])
        # `movement_edges` is about where people stand, and the tracked
        # target is not always a person standing: a `pick_up` or a
        # `put_down` by somebody already in reach moves the thing and steps
        # nowhere, so nothing about movement changes while the destination
        # does. The second term is the reading `replan` itself will take —
        # where the target is and whether it can still be told apart from
        # here — so the trigger fires exactly when the replan would answer
        # differently, and a target nobody touched cannot fire it.
        target_moved = running.tracks is not None and still_in_view(
            before, world, here, running.tracks
        ) != still_in_view(scene, world, here, running.tracks)
        if not (
            movement_changed
            or target_moved
            or (running.name == "search" and (sight_changed or objects_changed))
        ):
            continue
        if running.command_id in ending:
            continue
        command = reader(running)
        elapsed = (scene.at - running.started_at).total_seconds()
        extra = {}
        if running.name == "search":
            entered = running.search_entered is not None and running.search_entered <= elapsed
            coverage = (
                tuple((t, ids) for t, ids in running.search_coverage if t <= elapsed)
                if not objects_changed
                else ()
            )
            plan = command.remaining(
                scene,
                world,
                entered=entered,
                covered=frozenset(name for _, ids in coverage for name in ids),
            )
            extra = {
                "search_entered": running.search_entered
                if entered
                else (None if plan.search_entered is None else elapsed + plan.search_entered),
                "search_coverage": coverage
                + tuple((elapsed + t, ids) for t, ids in plan.search_coverage),
            }
        else:
            plan = command.replan(scene, world, running)
        hops = tuple(h for h in running.hops if h[1] < elapsed)
        hops += tuple((spot, elapsed + seconds, facing) for spot, seconds, facing in plan.hops)
        ends_at = scene.at + timedelta(seconds=plan.seconds)
        revised = running.model_copy(
            update={"hops": hops, "outcome": plan.outcome, "ends_at": ends_at, **extra}
        )
        scene = scene.model_copy(
            update={
                "running": tuple(
                    revised if c.command_id == running.command_id else c for c in scene.running
                )
            }
        )
        record = dict(
            **extra,
            record="command_replanned",
            at=scene.at,
            command_id=running.command_id,
            hops=hops,
            outcome=plan.outcome,
            ends_at=ends_at,
        )
        replans.append(Replan(revised, command, plan.resolution, record))
    return scene, replans
