"""One evaluation: own all tasks, preserve the record, then publish completion."""

import asyncio
from contextlib import suppress
from dataclasses import replace

from ludius_agent import binding
from ludius_agent.binding import ModelCompactor, ModelPolicy
from ludius_agent.context import (
    COMPACTION_SYSTEM,
    NoCompaction,
    attend_for,
    earlier_scenes,
    render_for,
)
from ludius_agent.environment.async_client import AsyncServeClient
from ludius_agent.environment.clock import ClockedEnvironment
from ludius_agent.memory import remember
from ludius_agent.memory.recall import Recall
from ludius_agent.runner.archive import archive
from ludius_agent.runner.config import RunConfig, timestamp
from ludius_agent.runner.interrupts import Interrupts
from ludius_agent.runner.launcher import (
    attach,
    launch,
    list_episodes,
    require_benchmark_endpoint,
)
from ludius_agent.runner.records import INTERRUPTIONS, failures, provenance, write_json


class PolicyBudgetExceeded(RuntimeError):
    """A policy request would exceed an explicit run limit. The runner then
    forfeits the episode on serve."""


class CountedPolicy:
    def __init__(self, policy, env, config, counts):
        self.policy, self.env, self.config, self.counts = policy, env, config, counts
        self.name = policy.name
        self.at = None
        self.same = 0

    async def decide(self, messages, tools):
        if self.at != self.env.state.at:
            self.at, self.same = self.env.state.at, 0
        if (
            self.same >= self.config.same_instant_limit
            or self.counts["policy_calls"] >= self.config.total_policy_limit
        ):
            raise PolicyBudgetExceeded("policy call budget exhausted")
        self.same += 1
        self.counts["policy_calls"] += 1
        return await self.policy.decide(messages, tools)


async def _execute(config, cutoff, served, counts, recall, past):
    completed = False
    errors = []

    async def work():
        nonlocal completed
        client = AsyncServeClient(served.base_url, timeout=config.http_timeout)
        operation_errors = []
        try:
            async with ClockedEnvironment(
                client,
                cutoff=cutoff,
                toolset=config.toolset,
                panorama=not config.no_renderer,
                face_boxes=config.draws_face_boxes,
                recall=recall,
                jpeg_views=config.jpeg_views,
            ) as env:
                try:
                    await env.prepare()
                    render = render_for(
                        env, system=config.system, image_budget=config.image_budget, past=past
                    )
                    write_json(
                        config.run / "provenance.json",
                        provenance(config, cutoff, render=render, tools=env.tools),
                    )
                    harness = config.run / "harness"
                    policy = CountedPolicy(ModelPolicy(harness, config.actor), env, config, counts)
                    try:
                        await env.supervise(
                            binding.run(
                                env=env,
                                policy=policy,
                                attend=attend_for(config.toolset),
                                render=render,
                                compactor=NoCompaction()
                                if config.plain_context
                                else ModelCompactor(config.aux, system=COMPACTION_SYSTEM),
                                run_dir=harness,
                                session_completed=env.session_completed,
                            )
                        )
                    except* PolicyBudgetExceeded:
                        # The robot spent its policy calls: the episode is given
                        # up, and serve's sealed record says so, not this run's.
                        await client.forfeit()
                    else:
                        if not env.exhausted:
                            raise RuntimeError(
                                "harness returned before selected surface exhaustion"
                            )
                except BaseException as error:
                    operation_errors.append(error)
        except BaseException as error:
            operation_errors.append(error)
        _raise(operation_errors)
        completed = True

    stopped = asyncio.Event()

    async def watched_work():
        try:
            await work()
        finally:
            stopped.set()

    async def watch():
        while not stopped.is_set():
            # In a thread: an attached serve's check is a connect, which can block.
            await asyncio.to_thread(served.require_alive)
            # The timeout is a liveness poll, not an operation failure.
            with suppress(TimeoutError):
                await asyncio.wait_for(stopped.wait(), timeout=0.5)

    try:
        async with asyncio.TaskGroup() as group:
            group.create_task(watched_work())
            group.create_task(watch())
    except BaseException as error:
        errors.append(error)
    if not errors and not completed:
        errors.append(asyncio.CancelledError())
    _raise(errors)


def _raise(errors):
    if len(errors) == 1:
        error = errors[0]
        while isinstance(error, BaseExceptionGroup) and len(error.exceptions) == 1:
            error = error.exceptions[0]
        raise error
    if errors:
        raise BaseExceptionGroup("evaluation failures", errors)


async def execute(config, cutoff, served, *, counts=None, recall=None, past=""):
    """Shield ownership cleanup from repeated caller cancellation, then propagate."""
    task = asyncio.create_task(
        _execute(
            config,
            cutoff,
            served,
            counts if counts is not None else {"policy_calls": 0},
            recall,
            past,
        )
    )
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError as cancelled:
        task.cancel()
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                continue
            except BaseException:
                break
        errors = [cancelled]
        if not task.cancelled() and task.exception() is not None:
            errors.append(task.exception())
        _raise(errors)


def evaluate(config: RunConfig):
    """Own the complete run and restore signal handling only after cleanup."""
    with Interrupts() as interrupts:
        return _evaluate(config, interrupts)


def _evaluate(config, interrupts):
    """One fresh server and one fresh harness per episode.

    An episode that fails is recorded and the week goes on: episodes are
    independent, which is the point of running them apart, and one bad
    episode must not cost the others. The run still ends failed. An
    interruption stops the week where it is.
    """
    if config.serve_url is None:
        require_benchmark_endpoint()
        config.preflight()
        week = list_episodes(config.scenario, config.ludius_root, timeout=config.ready_timeout)
    else:
        # The serve beside this process holds the benchmark's endpoint and the
        # run's folder, and runs the one episode it was started with.
        _, week = attach(config.serve_url, config.scenario)
    strangers = [name for name in config.episodes if name not in week]
    if strangers:
        raise ValueError(f"{strangers} are not in {config.scenario}'s week: {list(week)}")
    chosen = [name for name in week if not config.episodes or name in config.episodes]
    config.run.mkdir(parents=True, exist_ok=config.serve_url is not None)
    states = {name: "pending" for name in chosen}
    errors = []

    def report(state):
        write_json(config.run / "status.json", {"state": state, "episodes": states})

    report("running")
    for name in chosen:
        states[name] = "running"
        report("running")
        try:
            _evaluate_episode(
                replace(config, run=config.run / "episodes" / name),
                name,
                interrupts,
                config.memory_cache or config.run / "memory",
            )
        except Exception as error:
            errors.append(error)
            states[name] = "failed"
        except BaseException as error:
            # An interruption, alone or grouped with what it interrupted, and
            # anything else that is not an episode's own failure.
            errors.append(error)
            states[name] = "interrupted"
            break
        else:
            states[name] = "complete"
    report(
        "interrupted" if "interrupted" in states.values() else "failed" if errors else "complete"
    )
    _raise(errors)


def _evaluate_episode(config, episode, interrupts, cache):
    """Fresh-only synchronous process owner; the CLI never resumes an uncertain run.

    With a memory model, the robot's memory is written from the served
    history before the episode starts, the run's `cache` keeping each past
    written so the next episode writes on from it, and kept beside the episode
    as `memory/remembered.json`.
    """
    served = None
    owned = False
    errors = []
    counts = {"policy_calls": 0}
    # The episode before this one ended in its cleanup, where an interrupt is
    # noted and not acted on. This one is live again: an interrupt cancels it.
    interrupts.cleaning = False
    try:
        # An attached serve has made the episode's folder to write `simulator/` in.
        config.run.mkdir(parents=True, exist_ok=config.serve_url is not None)
        owned = True
        if config.serve_url is None:
            served = launch(
                config.scenario,
                config.run,
                episode=episode,
                history=config.memory is not None or config.history_in_prompt,
                no_renderer=config.no_renderer,
                render_width=config.render_width,
                ready_timeout=config.ready_timeout,
                ludius_root=config.ludius_root,
                human_model=config.human_model,
                interrupts=interrupts,
            )
        else:
            served, _ = attach(config.serve_url, config.scenario)
        write_json(config.run / "status.json", {"state": "running", **counts})
        with served.client() as client:
            identity = client.identity()
        served_episodes = [row["episode"] for row in identity["episodes"]]
        if served_episodes != [episode]:
            raise RuntimeError(f"the server is running {served_episodes}, not {[episode]}")
        recall = None
        past = ""
        if config.history_in_prompt or config.memory is not None:
            with served.client() as client:
                scenes = client.history()
        if config.history_in_prompt:
            past = earlier_scenes(scenes)
        if config.memory is not None:
            work = config.run / "memory"
            written = interrupts.run(remember(scenes, model=config.memory, cache=cache, work=work))
            write_json(work / "remembered.json", {"scenes": len(scenes), **written})
            recall = Recall(written["memories"])
        interrupts.run(
            execute(
                config,
                timestamp(identity["ends_at"]),
                served,
                counts=counts,
                recall=recall,
                past=past,
            )
        )
    except BaseException as error:
        errors.append(error)
    interrupts.cleaning = True
    if served is not None:
        try:
            served.require_alive()
            with served.client() as client:
                archive(client, config.run)
        except BaseException as error:
            errors.append(error)
        try:
            served.stop()
        except BaseException as error:
            errors.append(error)
    if interrupts.interrupted and INTERRUPTIONS.isdisjoint(
        name for error in errors for name in failures(error)
    ):
        errors.append(KeyboardInterrupt())
    if owned:
        names = [name for error in errors for name in failures(error)]
        state = (
            "interrupted"
            if not INTERRUPTIONS.isdisjoint(names)
            else "failed"
            if errors
            else "complete"
        )
        try:
            write_json(
                config.run / "status.json",
                {"state": state, "complete": not errors, "failures": names, **counts},
            )
        except BaseException as error:
            errors.append(error)
    _raise(errors)
