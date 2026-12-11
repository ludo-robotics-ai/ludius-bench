"""Commands, cached observations and event ingestion shared by the clock owner."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from contextlib import asynccontextmanager

from ludius_agent.binding import (
    Call,
    ImageBytes,
    Inbox,
    Observation,
    Record,
    Result,
    Text,
    ToolDecl,
)

from .async_client import AsyncServeClient
from .faces import annotate, as_jpeg, display_name, parse_faces
from .robot_tools import MEMORY_FETCH, validate_arguments
from .toolset import Toolset
from .wire import (
    CommandInvalid,
    CommandRefused,
    CommandResult,
    EnvironmentMetadata,
    Event,
    SceneTransition,
    WorldState,
)


def environment_context(metadata: EnvironmentMetadata, *, memory: bool) -> str:
    """What the model is told about the house before the first event: its rooms
    and doorsteps, then the household's week-long rules, all of them from the
    first episode on, and, when `memory_fetch` is offered, what those rules
    leave to it."""

    def some(rooms: frozenset[str]) -> str:
        return ", ".join(sorted(rooms)) if rooms else "none"

    labels = dict(metadata.labels)
    listed = ", ".join(f"{r} ({labels[r]})" if r in labels else r for r in metadata.rooms)
    return (
        f"The house has the following rooms: {listed}. "
        f"Rooms with curtains: {some(metadata.curtains)}. "
        f"Rooms with a television: {some(metadata.televisions)}. "
        "Use these exact room names when navigating, searching or switching a room's devices."
        + (
            " A name in parentheses is what the household calls that room; commands take the"
            " room name before it."
            if labels
            else ""
        )
        + (
            f" Doorsteps: {', '.join(metadata.doorsteps)}. A doorstep is the waiting point by"
            " that room's door on your side of it: inside the room when you are in it, outside"
            " otherwise. moveto takes it as a room and ends facing the door."
            if metadata.doorsteps
            else ""
        )
        + (
            "\nThe household's rules, which hold all week:\n"
            + "\n".join(f"- {norm}" for norm in metadata.norms)
            # With the rules listed and nothing said about memory, the actor looked
            # memory up in 3 of 10 Theory of Mind episodes against 9 of 10 without the
            # rules (one week, one actor model); with this sentence, 9 of 10 again.
            + (
                "\nThese rules are not everything you know about this home. What people told"
                " you on earlier days and what changed since (whose things are whose, who"
                " moved what, who knows what) is only in memory_fetch: when a request touches"
                " a person's things, plans or an earlier event, look it up first."
                if memory
                else ""
            )
            if metadata.norms
            else ""
        )
    )


def _result(call: Call, kind: str, **payload) -> Result:
    return Result(call.id, kind != "refused", json.dumps({"kind": kind, **payload}))


# Spelled out rather than `%a`: that reads the process locale, and this text
# reaches the model and the archive.
_WEEKDAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")


#: What the robot perceives of ludius's non-speech triggers, whose output is
#: empty (`simulator/character_actions.py`): a fall the robot saw, a ring heard house-wide.
#: The robot is not told who fell. Another trigger kind raises.
_TRIGGER_LINES = {"doorbell": "You hear the doorbell ring.", "fall": "You see someone fall."}


class CommandEnvironment:
    """One run's command half, extended by clock.ClockedEnvironment with paired notices.

    prepare owns initial I/O before attach. ingest accepts events from the sole
    advancement owner. Command and event IDs belong to the whole served run;
    assembly creates a fresh environment for every fresh benchmark run.
    call and ingest serialize so no batch member observes a different world time.
    The session journals the returned result group before consuming queued events.
    """

    name = "ludius"

    def __init__(
        self,
        client: AsyncServeClient,
        *,
        toolset: Toolset,
        panorama: bool = True,
        face_boxes: bool = True,
        recall: Callable[[str], list[dict]] | None = None,
        jpeg_views: bool = False,
    ):
        self._jpeg_views = jpeg_views
        #: Declares the tools from the served commands when `prepare` reads them.
        self._toolset = toolset
        self.tools: tuple[ToolDecl, ...] = ()
        # `recall` answers `memory_fetch` from what this control system wrote
        # before the episode (`ludius_agent.memory`). A run without memory
        # offers no memory tool, rather than one that cannot answer.
        self._recall = recall
        self.client = client
        self._panorama = panorama
        self._face_boxes = face_boxes
        self._lock = asyncio.Lock()
        self._operations: set[asyncio.Task] = set()
        self._closed = False
        self._failed = False
        self._observation: Observation | None = None
        self._metadata: EnvironmentMetadata | None = None
        self._environment_context: str | None = None
        self._state: WorldState | None = None
        self._commands: dict[str, Call] = {}
        #: command id -> the served command it was issued as, which is the
        #: call's tool except for `room_device`, issued as its action.
        self._issued_as: dict[str, str] = {}
        #: running command id -> the tool it was called as, as the model reads it.
        self._running: dict[str, str] = {}
        self._seen_commands: set[str] = set()
        self._seen_calls: set[str] = set()
        self._seen_events: set[str] = set()
        self._inbox: Inbox | None = None
        self._pending: list[Record] = []

    @asynccontextmanager
    async def _operation(self):
        if self._closed or self._failed:
            raise RuntimeError("environment is closed or failed")
        task = asyncio.current_task()
        self._operations.add(task)
        try:
            async with self._lock:
                if self._closed or self._failed:
                    raise RuntimeError("environment is closed or failed")
                yield
        except BaseException:
            self._failed = True
            raise
        finally:
            self._operations.remove(task)

    async def prepare(self) -> None:
        async with self._operation():
            if self._observation is not None:
                raise RuntimeError("prepare runs once")
            await self._prepare()
            self._environment_context = environment_context(
                self._metadata, memory=self._recall is not None
            )

    async def _prepare(self) -> None:
        self._metadata = await self.client.environment()
        memory = self._recall is not None
        self.tools = self._toolset.declare(await self.client.commands(), memory)
        named = [tool for tool in self.tools if tool.name == MEMORY_FETCH.name]
        if named != ([MEMORY_FETCH] if memory else []):
            raise ValueError(
                "a toolset declares robot_tools.MEMORY_FETCH once with memory and no memory_fetch without"
            )
        await self._ingest(await self.client.event())

    @property
    def environment_context(self) -> str:
        if self._environment_context is None:
            raise RuntimeError("prepare environment before reading context")
        return self._environment_context

    def attach(self, inbox: Inbox) -> None:
        if self._inbox is not None or self._closed:
            raise RuntimeError("environment attaches once before closure")
        self.observe()
        self._inbox = inbox
        for record in self._pending:
            inbox.put(record)
        self._pending.clear()

    def observe(self) -> Observation:
        if self._observation is None:
            raise RuntimeError("prepare environment before observing")
        return self._observation

    @property
    def state(self) -> WorldState:
        """The latest immutable wire snapshot, for the project's clock owner."""
        if self._state is None:
            raise RuntimeError("prepare environment before reading state")
        return self._state

    async def _refresh(self) -> None:
        state = await self.client.observation()
        if self._metadata is None or state.room not in self._metadata.rooms:
            raise ValueError("observed room is absent from environment metadata")
        self._running = {cid: self._commands[cid].tool for cid in state.running}
        parts = [
            Text(
                json.dumps(
                    {
                        "room": state.room,
                        "holding": dict(state.held),
                        "busy": list(state.busy),
                        "running": [f"{cid} ({tool})" for cid, tool in self._running.items()],
                        "time": f"{_WEEKDAYS[state.at.weekday()]} {state.at:%Y-%m-%d %H:%M:%S}",
                    }
                )
            )
        ]
        if self._panorama:
            # Fetched every time: serve hands out a new key per observation, and
            # draws a view it has drawn before from its cache.
            data, suffix = await self.client.view(state.view_key)
            faces = parse_faces(await self.client.faces(state.view_key))
            frame, people = annotate(ImageBytes(data, suffix), faces, draw_boxes=self._face_boxes)
            parts.extend((as_jpeg(frame) if self._jpeg_views else frame, Text(people)))
        self._state = state
        self._observation = Observation(state.at.isoformat(), tuple(parts))

    async def call(self, calls: tuple[Call, ...]) -> tuple[Result, ...]:
        async with self._operation():
            self.observe()
            answers = []
            for call in calls:
                if call.id in self._seen_calls:
                    answers.append(_result(call, "refused", reason="model call ID already used"))
                    continue
                self._seen_calls.add(call.id)
                if all(tool.name != call.tool for tool in self.tools):
                    answers.append(_result(call, "refused", reason=f"unknown tool {call.tool!r}"))
                elif call.tool == MEMORY_FETCH.name:
                    answers.append(self._fetch(call))
                else:
                    answers.append(await self._issue(call))
            await self._refresh()
            return tuple(answers)

    def _fetch(self, call: Call) -> Result:
        reason = validate_arguments(MEMORY_FETCH.name, dict(call.args))
        if reason:
            return _result(call, "refused", reason=reason)
        return _result(call, "completed", memories=self._recall(call.args["query"]))

    async def _issue(self, call: Call) -> Result:
        issued = self._toolset.translate(call, self._running)
        if isinstance(issued, str):
            return _result(call, "refused", reason=issued)
        name, args = issued
        try:
            cid = await self.client.issue(name, args)
        except (CommandInvalid, CommandRefused) as exc:
            return _result(call, "refused", reason=str(exc))
        if cid in self._seen_commands:
            raise ValueError("command ID reused within a served run")
        self._seen_commands.add(cid)
        self._commands[cid] = call
        self._issued_as[cid] = name
        self._running[cid] = call.tool
        return Result(call.id, True, self._toolset.accepted(call, cid, self._running))

    async def ingest(self, event: Event | None) -> None:
        """Refresh even on bounded null, before delivering the event."""
        async with self._operation():
            self.observe()
            await self._ingest(event)

    async def ingest_together(self, events: list[Event]) -> None:
        """Events of one world instant as one delivery: every one is read before
        any reaches the inbox, so the turn they wake has them all."""
        async with self._operation():
            self.observe()
            held: list[Record] = []
            for event in events:
                await self._ingest(event, held)
            for record in held:
                self._put(record)

    def _put(self, record: Record) -> None:
        if self._inbox is None:
            self._pending.append(record)
        else:
            self._inbox.put(record)

    async def _ingest(self, event: Event | None, held: list[Record] | None = None) -> None:
        if event is not None and (
            not isinstance(event.event_id, str) or not event.event_id.strip()
        ):
            raise ValueError("event_id must be a nonempty string")
        if event is not None and event.event_id in self._seen_events:
            raise ValueError("event delivered more than once in a run")
        cancelled: list[tuple[str, Call]] = []
        wake = True
        if isinstance(event, SceneTransition):
            ids = event.cancelled_command_ids
            if len(set(ids)) != len(ids) or any(cid not in self._commands for cid in ids):
                raise ValueError("cancelled command IDs must be distinct pending commands")
            cancelled = [(cid, self._commands.pop(cid)) for cid in ids]
            for cid in ids:
                self._issued_as.pop(cid)
        await self._refresh()
        if event is None:
            return
        self._seen_events.add(event.event_id)
        if isinstance(event, SceneTransition):
            payload = {
                "kind": "scene_transition",
                "cancelled_call_ids": [call.id for _, call in cancelled],
                "cancelled_command_ids": [cid for cid, _ in cancelled],
            }
            stopped = ", ".join(f"{cid} ({call.tool})" for cid, call in cancelled) or "none"
            summary = f"Scene changed; cancelled: {stopped}"
        elif isinstance(event, CommandResult):
            call = self._commands.pop(event.command_id)
            if self._issued_as.pop(event.command_id) != event.command:
                raise ValueError("completion command differs from accepted call")
            payload = {
                "kind": "command_result",
                "call_id": call.id,
                "command_id": event.command_id,
                "command": event.command,
                "output": event.output,
                "reason": event.reason,
            }
            summary, wake = self._toolset.finished(event, call)
        elif event.trigger == "speech":
            # `heard: partway`: the robot lost the speaker partway, and `text`
            # is the words it heard; the line says the rest went unheard.
            cut = event.output.get("heard") == "partway"
            payload = {
                "kind": "trigger",
                "trigger": "speech",
                "text": event.output["text"],
                "speaker": event.output["speaker"],
                "event_id": event.event_id,
                "world_time": event.time.isoformat(),
                **({"heard": "partway"} if cut else {}),
            }
            summary = f"{display_name(event.output['speaker'])}: {event.output['text']}"
            if cut:
                summary += " [the rest was out of earshot]"
        else:
            payload = {"kind": "trigger", "trigger": event.trigger, "output": dict(event.output)}
            if event.trigger not in _TRIGGER_LINES:
                raise ValueError(
                    f"unsupported trigger {event.trigger!r}; expected one of {sorted(_TRIGGER_LINES)}"
                )
            summary = _TRIGGER_LINES[event.trigger]
        payload["display"] = summary
        record = Record(
            "event", summary, payload=payload, t_world=event.time.isoformat(), wake=wake
        )
        if held is None:
            self._put(record)
        else:
            held.append(record)

    async def aclose(self) -> None:
        self._closed = True
        tasks = tuple(task for task in self._operations if task is not asyncio.current_task())
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        await self.client.aclose()

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        await self.aclose()
