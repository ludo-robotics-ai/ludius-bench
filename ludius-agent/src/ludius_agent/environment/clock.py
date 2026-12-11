"""The environment's sole bounded advancement task and session handoff."""

from __future__ import annotations

import asyncio
from collections.abc import Coroutine
from datetime import datetime
from pathlib import Path
from typing import Any

from ludius_agent.binding import Call, Record, Result

from .commands import CommandEnvironment


class ClockedEnvironment(CommandEnvironment):
    """Run with supervise(binding.run(..., session_completed=env.session_completed)).

    The runner supplies the selected cutoff. Only this owned pump calls advance.
    A delivered record closes the gate until the harness leaves and reenters idle.
    One session spans the served surface, which is one episode. It closes when
    that surface is exhausted: what the robot remembers was written before the
    episode from the week's earlier scenes, and a session cut short by a quiet
    stretch would start the rest of its episode knowing nothing of the first part.
    Exhaustion is a surface fact; archival and final run status belong to assembly.
    """

    def __init__(
        self,
        client,
        *,
        cutoff: datetime,
        toolset,
        panorama: bool = True,
        face_boxes: bool = True,
        recall=None,
        jpeg_views: bool = False,
    ):
        super().__init__(
            client,
            toolset=toolset,
            panorama=panorama,
            face_boxes=face_boxes,
            recall=recall,
            jpeg_views=jpeg_views,
        )
        self.cutoff = cutoff
        self._idle = False
        self._background = 0
        self._delivery_pending = False
        self._closing = False
        self._exhausted = False
        self._changed = asyncio.Event()
        self._supervised = False

    @property
    def exhausted(self) -> bool:
        return self._exhausted

    async def _prepare(self) -> None:
        await super()._prepare()
        if self.cutoff < self.state.at:
            raise ValueError("cutoff precedes opening observation")

    async def call(self, calls: tuple[Call, ...]) -> tuple[Result, ...]:
        if self._idle or self._closing:
            raise RuntimeError("calls require an active session")
        return await super().call(calls)

    def idle_began(self) -> None:
        if self._idle or self._inbox is None:
            raise RuntimeError("invalid idle begin")
        self._idle = True
        self._changed.set()

    def idle_ended(self) -> None:
        if not self._idle:
            raise RuntimeError("idle end without begin")
        self._idle = False
        self._delivery_pending = False
        self._changed.set()

    def background_began(self) -> None:
        if self._inbox is None:
            raise RuntimeError("background before attach")
        self._background += 1
        self._changed.set()

    def background_ended(self) -> None:
        if self._background == 0:
            raise RuntimeError("background count underflow")
        self._background -= 1
        # Completion is published before this notice. Its get may have removed
        # it without yet resuming the waiting Session, exactly like a world event.
        if self._idle:
            self._delivery_pending = True
        self._changed.set()

    def _can_advance(self) -> bool:
        return (
            self._idle
            and not self._background
            and not self._delivery_pending
            and self._inbox is not None
            and self._inbox.empty()
            and not self._exhausted
            and not self._closing
        )

    async def _pump(self) -> None:
        while True:
            await self._changed.wait()
            self._changed.clear()
            if not self._can_advance():
                continue
            event = await self.client.advance(until=self.cutoff)
            # Mark delivery before any await which can wake a consumer.
            if event is not None:
                self._delivery_pending = True
                # What the world says at one instant reaches the robot together.
                # The engine hands lines it held while someone had the floor over
                # one per advance, all at the instant the floor frees; a robot woken
                # on the first answered it without the question said after it.
                # The cutoff instant is left alone: an advance there closes the surface.
                events = [event]
                while event.time < self.cutoff:
                    later = await self.client.advance(until=event.time)
                    if later is None:
                        break
                    events.append(later)
                await self.ingest_together(events)
                continue
            await self.ingest(event)
            self._exhausted = True
            self._closing = True
            self._inbox.put(
                Record(
                    "finish_session",
                    "selected surface exhausted",
                    payload={
                        "cutoff": self.cutoff.isoformat(),
                        "observed_at": self.state.at.isoformat(),
                    },
                )
            )

    async def session_completed(self, journal_path: Path) -> None:
        """After successful journal closure. The one session was the run."""
        if not self._closing or not self._idle or self._background:
            raise RuntimeError("invalid session completion transition")

    async def supervise(self, harness: Coroutine[Any, Any, None]) -> None:
        """Own both tasks once: normal harness return stops the pump; either failure joins both."""
        if self._supervised or self._closed or self._failed or self._state is None:
            harness.close()
            raise RuntimeError("supervise requires a fresh prepared environment")
        self._supervised = True
        pump = asyncio.create_task(self._pump(), name="ludius-advance")
        runner = asyncio.create_task(harness, name="ludius-harness")
        try:
            await asyncio.wait((pump, runner), return_when=asyncio.FIRST_COMPLETED)
            if pump.done():
                pump.result()
                raise RuntimeError("advancement pump returned unexpectedly")
            runner.result()
        finally:
            for task in (pump, runner):
                if not task.done():
                    task.cancel()
            await asyncio.gather(pump, runner, return_exceptions=True)
            errors = [
                task.exception()
                for task in (pump, runner)
                if not task.cancelled() and task.exception() is not None
            ]
            if len(errors) > 1:
                raise BaseExceptionGroup("advancement and harness failed", errors)
            if errors:
                raise errors[0]
