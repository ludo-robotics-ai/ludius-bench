"""Session-owned work, paired notices and failure propagation."""

from __future__ import annotations

import asyncio
import traceback
from collections.abc import Coroutine
from typing import Any

from .contracts import Environment


class Background:
    """Construct inside the running event loop that owns the session."""

    def __init__(self, env: Environment) -> None:
        self.env = env
        self.tasks: set[asyncio.Task] = set()
        self._notices: dict[asyncio.Task, Coroutine[Any, Any, None]] = {}
        # The first failure blocks spawn(); only already-owned work can add errors.
        self._reported_failures: list[BaseException] = []
        self.failure: asyncio.Future[BaseException] = asyncio.get_running_loop().create_future()

    def spawn(self, work: Coroutine[Any, Any, None]) -> asyncio.Task:
        try:
            self.check()
            self.env.background_began()
        except BaseException:
            work.close()
            raise
        task = asyncio.create_task(self._work(work))
        self.tasks.add(task)
        self._notices[task] = work
        task.add_done_callback(self._ended)
        return task

    async def _work(self, work: Coroutine[Any, Any, None]) -> None:
        try:
            await work
        except asyncio.CancelledError:
            raise
        except BaseException as error:
            self._failed(error)
            raise
        finally:
            # No consumer resumes between the work's final publication and this
            # notice. Task-done callbacks run too late to preserve that ordering.
            self._notice_ended(asyncio.current_task())

    def _notice_ended(self, task: asyncio.Task) -> None:
        if task not in self._notices:
            return
        # Also closes the original coroutine if its wrapper never started.
        self._notices.pop(task).close()
        try:
            self.env.background_ended()
        except BaseException as error:
            self._failed(error)

    def _failed(self, error: BaseException) -> None:
        # Retain objects: repeated observations share identity, distinct failures may share text.
        if any(error is reported for reported in self._reported_failures):
            return
        self._reported_failures.append(error)
        if not self.failure.done():
            self.failure.set_result(error)
        else:
            note = "Additional background failure:\n" + "".join(traceback.format_exception(error))
            self.failure.result().add_note(note)

    def _ended(self, task: asyncio.Task) -> None:
        if task not in self.tasks:
            return
        self.tasks.remove(task)
        if not task.cancelled() and (error := task.exception()) is not None:
            self._failed(error)
        self._notice_ended(task)

    def check(self) -> None:
        # Inspect completed tasks too: their done callbacks may still be queued.
        for task in self.tasks:
            if task.done() and not task.cancelled() and (error := task.exception()) is not None:
                self._failed(error)
        if self.failure.done():
            raise self.failure.result()

    async def supervise(self, work: Coroutine[Any, Any, None]) -> None:
        task = asyncio.create_task(work)
        try:
            self.check()
            await asyncio.wait((task, self.failure), return_when=asyncio.FIRST_COMPLETED)
            self.check()
            task.result()
        finally:
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            if not task.cancelled():
                task.result()

    async def stop(self) -> None:
        owned = tuple(self.tasks)
        for task in owned:
            if not task.done():
                task.cancel()
        if owned:
            await asyncio.gather(*owned, return_exceptions=True)
        for task in owned:
            self._ended(task)
        self.check()
