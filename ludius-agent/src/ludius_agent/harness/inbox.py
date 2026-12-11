"""The one way in.

A FIFO with two ways out: `get()` waits for the next record, `drain()` yields what
has already arrived and does not wait. No priority lane, no coalescing, no routing
table. If a world sends thirty frames a second and wants the model to see one, the
Environment puts one.

`put` may be called from any thread. The inbox remembers the loop it was made on and
crosses to it itself, so an Environment fed from another thread never sees the
event loop.
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Iterator

from .record import Record


class Inbox:
    """One per run, attached to the Environment once."""

    def __init__(self) -> None:
        self._queue: asyncio.Queue[Record] = asyncio.Queue()
        self._loop = asyncio.get_running_loop()
        self._loop_thread = threading.get_ident()

    def put(self, record: Record) -> None:
        """Add one record, from any thread. Returns before the loop has taken it."""
        if threading.get_ident() == self._loop_thread:
            self._queue.put_nowait(record)
        else:
            self._loop.call_soon_threadsafe(self._queue.put_nowait, record)

    async def get(self) -> Record:
        """The next record, waiting for one if the queue is empty."""
        return await self._queue.get()

    def get_nowait(self) -> Record:
        """The next record, or `asyncio.QueueEmpty` if there is none."""
        return self._queue.get_nowait()

    def drain(self) -> Iterator[Record]:
        """Everything already here, in order. Never waits, never blocks."""
        while True:
            try:
                yield self._queue.get_nowait()
            except asyncio.QueueEmpty:
                return

    def empty(self) -> bool:
        """True when nothing has arrived yet — what tells the loop it is idle."""
        return self._queue.empty()
