"""The one way in."""

from __future__ import annotations

import asyncio
import threading

import pytest

from ludius_agent.harness.inbox import Inbox
from ludius_agent.harness.record import Record


def event(n: int) -> Record:
    return Record(kind="event", summary=f"event {n}", payload={"n": n})


def numbers(records) -> list[int]:
    return [r.payload["n"] for r in records]


async def test_it_is_a_fifo() -> None:
    inbox = Inbox()
    for n in range(3):
        inbox.put(event(n))
    assert [(await inbox.get()).payload["n"] for _ in range(3)] == [0, 1, 2]


async def test_get_waits_for_the_next_record() -> None:
    inbox = Inbox()
    getting = asyncio.create_task(inbox.get())
    await asyncio.sleep(0)
    assert not getting.done(), "an empty inbox does not answer"
    inbox.put(event(7))
    assert (await asyncio.wait_for(getting, 1)).payload["n"] == 7


async def test_drain_yields_what_is_here_and_does_not_wait() -> None:
    inbox = Inbox()
    assert numbers(inbox.drain()) == []
    for n in range(3):
        inbox.put(event(n))
    assert numbers(inbox.drain()) == [0, 1, 2]
    assert numbers(inbox.drain()) == [], "drained is drained"


async def test_empty_and_get_nowait_are_what_tell_the_loop_it_is_idle() -> None:
    inbox = Inbox()
    assert inbox.empty()
    with pytest.raises(asyncio.QueueEmpty):
        inbox.get_nowait()
    inbox.put(event(1))
    assert not inbox.empty()
    assert inbox.get_nowait().payload["n"] == 1
    assert inbox.empty()


async def test_put_may_be_called_from_any_thread_and_order_is_kept() -> None:
    inbox = Inbox()
    hands = [
        threading.Thread(target=lambda first=first: [inbox.put(event(first + i)) for i in range(5)])
        for first in (0, 100, 200)
    ]
    for hand in hands:
        hand.start()
    for hand in hands:
        hand.join()

    seen: list[int] = []
    while len(seen) < 15:
        seen.append((await asyncio.wait_for(inbox.get(), 2)).payload["n"])

    assert sorted(seen) == sorted([0, 1, 2, 3, 4, 100, 101, 102, 103, 104, 200, 201, 202, 203, 204])
    for first in (0, 100, 200):
        one_hand = [n for n in seen if first <= n < first + 5]
        assert one_hand == sorted(one_hand), "one hand's records keep their order"


async def test_a_record_put_from_another_thread_wakes_a_waiting_loop() -> None:
    inbox = Inbox()
    getting = asyncio.create_task(inbox.get())
    await asyncio.sleep(0)
    threading.Thread(target=lambda: inbox.put(event(9))).start()
    assert (await asyncio.wait_for(getting, 2)).payload["n"] == 9
