"""Own SIGINT until the evaluation's asynchronous and synchronous cleanup joins."""

import asyncio
import signal


class Interrupts:
    def __init__(self):
        self.interrupted = False
        self.cleaning = False
        self.task = None

    def __enter__(self):
        self.previous = signal.signal(signal.SIGINT, self._interrupt)
        return self

    def __exit__(self, *_):
        signal.signal(signal.SIGINT, self.previous)

    def _interrupt(self, *_):
        if self.interrupted:
            return
        self.interrupted = True
        if self.cleaning:
            return
        if self.task is not None:
            self.task.cancel()
        else:
            raise KeyboardInterrupt

    def run(self, work):
        async def main():
            self.task = asyncio.current_task()
            try:
                return await work
            finally:
                self.task = None

        # Our installed handler prevents asyncio.Runner's second-SIGINT escape.
        return asyncio.run(main())
