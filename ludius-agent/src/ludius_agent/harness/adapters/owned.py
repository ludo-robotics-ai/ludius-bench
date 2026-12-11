"""Run one importable synchronous JSON operation in an owned subprocess.

The parent owns startup, pipes, deadline and joining. The child owns clients and
must close them in finally. SIGTERM unwinds Python cleanup; after one second a
stalled child is killed and reaped. This stops local work, not server compute.
Operation names and payloads come from trusted assembly, never model input.
"""

import asyncio
import contextlib
import json
import math
import sys
import time
from typing import Any


async def joined(task: asyncio.Task) -> Any:
    """Await a task through cancellation: the task completes either way, its result
    or failure comes first, and a cancellation seen meanwhile is raised after it."""
    cancelled = False
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            cancelled = True
    value = task.result()
    if cancelled:
        raise asyncio.CancelledError
    return value


async def _finish(start, communication):
    process = await start
    if communication is None:
        communication = asyncio.create_task(process.communicate())
    if process.returncode is None:
        with contextlib.suppress(ProcessLookupError):
            process.terminate()
        try:
            async with asyncio.timeout(1):
                await asyncio.shield(communication)
        except TimeoutError:
            with contextlib.suppress(ProcessLookupError):
                process.kill()
    await communication
    await process.wait()


async def run_owned(operation: str, payload: dict, *, deadline: float) -> Any:
    """Return only after the worker exits, including timeout and cancellation.

    The deadline is an absolute time.monotonic value, including caller preparation.
    Inputs and outputs must be JSON values. Failure reports class and frame locations;
    exception text and worker stderr are suppressed because SDK diagnostics may
    contain request data or credentials. There is no retry.
    """
    if not math.isfinite(deadline):
        raise ValueError("operation deadline must be finite")
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("operation deadline expired before startup")
    start = asyncio.create_task(
        asyncio.create_subprocess_exec(
            sys.executable,
            "-m",
            "ludius_agent.harness.adapters.worker",
            operation,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
    )
    communication = None
    try:
        async with asyncio.timeout(remaining):
            process = await asyncio.shield(start)
            data = json.dumps(payload, allow_nan=False).encode()
            if time.monotonic() >= deadline:
                raise TimeoutError("operation deadline expired during IPC encoding")
            communication = asyncio.create_task(process.communicate(data))
            output, _ = await asyncio.shield(communication)
            if process.returncode:
                raise RuntimeError(f"owned operation exited with status {process.returncode}")
            result = json.loads(output)
            if "error" in result:
                raise RuntimeError(
                    f"owned operation failed: {result['error']}\n" + "\n".join(result["frames"])
                )
            if time.monotonic() >= deadline:
                raise TimeoutError("operation deadline expired during IPC decoding")
            return result["value"]
    finally:
        await joined(asyncio.create_task(_finish(start, communication)))
