"""The runner's synchronous serve client: identity, history and archival.

One instance speaks to one serve process, one run. The model-facing routes are
the async client's (`async_client.py`). History is read through `wire.py`;
identity and the log pass through as served.
"""

from __future__ import annotations

from types import TracebackType
from typing import Any

import httpx

from .wire import history_scenes


class ServeClient:
    """One run's serve, for what the runner reads outside the episode loop.

    `timeout=None` on purpose: the first look at a view compiles render
    kernels for 293 s on Blackwell, and a client timeout would turn a slow
    first frame into a dead run. The launcher owns liveness, not this class.
    """

    def __init__(
        self,
        base_url: str,
        *,
        timeout: float | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._http = httpx.Client(base_url=base_url, timeout=timeout, transport=transport)

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> ServeClient:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def identity(self) -> dict[str, Any]:
        return self._http.get("/identity").raise_for_status().json()

    def history(self) -> list[dict[str, Any]]:
        """Every scene before the running episode, oldest first: what the
        robot's memory is written from (`ludius_agent.memory`)."""
        return history_scenes(self._http.get("/history"))

    def log(self) -> bytes:
        """The run's own record so far, as the bytes the scorer will read.

        Kept opaque on purpose: this component archives it and never parses
        it; the log's reader is ludius's scorer.
        """
        return self._http.get("/log").raise_for_status().content
