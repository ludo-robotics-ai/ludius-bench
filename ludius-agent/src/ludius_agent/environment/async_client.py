"""The environment's async serve client: the routes the episode loop calls.

Answers are read through `wire.py`, as the runner's synchronous client reads
its own. Requests are never retried.
"""

from collections.abc import Mapping
from datetime import datetime
from typing import Any

import httpx

from .wire import (
    EnvironmentMetadata,
    Event,
    WorldState,
    issued_command_id,
    parse_environment,
    parse_event,
    parse_observation,
    view_faces,
    view_image,
    view_path,
)


class AsyncServeClient:
    """Assembly explicitly chooses a timeout and owns serve process liveness.

    A cold panorama may take minutes. None disables HTTP deadlines, so assembly
    must enforce its run deadline and close this client on failure/cancellation.
    Closing the environment cancels and joins its operations before client closure.
    An uncertain issue response aborts the run; it must never be retried.
    """

    def __init__(
        self,
        base_url: str,
        *,
        timeout: float | None,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        self._http = httpx.AsyncClient(base_url=base_url, timeout=timeout, transport=transport)

    async def aclose(self) -> None:
        await self._http.aclose()

    async def environment(self) -> EnvironmentMetadata:
        response = await self._http.get("/environment")
        return parse_environment(response.raise_for_status().json())

    async def observation(self) -> WorldState:
        response = await self._http.get("/observation")
        return parse_observation(response.raise_for_status().json())

    async def commands(self) -> dict[str, dict[str, Any]]:
        response = await self._http.get("/commands")
        return response.raise_for_status().json()

    async def event(self) -> Event | None:
        response = await self._http.get("/event")
        return parse_event(response.raise_for_status().json()["event"])

    async def advance(self, until: datetime | None = None) -> Event | None:
        """Run to the next event, or, given `until`, no further than that instant.

        A bounded null consumes no event. The clock may stop at an episode
        end before the requested bound; it does not establish exhaustion.
        A null event without `until` means the week is over.
        """
        response = await self._http.post(
            "/advance", json={} if until is None else {"until": until.isoformat()}
        )
        return parse_event(response.raise_for_status().json()["event"])

    async def forfeit(self) -> Event | None:
        """Give the episode up: serve ends and seals it at the clock, and
        scoring records it as `forfeit`."""
        response = await self._http.post("/forfeit")
        return parse_event(response.raise_for_status().json()["event"])

    async def issue(self, command: str, arguments: Mapping[str, Any]) -> str:
        response = await self._http.post(
            "/issue", json={"command": command, "arguments": dict(arguments)}
        )
        return issued_command_id(response)

    async def view(self, key: str) -> tuple[bytes, str]:
        return view_image(await self._http.get(view_path(key)))

    async def faces(self, key: str) -> list:
        """Whose face is where in that view, as the benchmark names them."""
        return view_faces(await self._http.get(view_path(key, faces=True)))
