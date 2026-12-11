"""The served run's wire contract, typed, shared by both serve clients.

What this module knows is serve's contract: the routes' payloads, their
shapes and their error mapping. What it deliberately does not know is
everything above: what a tool is, when time may move, what an event means to a
harness. That layer is the project environment's. The runner's synchronous
client (`client.py`) and the environment's async client (`async_client.py`)
read every answer they interpret through the functions here, so both apply the
same checks; `/identity`, `/commands` and `/log` pass through as served.

The shapes here mirror `ludius.simulator.events` and the serve router on the
other side of the wire, and `tests/serve_double.py` is the double that pins
them. A payload this module does not recognise is a contract drift and raises;
nothing is skipped or defaulted.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from types import MappingProxyType
from typing import Any
from urllib.parse import quote

import httpx


@dataclass(frozen=True)
class EnvironmentMetadata:
    """The public canonical room catalogue, what the household calls a room
    where the world says, the rooms' doorsteps, and which rooms have which of
    the devices a room can lack: what a hub app shows before anything is
    switched. Beside it, the household norms that hold all week, in the
    world's order."""

    rooms: tuple[str, ...]
    curtains: frozenset[str]
    televisions: frozenset[str]
    norms: tuple[str, ...]
    labels: tuple[tuple[str, str], ...] = ()
    doorsteps: tuple[str, ...] = ()


_ROOM_KEYS = {"name", "curtains", "television"}
_CANONICAL = r"[a-z][a-z0-9]*(?:-[a-z0-9]+)*"


def parse_environment(data: Any) -> EnvironmentMetadata:
    if not isinstance(data, dict) or set(data) != {"rooms", "household_norms"}:
        raise ValueError("invalid environment: expected only rooms and household_norms")
    norms = data["household_norms"]
    if not isinstance(norms, dict) or any(
        not key.strip() or not isinstance(text, str) or not text.strip()
        for key, text in norms.items()
    ):
        raise ValueError("invalid environment household_norms: expected nonblank text by id")
    rooms = data["rooms"]
    if (
        not isinstance(rooms, list)
        or not rooms
        or any(
            not isinstance(room, dict)
            or set(room) - {"label", "doorstep"} != _ROOM_KEYS
            or not isinstance(room.get("label", "-"), str)
            or not room.get("label", "-").strip()
            or not isinstance(room.get("doorstep", "x"), str)
            or re.fullmatch(_CANONICAL, room.get("doorstep", "x")) is None
            or not isinstance(room["name"], str)
            or re.fullmatch(_CANONICAL, room["name"]) is None
            or not isinstance(room["curtains"], bool)
            or not isinstance(room["television"], bool)
            for room in rooms
        )
    ):
        raise ValueError(
            "invalid environment rooms: expected name, curtains, television"
            " (and a label and a doorstep) per room"
        )
    names = [room["name"] for room in rooms]
    if len(set(names)) != len(names) or names != sorted(names):
        raise ValueError("invalid environment rooms: expected sorted distinct canonical names")
    return EnvironmentMetadata(
        tuple(names),
        frozenset(room["name"] for room in rooms if room["curtains"]),
        frozenset(room["name"] for room in rooms if room["television"]),
        tuple(norms.values()),
        tuple((room["name"], room["label"]) for room in rooms if "label" in room),
        tuple(room["doorstep"] for room in rooms if "doorstep" in room),
    )


class CommandRefused(Exception):
    """The world would not start the command now: a fact, not a fault.

    The refusal text is the world's own sentence; whoever drives the model
    decides how it reaches it.
    """


class CommandInvalid(Exception):
    """The world could not read the command at all: wrong name or arguments.

    Distinct from a refusal: a refusal is the world saying no to a well-formed
    ask, this is the ask itself being malformed.
    """


class NoRenderer(Exception):
    """This run was built without a renderer; nothing can be drawn."""


class NoHistory(Exception):
    """This run was served without the week's earlier scenes."""


class ViewNotFound(Exception):
    """No observation has handed out this view key.

    Its own type, not `KeyError`: the parsing in this module raises a plain
    `KeyError` on contract drift, and the deliberate signal must not be
    catchable as the bug.
    """


@dataclass(frozen=True)
class WorldState:
    """The world at the instant the clock is on. Reading it moves nothing.

    `room`, `position` and `held` are the robot's proprioception, its own
    body, handed over rather than inferred. `held` says whether each hand has
    something in it, never what; `position` is the standing spot's coordinates
    (a position is a name in this world, and these are the name's). `busy` is
    what the running commands occupy, as the world refuses on it.
    """

    at: datetime
    running: tuple[str, ...]
    room: str
    position: tuple[float, float]
    held: Mapping[str, bool]
    busy: tuple[str, ...]
    view_key: str


@dataclass(frozen=True)
class CommandResult:
    """A command the robot issued, coming back at the moment it ended."""

    event_id: str
    time: datetime
    command_id: str
    command: str
    output: str
    #: What the body learned by trying, where the world gives one.
    reason: str | None = None


@dataclass(frozen=True)
class Trigger:
    """The world doing something. `output` has the shape that trigger defines.

    Speech carries its text and the speaker the benchmark named.
    """

    event_id: str
    time: datetime
    trigger: str
    output: Mapping[str, Any]


@dataclass(frozen=True)
class SceneTransition:
    """A new public scene, cancelling commands without completion outcomes."""

    event_id: str
    time: datetime
    cancelled_command_ids: tuple[str, ...]


Event = CommandResult | Trigger | SceneTransition

_VIEW_PREFIX = "/view/"
#: A served command ID: `c` and its number within the served process.
_COMMAND_ID = re.compile(r"c[0-9]+")


def parse_event(data: dict[str, Any] | None) -> Event | None:
    if data is None:
        return None
    if not isinstance(data, dict):
        raise ValueError("invalid event: expected an object")
    kind = data["kind"]
    if kind == "scene_transition":
        if (
            set(data) != {"kind", "event_id", "time", "cancelled_command_ids"}
            or not isinstance(data["event_id"], str)
            or not data["event_id"].strip()
            or not isinstance(data["time"], str)
            or not isinstance(data["cancelled_command_ids"], list)
            or any(
                not isinstance(cid, str) or _COMMAND_ID.fullmatch(cid) is None
                for cid in data["cancelled_command_ids"]
            )
            or len(set(data["cancelled_command_ids"])) != len(data["cancelled_command_ids"])
        ):
            raise ValueError("invalid scene transition event")
        return SceneTransition(
            data["event_id"],
            datetime.fromisoformat(data["time"]),
            tuple(data["cancelled_command_ids"]),
        )
    if kind in ("command_result", "trigger"):
        fields = (
            ("event_id", "time", "command_id", "command", "output")
            if kind == "command_result"
            else ("event_id", "time", "trigger")
        )
        if any(not isinstance(data[field], str) for field in fields):
            raise ValueError("invalid event string fields")
        if kind == "trigger" and (
            not isinstance(data["output"], dict)
            or any(
                not isinstance(k, str) or not isinstance(v, str) for k, v in data["output"].items()
            )
        ):
            raise ValueError("invalid event trigger output")
        # The benchmark names the speaker; nothing here recognises a voice. A
        # line the robot lost partway carries `heard: partway`, and its text
        # is the words heard.
        if (
            kind == "trigger"
            and data["trigger"] == "speech"
            and (
                set(data["output"]) - {"heard"} != {"text", "speaker"}
                or data["output"].get("heard", "partway") != "partway"
                or not data["output"]["speaker"].strip()
            )
        ):
            raise ValueError("speech is a text and a named speaker, heard whole or partway")
    if kind == "command_result":
        return CommandResult(
            event_id=data["event_id"],
            time=datetime.fromisoformat(data["time"]),
            command_id=data["command_id"],
            command=data["command"],
            output=data["output"],
            reason=_reason(data.get("reason")),
        )
    if kind == "trigger":
        return Trigger(
            event_id=data["event_id"],
            time=datetime.fromisoformat(data["time"]),
            trigger=data["trigger"],
            # A proxy, so the frozen dataclass is frozen all the way down.
            output=MappingProxyType(dict(data["output"])),
        )
    raise ValueError(f"the wire carried an event of unknown kind {kind!r}: {data}")


def _reason(value: Any) -> str | None:
    if value is not None and (not isinstance(value, str) or not value.strip()):
        raise ValueError("a command result's reason is a nonblank string or absent")
    return value


def _turn(turn: Any) -> bool:
    """Said or done by a speaker, or a story: what had happened, told by no one."""
    if not isinstance(turn, dict) or not isinstance(turn.get("text"), str):
        return False
    if turn.get("kind") == "story":
        return set(turn) == {"kind", "text"}
    return (
        set(turn) == {"speaker", "kind", "text"}
        and turn["kind"] in ("say", "action")
        and isinstance(turn["speaker"], str)
    )


def parse_history(data: Any) -> list[dict[str, Any]]:
    scenes = data.get("scenes") if isinstance(data, dict) and set(data) == {"scenes"} else None
    if not isinstance(scenes, list) or any(
        not isinstance(scene, dict)
        or set(scene) != {"on", "at", "place", "turns"}
        or not isinstance(scene["on"], str)
        or re.fullmatch(r"\d{4}-\d{2}-\d{2}", scene["on"]) is None
        or not isinstance(scene["at"], str)
        or re.fullmatch(r"\d{2}:\d{2}", scene["at"]) is None
        or not isinstance(scene["place"], str)
        or not isinstance(scene["turns"], list)
        or any(not _turn(turn) for turn in scene["turns"])
        for scene in scenes
    ):
        raise ValueError("invalid history: expected scenes of day, time, place and turns")
    return scenes


def parse_observation(data: dict[str, Any]) -> WorldState:
    for key in ("room", "view"):
        if not isinstance(data[key], str):
            raise ValueError(f"invalid observation {key}")
    if not isinstance(data["running"], list) or any(
        not isinstance(cid, str) for cid in data["running"]
    ):
        raise ValueError("invalid observation running IDs")
    held = data["held"]
    if (
        not isinstance(held, dict)
        or set(held) != {"left", "right"}
        or any(type(full) is not bool for full in held.values())
    ):
        raise ValueError("invalid observation held hands")
    if not isinstance(data["busy"], list) or any(
        not isinstance(resource, str) for resource in data["busy"]
    ):
        raise ValueError("invalid observation busy resources")
    clock = data["clock"]
    if not isinstance(clock, Mapping) or any(
        not isinstance(clock.get(key), str) for key in ("date", "time", "day")
    ):
        raise ValueError("invalid observation clock: date, time and day must be strings")
    view = data["view"]
    if not view.startswith(_VIEW_PREFIX):
        raise ValueError(f"the wire carried a view path of unknown shape: {view!r}")
    position = data["position"]
    if not isinstance(position, list) or len(position) != 2:
        raise ValueError(f"the wire carried a position of unknown shape: {position!r}")
    x, y = position
    if any(type(n) not in (int, float) or not math.isfinite(n) for n in position):
        raise ValueError("invalid observation coordinates")
    return WorldState(
        at=datetime.fromisoformat(f"{clock['date']}T{clock['time']}"),
        running=tuple(data["running"]),
        room=data["room"],
        position=(x, y),
        held=MappingProxyType(dict(held)),
        busy=tuple(data["busy"]),
        view_key=view.removeprefix(_VIEW_PREFIX),
    )


def error_detail(response: httpx.Response) -> str:
    """The sentence serve answers an error status with, or a ValueError."""
    body = response.json()
    if not isinstance(body, dict) or not isinstance(body.get("detail"), str):
        raise ValueError(
            f"invalid {response.status_code} answer: expected an object with string detail"
        )
    return body["detail"]


def issued_command_id(response: httpx.Response) -> str:
    """`POST /issue`'s answer: the started command's ID, or why it did not start."""
    if response.status_code in (400, 409):
        error = CommandRefused if response.status_code == 409 else CommandInvalid
        raise error(error_detail(response))
    command_id = response.raise_for_status().json()["command_id"]
    if not isinstance(command_id, str) or _COMMAND_ID.fullmatch(command_id) is None:
        raise ValueError("invalid command ID on wire")
    return command_id


def view_path(key: str, *, faces: bool = False) -> str:
    # Quoted so a key that was never a key (a slash, a query) reaches the
    # server literally and fails as a 404 there, not as a wrong route here.
    return f"{_VIEW_PREFIX}{quote(key, safe='')}" + ("/faces" if faces else "")


def _view_answer(response: httpx.Response) -> httpx.Response:
    if response.status_code == 404:
        raise ViewNotFound(error_detail(response))
    if response.status_code == 503:
        raise NoRenderer(error_detail(response))
    return response.raise_for_status()


#: The image media types serve answers a view with, and the file suffix of each.
_IMAGE_SUFFIXES = {"image/png": "png", "image/jpeg": "jpg", "image/webp": "webp"}


def view_image(response: httpx.Response) -> tuple[bytes, str]:
    """`GET /view/<key>`'s answer: the frame's bytes and its file suffix."""
    media_type = _view_answer(response).headers["content-type"].split(";", 1)[0].strip()
    if media_type not in _IMAGE_SUFFIXES:
        raise ValueError(f"unsupported image media type: {media_type}")
    return response.content, _IMAGE_SUFFIXES[media_type]


def view_faces(response: httpx.Response) -> list:
    """`GET /view/<key>/faces`'s answer, unparsed: `faces.parse_faces` reads it."""
    return _view_answer(response).json()["faces"]


def history_scenes(response: httpx.Response) -> list[dict[str, Any]]:
    """`GET /history`'s answer: every scene before the running episode, oldest first."""
    if response.status_code == 409:
        raise NoHistory(error_detail(response))
    return parse_history(response.raise_for_status().json())
