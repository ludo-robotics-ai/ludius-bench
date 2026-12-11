"""Serve's routes as an in-memory double: the one every test of this package drives.

Not a test file (no `test_` prefix), and not a mock of our clients either: a
second implementation of the serve routes (paths, JSON shapes, status codes,
error bodies), so the suite pins the contract rather than our own calls. When
ludius's `serve/` changes shape, this file is the one to change, and that
diff is the contract drift made visible.

The world behind the routes is scripted, not simulated. `World` admits
commands by the resources they hold, lets `stop` free its target at once, and
hands out `events` in order; `ClockWorld` (`environment_connection/clock_world.py`)
adds a clock that `/advance` moves no further than its bound.
"""

import io
import json
from copy import deepcopy
from datetime import datetime

import httpx
from PIL import Image

from ludius_agent.environment.robot_tools import GESTURES, ROOM_ACTIONS

NDJSON = "application/x-ndjson"


def png(color="white"):
    output = io.BytesIO()
    Image.new("RGB", (96, 64), color).save(output, format="PNG")
    return output.getvalue()


def speech(text="Hello", speaker="emily"):
    return {"text": text, "speaker": speaker}


def schemas():
    sentence = {"type": "string"}
    hand = {
        "anyOf": [{"enum": ["right", "left"], "type": "string"}, {"type": "null"}],
        "default": None,
    }
    result = {}
    for name in (
        "say",
        "search",
        "moveto",
        "turnto",
        "pickup",
        "place",
        "put_inside",
        "handover",
        "receive",
        "stop",
    ):
        key = "text" if name == "say" else "command_id" if name == "stop" else "target"
        props = {key: dict(sentence)}
        if name in ("place", "put_inside"):
            props["hand"] = hand
        if name in ("handover", "receive"):
            props["hand"] = {
                "anyOf": [
                    {"enum": ["right", "left", "both"], "type": "string"},
                    {"type": "null"},
                ],
                "default": None,
            }
        if name == "handover":
            props["point"] = {
                "anyOf": [
                    {
                        "enum": [
                            "sharptip_toward_receiver",
                            "sharptip_toward_self",
                            "sharptip_up",
                            "sharptip_down",
                        ],
                        "type": "string",
                    },
                    {"type": "null"},
                ],
                "default": None,
            }
        if name == "receive":
            props["object"] = {
                "anyOf": [
                    {"type": "string", "minLength": 1, "pattern": r"\S"},
                    {"type": "null"},
                ],
                "default": None,
            }
        if name == "stop":
            props[key]["pattern"] = r"^c\d+$"
        if name != "stop":
            props[key].update(minLength=1, pattern=r"\S")
        result[name] = {
            "type": "object",
            "additionalProperties": False,
            "properties": props,
            "required": [key],
        }
        if name == "search":
            result[name]["properties"] = {
                selector: {"type": "string", "minLength": 1, "pattern": r"\S"}
                for selector in ("object", "room")
            }
            result[name]["required"] = ["object", "room"]
        if name in ("moveto", "turnto"):
            result[name]["properties"] = {
                selector: {
                    "anyOf": [
                        {"type": "string", "minLength": 1, "pattern": r"\S"},
                        {"type": "null"},
                    ],
                    "default": None,
                }
                for selector in (
                    ("object", "person", "room") if name == "moveto" else ("object", "person")
                )
            }
            del result[name]["required"]
    for name in (*GESTURES, "knock"):
        result[name] = {"type": "object", "additionalProperties": False, "properties": {}}
    for name in ROOM_ACTIONS:
        result[name] = {
            "type": "object",
            "additionalProperties": False,
            "properties": {"room": {"type": "string", "minLength": 1, "pattern": r"\S"}},
            "required": ["room"],
        }
    return result


def rooms(*names, curtains=(), televisions=(), norms=None):
    return {
        "rooms": [
            {"name": name, "curtains": name in curtains, "television": name in televisions}
            for name in names
        ],
        "household_norms": norms or {},
    }


class World:
    """One served run. Tests set its fields to script what serve answers."""

    def __init__(self):
        self.state = {
            "clock": {"date": "2026-08-24", "time": "08:00:00", "day": "Monday"},
            "room": "living-room",
            "position": [1.0, 2.0],
            "held": {"left": False, "right": False},
            "busy": [],
            "running": [],
            "view": "/view/first",
        }
        self.identity = {"scenario": "scripted"}
        #: The run's record as `/log` answers it, one JSON line each.
        self.log_lines = [{"record": "run"}]
        self.metadata = rooms(
            "bedroom-1",
            "kitchen",
            "living-room",
            curtains=("bedroom-1", "living-room"),
            televisions=("living-room",),
        )
        self.schema = schemas()
        self.calls = []
        #: command name -> the refusal detail /issue answers with a 409.
        self.refusals = {}
        #: False serves a run built without a renderer: views answer 503.
        self.renderer = True
        #: view keys an observation has handed out; any other answers 404.
        self.handed_out = set()
        self.running = {}
        self.stopping = set()
        self.counter = 0
        self.paths = []
        self.events = []
        self.image = png()
        self.faces = []
        self.opening = {
            "kind": "trigger",
            "event_id": "e1",
            "time": self.now,
            "trigger": "speech",
            "output": speech("Hello"),
        }

    @property
    def now(self):
        return self.state["clock"]["date"] + "T" + self.state["clock"]["time"]

    def complete(self, cid, output="success"):
        name = self.running[cid]
        return {
            "kind": "command_result",
            "event_id": f"e{len(self.calls) + 2}-{cid}",
            "time": self.now,
            "command_id": cid,
            "command": name,
            "output": output,
        }

    def handle(self, request):
        path = request.url.path
        self.paths.append((request.method, path))
        if path == "/environment":
            return httpx.Response(200, json=self.metadata)
        if path == "/commands":
            return httpx.Response(200, json=self.schema)
        if path == "/identity":
            return httpx.Response(200, json=self.identity)
        if path == "/log":
            body = "".join(json.dumps(line) + "\n" for line in self.log_lines)
            return httpx.Response(200, content=body.encode(), headers={"content-type": NDJSON})
        if path == "/observation":
            self.handed_out.add(self.state["view"].removeprefix("/view/"))
            return httpx.Response(200, json=deepcopy(self.state))
        if path.startswith("/view/"):
            key = path.removeprefix("/view/").removesuffix("/faces")
            if key not in self.handed_out:
                return httpx.Response(
                    404, json={"detail": f"no observation has handed out {key!r}"}
                )
            if not self.renderer:
                return httpx.Response(503, json={"detail": "this run was built without a renderer"})
            if path.endswith("/faces"):
                return httpx.Response(200, json={"faces": self.faces})
            return httpx.Response(200, content=self.image, headers={"content-type": "image/png"})
        if path == "/event":
            return httpx.Response(200, json={"event": self.opening})
        if path == "/forfeit":
            return httpx.Response(200, json={"event": None})
        if path == "/issue":
            body = json.loads(request.content)
            name, args = body["command"], body["arguments"]
            self.calls.append((self.now, name, args))
            if name not in self.schema:
                return httpx.Response(400, json={"detail": f"no command {name!r}"})
            if name in self.refusals:
                return httpx.Response(409, json={"detail": self.refusals[name]})
            if name in self.running.values() and name != "stop":
                return httpx.Response(409, json={"detail": "resource held"})
            if name == "stop":
                target = args["command_id"]
                if (
                    target not in self.running
                    or target in self.stopping
                    or self.running[target] == "stop"
                ):
                    return httpx.Response(400, json={"detail": "target is not stoppable"})
                self.stopping.add(target)
            self.counter += 1
            cid = f"c{self.counter}"
            self.running[cid] = name
            self.state["running"] = list(self.running)
            if name == "stop":
                self.events += [self.complete(cid), self.complete(args["command_id"], "failed")]
            return httpx.Response(200, json={"command_id": cid})
        if path == "/advance":
            body = json.loads(request.content)
            event = self.events.pop(0) if self.events else None
            if event is not None and event["kind"] == "command_result":
                cid = event["command_id"]
                self.running.pop(cid)
                self.stopping.discard(cid)
                self.state["running"] = list(self.running)
            elif event is None and "until" in body:
                at = datetime.fromisoformat(body["until"])
                self.state["clock"].update(date=at.date().isoformat(), time=at.time().isoformat())
            # Unbounded and with nothing left, the week is over: a null event.
            return httpx.Response(200, json={"event": event})
        raise AssertionError(f"unexpected route: {path}")
