"""The policy over the Anthropic Messages transport, through a real HTTP boundary."""

import asyncio
import base64
import json
import queue
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from ludius_agent.harness.adapters.model import Model
from ludius_agent.harness.adapters.policy import ModelPolicy
from ludius_agent.harness.record import Image, Message, Text, ToolDecl

TOOLS = (ToolDecl("stop", "Stop a call", {"type": "object", "properties": {}}),)

THOUGHT = {"type": "thinking", "thinking": "Free the voice.", "signature": "sig"}
CALL = {"type": "tool_use", "id": "toolu_1", "name": "stop", "input": {"id": "c3"}}


@pytest.fixture
def endpoint():
    requests = queue.Queue()
    replies = queue.Queue()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            requests.put(
                (
                    self.path,
                    dict(self.headers),
                    json.loads(self.rfile.read(int(self.headers["Content-Length"]))),
                )
            )
            content = replies.get(timeout=10)
            body = json.dumps(
                {
                    "id": "msg_1",
                    "type": "message",
                    "role": "assistant",
                    "content": content,
                    "stop_reason": "tool_use" if content else "end_turn",
                    "usage": {"input_tokens": 40, "output_tokens": 5, "cache_read_input_tokens": 7},
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}/v1", requests, replies
    server.shutdown()
    server.server_close()
    thread.join()


def model(base_url, **changes):
    values = dict(
        provider="anthropic",
        name="claude-test",
        context=1000,
        max_tokens=73,
        reasoning_effort="none",
        parallel_tool_calls=True,
        tool_choice="auto",
        api_key="test-secret",
        base_url=base_url,
    )
    return Model(**(values | changes))


async def received(requests):
    async with asyncio.timeout(8):
        while requests.empty():
            await asyncio.sleep(0.01)
    return requests.get_nowait()


async def test_a_tool_result_carries_its_scene_and_the_turn_comes_back_whole(endpoint, tmp_path):
    url, requests, replies = endpoint
    policy = ModelPolicy(tmp_path, model(url))
    image = b"panorama-bytes"
    (tmp_path / "frame.jpg").write_bytes(image)
    replies.put([THOUGHT, CALL])
    first = await policy.decide(
        (Message("system", (Text("Be a robot."),)), Message("user", (Text("Stop c3"),))), TOOLS
    )
    assert [(c.id, c.tool, dict(c.args)) for c in first.calls] == [
        ("toolu_1", "stop", {"id": "c3"})
    ]
    assert (first.usage.input, first.usage.cached) == (40, 7)
    path, headers, body = await received(requests)
    assert path == "/v1/messages"
    assert headers["x-api-key"] == "test-secret"
    assert body["system"] == "Be a robot."
    assert body["max_tokens"] == 73
    assert body["tool_choice"] == {"type": "auto", "disable_parallel_tool_use": False}
    assert "output_config" not in body and "thinking" not in body

    replies.put([])
    second = await policy.decide(
        (
            Message("system", (Text("Be a robot."),)),
            Message("user", (Text("Stop c3"),)),
            Message("assistant", (), calls=first.calls, reasoning=first.reasoning),
            Message(
                "tool",
                (Text("panorama:"), Image("frame.jpg"), Text("Stopped c3.")),
                call_id="toolu_1",
            ),
        ),
        TOOLS,
    )
    assert (second.calls, second.text) == ((), "")
    _, _, body = await received(requests)
    assert body["messages"][1] == {"role": "assistant", "content": [THOUGHT, CALL]}
    assert body["messages"][2] == {
        "role": "user",
        "content": [
            {
                "type": "tool_result",
                "tool_use_id": "toolu_1",
                "content": [
                    {"type": "text", "text": "panorama:"},
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/jpeg",
                            "data": base64.b64encode(image).decode(),
                        },
                    },
                    {"type": "text", "text": "Stopped c3."},
                ],
            }
        ],
    }


async def test_an_effort_is_output_config_and_one_call_a_turn_is_asked_for(endpoint, tmp_path):
    url, requests, replies = endpoint
    policy = ModelPolicy(tmp_path, model(url, reasoning_effort="low", parallel_tool_calls=False))
    replies.put([CALL])
    await policy.decide((Message("user", (Text("Stop c3"),)),), TOOLS)
    _, _, body = await received(requests)
    assert body["output_config"] == {"effort": "low"}
    assert body["tool_choice"] == {"type": "auto", "disable_parallel_tool_use": True}


def test_unknown_transports_are_refused():
    with pytest.raises(ValueError, match="registered transports"):
        model("https://api.anthropic.com/v1", provider="gemini")
