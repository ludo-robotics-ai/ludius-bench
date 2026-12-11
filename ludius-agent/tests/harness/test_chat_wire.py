"""The policy over SGLang chat completions, through a real HTTP boundary."""

import asyncio
import json
import queue
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from ludius_agent.harness.adapters.model import Model
from ludius_agent.harness.adapters.policy import ModelPolicy
from ludius_agent.harness.adapters.render import default_render
from ludius_agent.harness.record import Image, Line, Message, Text, ToolDecl

TOOLS = (ToolDecl("say", "Speak", {"type": "object", "properties": {"text": {"type": "string"}}}),)
#: An answer as SGLang's qwen3 reasoning and qwen3_coder tool parsers give it.
ANSWER = {
    "role": "assistant",
    "reasoning_content": "Two lines at once.\n",
    "content": "\n\n",
    "tool_calls": [
        {
            "id": "call_1",
            "type": "function",
            "function": {"name": "say", "arguments": '{"text": "Hi"}'},
        },
        {
            "id": "call_2",
            "type": "function",
            "function": {"name": "say", "arguments": '{"text": "Yo"}'},
        },
    ],
}


@pytest.fixture
def endpoint():
    requests = queue.Queue()
    replies = queue.Queue()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            requests.put(
                (self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            )
            body = json.dumps(
                {
                    "choices": [
                        {"message": replies.get(timeout=10), "finish_reason": "tool_calls"}
                    ],
                    "usage": {"prompt_tokens": 40, "completion_tokens": 5},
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
        provider="chat_completions",
        name="served",
        context=1000,
        max_tokens=73,
        reasoning_effort="low",
        parallel_tool_calls=True,
        tool_choice="auto",
        api_key="unchecked",
        base_url=base_url,
    )
    return Model(**(values | changes))


async def received(requests):
    async with asyncio.timeout(8):
        while requests.empty():
            await asyncio.sleep(0.01)
    return requests.get_nowait()


async def test_a_turn_replays_its_thinking_and_calls_as_one_message_and_results_as_strings(
    endpoint, tmp_path
):
    url, requests, replies = endpoint
    policy = ModelPolicy(tmp_path, model(url))
    (tmp_path / "frame.jpg").write_bytes(b"panorama")
    scene = (Text('{"room": "kitchen"}'), Text("panorama:"))
    replies.put(ANSWER)
    first = await policy.decide(
        (Message("system", (Text("Be a robot."),)), Message("user", (*scene, Text("Hey")))), TOOLS
    )
    assert [(c.id, dict(c.args)) for c in first.calls] == [
        ("call_1", {"text": "Hi"}),
        ("call_2", {"text": "Yo"}),
    ]
    assert first.usage.input == 40
    path, body = await received(requests)
    assert path == "/v1/chat/completions"
    assert body["chat_template_kwargs"] == {"enable_thinking": True, "preserve_thinking": True}
    assert body["tools"][0]["function"]["strict"] is False
    assert (body["parallel_tool_calls"], body["tool_choice"], body["max_tokens"]) == (
        True,
        "auto",
        73,
    )

    replies.put({"role": "assistant", "reasoning_content": "Done.", "content": "\n\n"})
    await policy.decide(
        (
            Message("system", (Text("Be a robot."),)),
            Message("user", (*scene, Text("Hey"))),
            Message("assistant", (), calls=first.calls, reasoning=first.reasoning),
            Message("tool", (*scene, Text("started c1")), call_id="call_1"),
            Message("tool", (*scene, Text("voice busy")), call_id="call_2", ok=False),
            Message("user", (*scene, Image("frame.jpg"), Text("c1 (say): succeeded"))),
        ),
        TOOLS,
    )
    _, body = await received(requests)
    system, user, assistant, *results, event = body["messages"]
    assert system == {"role": "system", "content": "Be a robot."}
    assert user["content"] == [{"type": "text", "text": p.text} for p in (*scene, Text("Hey"))]
    assert assistant == {
        "role": "assistant",
        "content": "\n\n",
        "tool_calls": [{**c, "function": dict(c["function"])} for c in ANSWER["tool_calls"]],
        "reasoning_content": "Two lines at once.\n",
    }
    assert results == [
        {
            "role": "tool",
            "tool_call_id": "call_1",
            "content": '{"room": "kitchen"}\npanorama:\nstarted c1',
        },
        {
            "role": "tool",
            "tool_call_id": "call_2",
            "content": 'Error: {"room": "kitchen"}\npanorama:\nvoice busy',
        },
    ]
    assert event["content"][2]["image_url"]["url"].startswith("data:image/jpeg;base64,")


def test_each_user_line_can_be_its_own_message():
    lines = (Line("user", (Text("session model: served"),), 0), Line("user", (Text("Hey"),), 1))
    joined = default_render(environment_context="Here.")(lines, ())
    apart = default_render(environment_context="Here.", join_user_lines=False)(lines, ())
    assert [len(m.parts) for m in joined[1:]] == [2]
    assert [m.parts for m in apart[1:]] == [line.parts for line in lines]
