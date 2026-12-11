"""Real policy and Responses wire over a controlled external HTTP boundary."""

import asyncio
import base64
import json
import queue
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from ludius_agent.harness.adapters.compactor import ModelCompactor
from ludius_agent.harness.adapters.model import Model
from ludius_agent.harness.adapters.policy import ModelPolicy
from ludius_agent.harness.adapters.render import SYSTEM as DEFAULT_SYSTEM
from ludius_agent.harness.adapters.render import default_render
from ludius_agent.harness.journal import Journal
from ludius_agent.harness.record import Call, Image, Line, Message, Text, ToolDecl

RENDER = default_render(environment_context="Public test environment.")

NATIVE = [
    {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "opaque"},
    {
        "type": "message",
        "id": "msg_1",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": "Checking both.", "annotations": []}],
    },
    {
        "type": "function_call",
        "id": "fc_1",
        "call_id": "c1",
        "name": "lookup",
        "arguments": '{"key":"a"}',
    },
    {
        "type": "function_call",
        "id": "fc_2",
        "call_id": "c2",
        "name": "lookup",
        "arguments": '{"key":"b"}',
    },
]


@pytest.fixture
def endpoint():
    requests = queue.Queue()
    replies = queue.Queue()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.put(request)
            status, output = replies.get(timeout=10)
            body = json.dumps(
                {
                    "id": "resp_1",
                    "object": "response",
                    "created_at": 1,
                    "status": "completed",
                    "model": "test-model",
                    "output": output,
                    "usage": {
                        "input_tokens": 20,
                        "input_tokens_details": {"cached_tokens": 12},
                        "output_tokens": 3,
                        "total_tokens": 23,
                    },
                }
            ).encode()
            self.send_response(status)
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


def model(endpoint, **changes):
    values = dict(
        provider="openai_responses",
        name="test-model",
        context=1000,
        max_tokens=73,
        reasoning_effort="low",
        parallel_tool_calls=True,
        tool_choice="auto",
        api_key="test-secret",
        base_url=endpoint[0],
    )
    return Model(**(values | changes))


async def received(requests):
    async with asyncio.timeout(8):
        while requests.empty():
            await asyncio.sleep(0.01)
    return requests.get_nowait()


async def test_native_parallel_turn_replays_once_with_refusal_and_image(endpoint, tmp_path):
    endpoint[2].put((200, NATIVE))
    policy = ModelPolicy(tmp_path, model(endpoint))
    tools = (
        ToolDecl(
            "lookup", "Lookup a key", {"type": "object", "properties": {"key": {"type": "string"}}}
        ),
    )
    image = b"unaltered-image-bytes"
    (tmp_path / "frame.png").write_bytes(image)
    first = await policy.decide(
        (
            Message("system", (Text("Be precise."),)),
            Message("user", (Text("Check"), Image("frame.png"))),
        ),
        tools,
    )
    assert [(c.id, c.tool, dict(c.args)) for c in first.calls] == [
        ("c1", "lookup", {"key": "a"}),
        ("c2", "lookup", {"key": "b"}),
    ]
    assert first.text == "Checking both."
    assert (first.usage.input, first.usage.cached) == (20, 12)
    assert first.context_ratio == 0.02
    assert (
        next(block["responses_items"] for block in first.raw if "responses_items" in block)
        == NATIVE
    )
    from ludius_agent.harness.record import decision

    journal = Journal.create(tmp_path / "session.jsonl")
    try:
        stamped = journal.write(decision(first, input=(), output=first.raw))
    finally:
        journal.close()
    assert json.loads((tmp_path / stamped.payload["output"]).read_text()) == first.raw
    request = await received(endpoint[1])
    assert request["max_output_tokens"] == 73
    assert request["tool_choice"] == "auto"
    assert request["parallel_tool_calls"] is True
    assert request["reasoning"] == {"effort": "low"}
    assert (
        request["input"][0]["content"][1]["image_url"]
        == "data:image/png;base64," + base64.b64encode(image).decode()
    )
    endpoint[2].put((200, []))
    rest = await policy.decide(
        RENDER(
            (
                Message(
                    "assistant", (Text(first.text),), calls=first.calls, reasoning=first.reasoning
                ),
                Message("tool", (Text("one"),), call_id="c1"),
                Message("tool", (Text("denied"),), call_id="c2", ok=False),
            ),
            tools,
        ),
        tools,
    )
    assert rest.calls == ()
    assert rest.text == ""
    request = await received(endpoint[1])
    assert request["instructions"] == DEFAULT_SYSTEM.replace(
        "$ENVIRONMENT_CONTEXT", "Public test environment."
    )
    assert request["input"][:4] == NATIVE
    assert request["input"][4:] == [
        {
            "type": "function_call_output",
            "call_id": "c1",
            "output": [{"type": "input_text", "text": "one"}],
        },
        {
            "type": "function_call_output",
            "call_id": "c2",
            "output": [{"type": "input_text", "text": "Error: denied"}],
        },
    ]


async def test_provider_failure_is_not_retried(endpoint, tmp_path):
    endpoint[2].put((500, []))
    with pytest.raises(RuntimeError, match="InternalServerError"):
        await ModelPolicy(tmp_path, model(endpoint)).decide((), ())
    await received(endpoint[1])
    assert endpoint[1].empty()


@pytest.mark.parametrize(
    "changes",
    [
        {"context": 0},
        {"max_tokens": 0},
        {"max_tokens": 1000},
        {"name": ""},
        {"provider": "openai_compat"},
        {"operation_timeout": 0},
        {"operation_timeout": float("nan")},
        {"reasoning_effort": ""},
        {"tool_choice": "bogus"},
        {"parallel_tool_calls": "yes"},
    ],
)
def test_invalid_model_configuration_fails_before_work(endpoint, changes):
    with pytest.raises(ValueError):
        model(endpoint, **changes)


def test_resolved_configuration_has_no_secret(endpoint):
    configured = model(endpoint)
    assert configured.resolved_config["operation_timeout"] == 600
    assert configured.resolved_config["sdk_max_retries"] == 0
    assert "test-secret" not in json.dumps(configured.resolved_config)
    assert "test-secret" not in repr(configured)


async def test_compaction_is_nonempty_user_summary_and_keeps_call_groups(endpoint):
    compactor = ModelCompactor(model(endpoint), system="Summarize.")
    lines = (
        Line("user", (Text("Question"),), 1),
        Line("assistant", (), 2, calls=(Call("c", "lookup", {"key": "a"}),)),
        Line("tool", (Text("denied"),), 3, call_id="c", ok=False),
        Line("assistant", (Text("Done"),), 4),
    )
    assert compactor.cut(lines, lines) == 3
    endpoint[2].put(
        (
            200,
            [
                {
                    "type": "message",
                    "id": "msg",
                    "role": "assistant",
                    "content": [
                        {"type": "output_text", "text": "Remember this.", "annotations": []}
                    ],
                }
            ],
        )
    )
    summary = await compactor.summarize(lines[:3], lines)
    assert summary.role == "user"
    assert summary.source_seq == 1
    assert summary.parts == (Text("Earlier in this conversation:\nRemember this."),)
    request = await received(endpoint[1])
    words = request["input"][0]["content"][0]["text"]
    assert "assistant" in words and "lookup" in words and '"key": "a"' in words
    assert "call_id=c" in words and "ok=False" in words
    endpoint[2].put((200, []))
    with pytest.raises(ValueError, match="nothing"):
        await compactor.summarize(lines, lines)


@pytest.mark.parametrize(
    "limits",
    [
        {"threshold": -1},
        {"threshold": 0.9, "hard_limit": 0.7},
        {"hard_limit": 1.1},
        {"threshold": float("nan")},
    ],
)
def test_invalid_compaction_thresholds_fail(endpoint, limits):
    with pytest.raises(ValueError):
        ModelCompactor(model(endpoint), system="Summarize.", **limits)


async def test_unknown_image_suffix_fails_without_provider_request(endpoint, tmp_path):
    (tmp_path / "frame.unknown").write_bytes(b"image")
    with pytest.raises(RuntimeError, match="ValueError"):
        await ModelPolicy(tmp_path, model(endpoint)).decide(
            (Message("user", (Image("frame.unknown"),)),), ()
        )
    assert endpoint[1].empty()


async def test_opaque_tool_arguments_are_not_interpreted_as_image_paths(endpoint, tmp_path):
    endpoint[2].put((200, []))
    await ModelPolicy(tmp_path, model(endpoint)).decide(
        (
            Message(
                "assistant",
                (),
                calls=(Call("c", "lookup", {"type": "image_file", "path": "not-a-file"}),),
            ),
            Message("tool", (Text("ok"),), call_id="c"),
        ),
        (),
    )
    request = await received(endpoint[1])
    assert json.loads(request["input"][0]["arguments"]) == {
        "type": "image_file",
        "path": "not-a-file",
    }


@pytest.mark.parametrize(
    "changes",
    [
        {"reasoning_effort": "bogus"},
        {"context": True},
        {"operation_timeout": True},
        {"base_url": "https://user:secret@example.com/v1"},
        {"base_url": "https://example.com/v1?api_key=secret"},
    ],
)
def test_unsupported_configuration_cannot_reach_provenance(endpoint, changes):
    with pytest.raises(ValueError):
        model(endpoint, **changes)


async def test_unexpected_message_shape_fails(endpoint, tmp_path):
    policy = ModelPolicy(tmp_path, model(endpoint))
    with pytest.raises(ValueError, match="role"):
        await policy.decide((Message("invalid", ()),), ())
    with pytest.raises(ValueError, match="call ID"):
        await policy.decide((Message("tool", ()),), ())
    with pytest.raises(TypeError, match="history"):
        await policy.decide((Message("assistant", (), reasoning={"bad": True}),), ())
    assert endpoint[1].empty()


async def test_policy_translation_consumes_operation_deadline(endpoint, tmp_path, monkeypatch):
    import time

    from ludius_agent.harness.adapters import policy as adapter

    original = adapter._for_the_wire

    def slow_translation(*args):
        time.sleep(0.05)
        return original(*args)

    starts = []
    original_start = asyncio.create_subprocess_exec

    async def record_start(*args, **kwargs):
        process = await original_start(*args, **kwargs)
        starts.append(process.pid)
        return process

    monkeypatch.setattr(asyncio, "create_subprocess_exec", record_start)
    monkeypatch.setattr(adapter, "_for_the_wire", slow_translation)
    endpoint[2].put((200, []))
    with pytest.raises(TimeoutError):
        await ModelPolicy(tmp_path, model(endpoint, operation_timeout=0.02)).decide((), ())
    assert endpoint[1].empty()
    assert not starts


async def test_payload_construction_cannot_extend_model_deadline(endpoint, monkeypatch):
    from types import SimpleNamespace

    from ludius_agent.harness.adapters import model as adapter
    from ludius_agent.harness.adapters import owned

    clock = [1000.0]
    original_asdict = adapter.asdict
    original_start = asyncio.create_subprocess_exec
    starts = []

    def build_payload(value):
        result = original_asdict(value)
        if isinstance(value, Model):
            clock[0] += 6
        return result

    async def start(*args, **kwargs):
        process = await original_start(*args, **kwargs)
        starts.append(process.pid)
        return process

    controlled_time = SimpleNamespace(monotonic=lambda: clock[0])
    monkeypatch.setattr(owned, "time", controlled_time)
    monkeypatch.setattr(adapter, "asdict", build_payload)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", start)
    endpoint[2].put((200, []))
    with pytest.raises(TimeoutError):
        await adapter.ask(model(endpoint), messages=[], system="", deadline=1005.0)
    assert not starts
    assert endpoint[1].empty()


async def test_a_model_that_binds_reasoning_gets_its_history_without_it(endpoint, tmp_path):
    """Anthropic through OpenRouter refuses a conversation whose earlier turns moved.

    This loop moves them -- the image budget replaces all but the newest images
    with a marker -- so the reasoning item stays out of the next request and
    every other item still replays once.
    """
    endpoint[2].put((200, NATIVE))
    bound = model(endpoint, name="openrouter/anthropic/claude-fable-5.2")
    policy = ModelPolicy(tmp_path, bound)
    tools = (
        ToolDecl(
            "lookup", "Lookup a key", {"type": "object", "properties": {"key": {"type": "string"}}}
        ),
    )
    first = await policy.decide((Message("user", (Text("Check"),)),), tools)
    await received(endpoint[1])
    endpoint[2].put((200, []))
    await policy.decide(
        RENDER(
            (
                Message(
                    "assistant", (Text(first.text),), calls=first.calls, reasoning=first.reasoning
                ),
                Message("tool", (Text("one"),), call_id="c1"),
                Message("tool", (Text("two"),), call_id="c2"),
            ),
            tools,
        ),
        tools,
    )
    request = await received(endpoint[1])
    assert [item.get("type") for item in request["input"][:3]] == [
        "message",
        "function_call",
        "function_call",
    ]
    assert request["input"][:3] == [item for item in NATIVE if item["type"] != "reasoning"]
