"""A controlled Responses endpoint for tests that drive the real policy over HTTP."""

import asyncio
import json
import queue
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from ludius_agent.binding import Model


@pytest.fixture
def endpoint():
    requests = queue.Queue()
    replies = queue.Queue()
    disconnected = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.put(request)
            status, output = replies.get(timeout=10)
            if status == "slow":
                self.connection.settimeout(10)
                if self.connection.recv(1) == b"":
                    disconnected.set()
                return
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
    yield f"http://127.0.0.1:{server.server_port}/v1", requests, replies, disconnected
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
