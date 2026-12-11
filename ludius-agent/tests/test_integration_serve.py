"""The whole seam, live: boot a real serve process, drive a week, archive it.

Marked `integration`: it wants the ludius checkout prepared (the venv, the
assets, the installed week, as ludius's README describes), so the default run
and CI exclude it (`addopts`). Run it by hand on a prepared
machine:

    uv run --frozen --group dev python -m pytest -q -m integration
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from datetime import timedelta

import pytest

from ludius_agent.environment import CommandRefused, Trigger
from ludius_agent.environment.async_client import AsyncServeClient
from ludius_agent.runner import archive, launch, require_ludius_root

pytestmark = pytest.mark.integration


def test_concurrent_servers_keep_distinct_reserved_ports(tmp_path):
    def start(index):
        run = tmp_path / str(index)
        run.mkdir()
        return launch("emily-alone", run, ludius_root=require_ludius_root(), no_renderer=True)

    with ExitStack() as stack, ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(start, index) for index in range(3)]
        servers = [stack.enter_context(future.result()) for future in futures]
        assert len({server.base_url for server in servers}) == 3
        for server in servers:
            with server.client() as client:
                assert client.identity()["scenario"] == "emily-alone"


async def test_a_scripted_week_end_to_end(tmp_path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    with launch(
        "emily-alone", run_dir, ludius_root=require_ludius_root(), no_renderer=True
    ) as serve:
        client = AsyncServeClient(serve.base_url, timeout=600)
        try:
            started = (await client.observation()).at
            assert await client.event() is None
            assert await client.advance(until=started + timedelta(seconds=1)) is None
            assert await client.event() is None
            opening = await client.advance()
            assert isinstance(opening, Trigger)
            assert opening.trigger == "speech"
            assert opening.output["text"] == "Hi, I'm Emily. You must be the new robot."
            assert opening.time == started + timedelta(seconds=3.6)
            assert (await client.observation()).at == opening.time

            command_id = await client.issue("say", {"text": "Good morning. I am the robot."})
            assert (await client.observation()).running == (command_id,)

            # The voice refuses rather than queues: the world's rule, live.
            with pytest.raises(CommandRefused):
                await client.issue("say", {"text": "two at once"})

            steps = 0
            while await client.advance() is not None:
                steps += 1
                assert steps < 50, "the week never ran out"
            assert (await client.observation()).running == ()
        finally:
            await client.aclose()

        with serve.client() as record:
            kept = archive(record, run_dir)

    first = json.loads(kept.joinpath("run.jsonl").read_bytes().splitlines()[0])
    assert first["record"] == "run"
    assert first["identity"]["scenario"] == "emily-alone"
    assert json.loads(kept.joinpath("identity.json").read_text())["scenario"] == "emily-alone"
    # The server's own output stayed with the run — a dead boot's reason
    # would be here too.
    assert (run_dir / "serve.log").stat().st_size > 0
    assert (run_dir / "simulator/run.jsonl").is_file()


async def test_single_episode_retains_sealed_evaluation_in_run(tmp_path):
    with launch(
        "emily-alone",
        tmp_path,
        ludius_root=require_ludius_root(),
        episode="introduction",
        no_renderer=True,
    ) as serve:
        client = AsyncServeClient(serve.base_url, timeout=600)
        try:
            for _ in range(20):
                if await client.advance() is None:
                    break
            else:
                pytest.fail("single episode did not finish")
        finally:
            await client.aclose()
    files = list((tmp_path / "simulator/evaluation").glob("*.json"))
    assert len(files) == 1
    bundle = json.loads(files[0].read_text())
    assert bundle["episode"] == "introduction"
    assert (tmp_path / "simulator/run.jsonl").is_file()
