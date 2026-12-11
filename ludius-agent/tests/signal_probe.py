"""Bounded subprocess receipt for real SIGINT across the CLI-owned lifetime."""

import asyncio
import json
import os
import signal
import sys
from pathlib import Path

from ludius_agent.runner import cli
from ludius_agent.runner import evaluation as e

root = Path(sys.argv[1])
phase = sys.argv[2]
state = {"cleanup_started": False, "cleanup_finished": False, "stopped": False}
original = signal.getsignal(signal.SIGINT)
os.environ["OPENAI_API_KEY"] = "test-signal-key"
os.environ["LUDIUS_LLM_BASE_URL"] = "http://127.0.0.1:9/v1"
os.environ["LUDIUS_LLM_API_KEY"] = "test-signal-key"


class Served:
    def require_alive(self):
        pass

    def client(self):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def identity(self):
        return {
            "ends_at": "2026-08-24T10:00:00",
            "episodes": [{"day": "Monday", "episode": "only"}],
        }

    def history(self):
        return []

    def stop(self):
        if phase in {"stop", "boot"}:
            os.kill(os.getpid(), signal.SIGINT)
            os.kill(os.getpid(), signal.SIGINT)
        state["stopped"] = True


def launch(scenario, path, **kwargs):
    assert path.is_dir()
    return Served()


async def owned(*args):
    if phase == "stop":
        state["cleanup_started"] = state["cleanup_finished"] = True
        return
    loop = asyncio.get_running_loop()
    loop.call_later(0.02, os.kill, os.getpid(), signal.SIGINT)
    loop.call_later(0.07, os.kill, os.getpid(), signal.SIGINT)
    try:
        await asyncio.Event().wait()
    finally:
        state["cleanup_started"] = True
        await asyncio.sleep(0.2)
        state["cleanup_finished"] = True


def archive(*args):
    assert state["cleanup_finished"]


async def remember(scenes, *, model, cache, work):
    work.mkdir(parents=True)
    return {"memories": [], "identity": {}, "resumed_at": 0}


if phase == "boot":
    from ludius_agent.runner import launcher

    launcher.subprocess.Popen = lambda *args, **kwargs: object()

    def failed_boot(*args):
        raise ValueError("boot failed")

    def boot_stop(self):
        state["cleanup_started"] = True
        Served().stop()
        self._log.close()
        state["cleanup_finished"] = True

    launcher._wait_until_ready = failed_boot
    launcher.LaunchedServe.stop = boot_stop
else:
    e.launch = launch
e.list_episodes = lambda scenario, ludius_root, timeout: ("only",)
e._execute = owned
e.archive = archive
e.remember = remember
code = cli.main(
    [
        "--scenario",
        "emily-alone",
        "--run",
        str(root),
        "--actor-model",
        "test",
        "--actor-base-url",
        "http://127.0.0.1:8000/v1",
        "--no-renderer",
    ]
)
state["exit_code"] = code
state["handler_restored"] = signal.getsignal(signal.SIGINT) is original
state["week"] = json.loads((root / "status.json").read_text())
state["status"] = json.loads((root / "episodes/only/status.json").read_text())
print(json.dumps(state))
