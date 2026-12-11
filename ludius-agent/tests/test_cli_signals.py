"""Real process signals must not bypass the owned cleanup interval."""

import json
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize("phase", ["active", "stop", "boot"])
def test_repeated_real_sigint_joins_cleanup_and_restores_handler(tmp_path, phase):
    result = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).with_name("signal_probe.py")),
            str(tmp_path / "run"),
            phase,
        ],
        capture_output=True,
        text=True,
        timeout=15,
        check=True,
    )
    state = json.loads(result.stdout)
    assert state["cleanup_started"] and state["cleanup_finished"] and state["stopped"]
    assert state["exit_code"] == 130 and state["handler_restored"]
    assert state["status"]["state"] == "interrupted" and not state["status"]["complete"]
    assert state["week"] == {"state": "interrupted", "episodes": {"only": "interrupted"}}
