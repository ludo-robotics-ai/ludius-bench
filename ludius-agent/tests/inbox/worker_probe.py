"""Subprocess fixtures exercising cleanup and side effects without a provider fake."""

import os
import signal
import time
from pathlib import Path


def operation(payload):
    directory = Path(payload["directory"])
    (directory / "pid").write_text(str(os.getpid()))
    if payload.get("ignore_term"):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    try:
        if "error" in payload:
            raise ValueError(payload["error"])
        time.sleep(payload["delay"])
        (directory / "late_result").write_text("done")
        return {"done": True}
    finally:
        (directory / "closed").write_text("closed")
