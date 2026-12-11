"""Private child entrypoint for owned synchronous operations."""

import contextlib
import importlib
import json
import signal
import sys
import traceback


def terminate(signum, frame):
    raise SystemExit(128 + signum)


def failure(error: Exception) -> dict:
    """The class and frame locations only: exception text may carry request data."""
    return {
        "error": type(error).__name__,
        "frames": [
            f"{frame.f_globals['__name__']}:{frame.f_code.co_name}:{line}"
            for frame, line in traceback.walk_tb(error.__traceback__)
        ],
    }


def main():
    signal.signal(signal.SIGTERM, terminate)
    module, name = sys.argv[1].split(":")
    try:
        with contextlib.redirect_stdout(sys.stderr):
            operation = getattr(importlib.import_module(module), name)
            value = operation(json.load(sys.stdin))
        result = {"value": value}
    except Exception as error:
        result = failure(error)
    sys.stdout.write(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
