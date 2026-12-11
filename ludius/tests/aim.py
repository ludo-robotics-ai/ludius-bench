"""Aiming the resolver at a temporary scenarios root.

Not a test file (no `test_` prefix): two test modules point `build()` at
temporary trees, and the aim lives once. The roots live in `ludius.component`
and the resolver reads it from that module at call time, so one patch is the
whole aim.
"""

from __future__ import annotations

import importlib

from ludius import component

build_module = importlib.import_module("ludius.capabilities.build")


def point_at(monkeypatch, root) -> None:
    monkeypatch.setattr(component, "SCENARIOS", root)
