"""Errors in generated scene data that an LLM repair round can correct."""

from __future__ import annotations


class NormalizeError(RuntimeError):
    """One episode dict does not check out against the scene it describes."""
