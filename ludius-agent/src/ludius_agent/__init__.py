"""Runs the ludius benchmark against swappable VLM models.

Two halves (AGENTS.md says who owns what): an environment that wraps the
benchmark's served surface into tools and an observation, and a runner that
drives a model through it and keeps the result.

The benchmark itself is ``ludius/``, a different package.
This package never imports it: the seam is the served HTTP surface, and
``tests/test_boundaries.py`` holds that as a test.
"""
