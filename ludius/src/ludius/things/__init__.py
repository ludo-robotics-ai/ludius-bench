"""The things a robot can pick up: their kinds and sizes off the object bake's
indexes (`kinds.py`), the grips a hand takes them with (`grips.py`), the words
the matcher knows them by (`looks.py`), and the asset catalogue the bakes draw
them from (`catalogue.py`). Readers only; nothing here opens a blend."""

from ludius.things.kinds import INDEXES, ThingKind, load_thing_kinds, objects_dir

__all__ = ["INDEXES", "ThingKind", "load_thing_kinds", "objects_dir"]
