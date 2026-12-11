"""What a scenario is made of, and reading one off disk."""

# Re-exported: week entries are written in this vocabulary, and a reader of
# the files needs its order without reaching past them for it.
from ludius.hours import WEEKDAYS
from ludius.scenarios.model import Catalogue, Scenario, ScenarioFile, WeekEntry
from ludius.scenarios.sidecars import AXES, GRADING, KEY, AxesFile, GradingFile, KeyFile

# Re-exported: an episode names its gestures and thing kinds from these closed
# sets, and a reviewer of the files reads them beside the episode.
from ludius.scene.vocabulary import GESTURES, ROBOT_GESTURES
from ludius.things.kinds import INDEXES, load_thing_kinds, objects_dir

__all__ = [
    "AXES",
    "GESTURES",
    "GRADING",
    "INDEXES",
    "KEY",
    "ROBOT_GESTURES",
    "WEEKDAYS",
    "AxesFile",
    "Catalogue",
    "GradingFile",
    "KeyFile",
    "Scenario",
    "ScenarioFile",
    "WeekEntry",
    "load_thing_kinds",
    "objects_dir",
]
