"""What an episode is made of, how it is placed, and how a scene comes from it."""

from ludius.episodes.calendar import CalendarError, check
from ludius.episodes.compose import compose
from ludius.episodes.model import Episode
from ludius.episodes.setup import SetupError

__all__ = ["CalendarError", "Episode", "SetupError", "check", "compose"]
