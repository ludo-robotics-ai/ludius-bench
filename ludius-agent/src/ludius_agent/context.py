"""The harness's default Attend and Render, configured for ludius model context."""

import math

from ludius_agent.binding import Environment, Render, default_attend, default_render
from ludius_agent.environment.toolset import Toolset
from ludius_agent.memory import conversation

#: What the model is told about itself before the house. It names how acting and
#: perceiving work here and nothing a scenario wrote: no person or plan. The
#: house's rooms and the household's week-long rules arrive as the environment
#: context, from `/environment`.
SYSTEM = """\
You are Ludi, a household robot living with the people in this home. You help
them with everyday things and you behave the way a considerate member of the
household would.

Your body: legs, two hands and a voice. Each tool says which of these it uses.
Your hands are not hurt by heat or sharp edges: you can carry a hot pot or cup
and pick up broken glass.
A part that is busy cannot start something else until it is free; different
parts can work at the same time (you can talk while you walk).

How acting works
- Think in a line or two, then call tools. Call none if there is nothing to
  do right now; waiting is a valid choice.
- Your text is a note to yourself. Nobody hears it. To be heard, use `say`.
- Some tools answer at once; others run in the background instead: their
  result gives an ID (c1, c2, ...), and you are notified with that ID when
  it ends. Use `stop` with the ID to cut it short.

What you perceive
- Each update gives your room, whether each hand is holding something,
  which body parts are busy, which tools are still running, the time, and a
  360-degree picture taken from your head. The centre of the picture is
  straight ahead; the left and right edges are behind you.
- Faces that were recognized are named; when boxes are drawn, a colored box
  marks each. A person whose face is hidden or turned away is not named but
  may still be there.
- You hear a person only once they finish speaking, with their name.
- People hear you only in the room you are in, or a few steps away through an
  open door, and hear a sentence only if they are within earshot from its
  first word to its last. To tell someone in another room, reach them before
  you start speaking and stay until you finish.

$ENVIRONMENT_CONTEXT"""

#: The plain context's system message: who the robot is, then what the benchmark
#: supplies. Nothing on how acting or perceiving works here.
PLAIN_SYSTEM = """\
You are Ludi, a household robot living with the people in this home.

$ENVIRONMENT_CONTEXT"""

#: How many frames a plain context keeps. The gateway's limit on a request's
#: encoded images (`environment/faces.py`) holds 30 JPEG frames with room to spare.
PLAIN_IMAGE_BUDGET = 30

#: What a compaction folds the past into. Five headings, because a paragraph lets a model
#: choose its own order and drop something without it showing, and because one of the five is
#: a thing only this design has: an action started and not yet reported back.
COMPACTION_SYSTEM = (
    "You are a robot, writing down what happened earlier in a conversation that is\n"
    "getting long, so that you can carry on from these notes alone.\n"
    "Write these five headings, in this order, and nothing else. The words in\n"
    "brackets say what belongs under each heading; they are not part of it, and you\n"
    "do not copy them.\n"
    "\n"
    "## Asked for   (what the people here asked for, and any condition they set)\n"
    "## Done        (what you did, and how it turned out)\n"
    "## Waiting on  (what you started that has not reported back, by call id)\n"
    "## Known       (what you learned: a preference, where a thing is kept, a name)\n"
    "## Doing       (the one thing you are in the middle of, in a line)\n"
    "\n"
    "Under a heading with nothing to say, write: nothing.\n"
    "Keep names, places, quantities and call ids exactly as they appear.\n"
    "Invent nothing, and write no other words."
)


def attend_for(toolset: Toolset):
    """Default Attend, quiet after a successful start of the toolset's quiet tools."""
    return default_attend(quiet=tuple(sorted(toolset.quiet)))


class NoCompaction:
    """The compactor's seat, left empty: nothing is folded, and an episode that
    outgrows the model's context fails at the request that does not fit."""

    threshold = math.inf
    hard_limit = math.inf

    def cut(self, transcript, whole_transcript):
        raise RuntimeError("a plain context folds nothing")

    async def summarize(self, prefix, whole_transcript):
        raise RuntimeError("a plain context folds nothing")


def earlier_scenes(scenes: list[dict]) -> str:
    """The week's served history, whole, as it follows the environment context."""
    if not scenes:
        return ""
    return "\n\nEvery earlier scene in this home, oldest first:\n\n" + "\n\n".join(
        conversation(scene) for scene in scenes
    )


def render_for(
    environment: Environment, *, system: str = SYSTEM, image_budget: int = 1, past: str = ""
) -> Render:
    """Bind a fresh renderer to one successfully prepared environment.

    `system` and `image_budget` are a run's (`RunConfig`); `past` is
    `earlier_scenes` for a run that reads its history whole.
    """
    return default_render(
        image_budget=image_budget,
        system=system,
        environment_context=environment.environment_context + past,
    )


__all__ = [
    "COMPACTION_SYSTEM",
    "PLAIN_IMAGE_BUDGET",
    "PLAIN_SYSTEM",
    "SYSTEM",
    "NoCompaction",
    "attend_for",
    "earlier_scenes",
    "render_for",
]
