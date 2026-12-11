"""What one step sends.

Pure and stateless: the same lines make the same messages every time. The system
message is render's to write, because the prompt is part of what one step sends
and not part of what happened.

The image budget is the one judgement here. A transcript keeps every frame it was
given; a step sends the newest few, because the older ones cost tokens to say what
the newest already says. Nothing is lost because the journal has them all, and the
next step picks again.
"""

from __future__ import annotations

from ..contracts import Render
from ..record import Image, Message, Messages, Parts, Text, ToolDecl, Transcript

#: What the default prompt says, and it names no tool. Which tool is the one that
#: is heard is the world's to say, in that tool's description, which the model
#: reads beside these messages. A deployment with something to add about the world
#: itself supplies public environment context when binding this renderer.
SYSTEM = (
    "Think in a line or two, then call tools; call none if there is nothing to do right now.\n"
    "Your text is a note to yourself: nobody in the world hears it. To be heard, call a tool.\n"
    "Below: the conversation so far, then the latest scene.\n"
    "$ENVIRONMENT_CONTEXT"
)
#: What stands in for an image this step is not sending.
OMITTED = "[image omitted]"


def default_render(
    image_budget: int = 1,
    system: str = SYSTEM,
    *,
    environment_context: str,
    join_user_lines: bool = True,
) -> Render:
    """A `Render` that keeps the newest `image_budget` images and every word.

    `join_user_lines=False` sends each line as its own message, for a model
    trained on one user turn per event.
    """

    if not isinstance(environment_context, str) or not environment_context.strip():
        raise ValueError("environment context must be a nonblank string")
    if "$ENVIRONMENT_CONTEXT" not in system:
        raise ValueError("system prompt requires $ENVIRONMENT_CONTEXT")
    system = system.replace("$ENVIRONMENT_CONTEXT", environment_context)

    def render(transcript: Transcript, tools: tuple[ToolDecl, ...]) -> Messages:
        keeping = _newest_images(transcript, image_budget)
        messages: list[Message] = [Message(role="system", parts=(Text(system),))]
        for i, line in enumerate(transcript):
            parts = _budgeted(line.parts, i, keeping)
            if join_user_lines and messages[-1].role == "user" == line.role:
                # Consecutive user lines are one message: a scene and the words
                # that arrived in it are one thing to read.
                messages[-1] = Message(role="user", parts=(*messages[-1].parts, *parts))
                continue
            messages.append(
                Message(
                    role=line.role,
                    parts=parts,
                    calls=line.calls,
                    call_id=line.call_id,
                    ok=line.ok,
                    reasoning=line.reasoning,
                )
            )
        return tuple(messages)

    return render


def _newest_images(transcript: Transcript, budget: int) -> set[tuple[int, int]]:
    """Which image parts this step sends, as (line, part), newest up to the budget."""
    keeping: set[tuple[int, int]] = set()
    for i in reversed(range(len(transcript))):
        for j in reversed(range(len(transcript[i].parts))):
            if isinstance(transcript[i].parts[j], Image):
                if len(keeping) >= budget:
                    return keeping
                keeping.add((i, j))
    return keeping


def _budgeted(parts: Parts, i: int, keeping: set[tuple[int, int]]) -> Parts:
    """Every word, and only the images the budget kept. Text is never dropped."""
    return tuple(
        part if not isinstance(part, Image) or (i, j) in keeping else Text(OMITTED)
        for j, part in enumerate(parts)
    )
