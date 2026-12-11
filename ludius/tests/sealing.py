"""Bundles for tests, sealed through `Evaluator.seal` as serve seals them."""

from ludius.scoring.bundle import SealedBundle
from ludius.scoring.runtime import Evaluator

#: An episode's `World.names` when it holds no things and no furnished spots.
NAMES = {"things": {}, "spots": {}}
TERMINATION = {
    "reason": "time_limit",
    "command_attempts": 0,
    "dialogue_exchanges": 0,
    "at": "2026-08-25T09:00:00",
    "limits": None,
}


def seal(
    evaluator: Evaluator, final_state: dict, records=(), *, episode="task", day="tue"
) -> SealedBundle:
    return evaluator.seal(
        final_state,
        list(records),
        episode=episode,
        day=day,
        termination=TERMINATION,
        names=NAMES,
    )
