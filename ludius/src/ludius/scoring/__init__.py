"""Read-only episode evaluation from committed JSON evidence."""

from ludius.episodes.evaluation import EvaluationSpec
from ludius.scoring.judges import DEFAULT_JUDGE_MODEL
from ludius.scoring.provider import OpenAIJudge
from ludius.scoring.runtime import Evaluator

__all__ = [
    "DEFAULT_JUDGE_MODEL",
    "EvaluationSpec",
    "Evaluator",
    "OpenAIJudge",
]
