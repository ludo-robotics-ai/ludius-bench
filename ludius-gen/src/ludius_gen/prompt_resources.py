"""Maintained guides available to authoring requests."""

from pathlib import Path

# The guides are the generator's own knowledge and live beside its code; the
# package is not in the wheel, so there is no installed copy to look for.
GUIDE_ROOT = Path(__file__).resolve().parent / "knowledge"
AUTHORING_GUIDE = GUIDE_ROOT / "user-model-authoring.md"


def user_model_guide() -> str:
    return AUTHORING_GUIDE.read_text()


def evaluation_guide() -> str:
    return (GUIDE_ROOT / "evaluation-authoring.md").read_text()


def utterance_style() -> str:
    text = AUTHORING_GUIDE.read_text()
    start = text.index("## Natural utterance style\n")
    end = text.index("\n## ", start + 1)
    section = text[start:end].strip()
    return section
