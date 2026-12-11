"""This package's single import boundary to the session kernel (`ludius_agent.harness`)."""

from ludius_agent.harness.adapters.attend import default_attend
from ludius_agent.harness.adapters.compactor import ModelCompactor
from ludius_agent.harness.adapters.model import PROVIDERS as BUILDERS
from ludius_agent.harness.adapters.model import Model, complete
from ludius_agent.harness.adapters.owned import run_owned
from ludius_agent.harness.adapters.policy import ModelPolicy
from ludius_agent.harness.adapters.render import default_render
from ludius_agent.harness.contracts import Compactor, Environment, Render
from ludius_agent.harness.inbox import Inbox
from ludius_agent.harness.journal import Journal
from ludius_agent.harness.record import (
    Call,
    Decision,
    Image,
    ImageBytes,
    Line,
    Message,
    Observation,
    Record,
    Result,
    Text,
    ToolDecl,
)
from ludius_agent.harness.runner import run
from ludius_agent.harness.session import Session
from ludius_agent.sources import source_hashes

#: The model transports a run can name; the harness registers them.
PROVIDERS = tuple(BUILDERS)

__all__ = [
    "PROVIDERS",
    "Call",
    "Compactor",
    "Decision",
    "Environment",
    "Image",
    "ImageBytes",
    "Inbox",
    "Journal",
    "Line",
    "Message",
    "Model",
    "ModelCompactor",
    "ModelPolicy",
    "Observation",
    "Record",
    "Render",
    "Result",
    "Session",
    "Text",
    "ToolDecl",
    "complete",
    "default_attend",
    "default_render",
    "run",
    "run_owned",
]


def kernel_hashes() -> dict[str, str]:
    """The session kernel's source hashes, read here because this module is the
    one that touches `ludius_agent.harness`."""
    return source_hashes("ludius_agent.harness")
