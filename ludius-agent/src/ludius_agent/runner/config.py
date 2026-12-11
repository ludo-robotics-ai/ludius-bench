"""Fresh evaluation inputs, validated before starting the benchmark."""

import math
import re
import tomllib
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from urllib.parse import urlsplit

from ludius_agent.binding import Model
from ludius_agent.context import PLAIN_IMAGE_BUDGET, PLAIN_SYSTEM, SYSTEM
from ludius_agent.environment.toolset import Loaded, Toolset, load

# Who plays the people unless a run names another: ludius's `chat.GLM`.
# ludius's serve checks a named model against the ones it can shape.
HUMAN_MODEL = "z-ai/glm-5.3-flash"

#: The benchmark's checkout when a run names none, relative to the working directory.
LUDIUS_ROOT = Path("../ludius")

#: A scenario's or an episode's name, which each become a directory name.
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")


def timestamp(value: str) -> datetime:
    if not isinstance(value, str) or not re.fullmatch(
        r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?", value
    ):
        raise ValueError("a served time is a local ISO timestamp: YYYY-MM-DDTHH:MM:SS")
    return datetime.fromisoformat(value)


def require_ludius_root(ludius_root: Path = LUDIUS_ROOT) -> Path:
    """The benchmark's checkout, validated: a path pin, not a guess."""
    ludius_root = ludius_root.resolve()
    pyproject = ludius_root / "pyproject.toml"
    if not pyproject.is_file():
        raise RuntimeError(f"no ludius checkout at {ludius_root}; did the benchmark move?")
    name = tomllib.loads(pyproject.read_text()).get("project", {}).get("name")
    if name != "ludius":
        raise RuntimeError(f"{pyproject} names {name!r}, not the benchmark")
    return ludius_root


@dataclass(frozen=True)
class RunConfig:
    run: Path
    scenario: str
    actor: Model
    aux: Model
    ludius_root: Path = LUDIUS_ROOT
    #: Week entries to run, in the week's own order; empty runs the whole week.
    episodes: tuple[str, ...] = ()
    same_instant_limit: int = 64
    total_policy_limit: int = 300
    http_timeout: float = 600
    ready_timeout: float = 600
    no_renderer: bool = False
    face_boxes: bool = True
    #: The model that writes the robot's memory of the earlier scenes before each
    #: episode (`ludius_agent.memory`); None runs without memory and its tool.
    memory: Model | None = None
    #: Where the store after each past is kept, so a later episode writes on from it;
    #: None keeps it in the run (`<run>/memory`). A rerun names its first run's.
    memory_cache: Path | None = None
    #: The harness's three parts, each switched off on its own for the ablation.
    #: The week's earlier scenes whole in the system message, in place of memory.
    history_in_prompt: bool = False
    #: How commands become the model's tools, loaded once by `environment.toolset.load`
    #: from `default`, `served` (the benchmark's commands as it serves them) or a
    #: toolset file; every episode's `replace` carries the same object.
    tools: Loaded = field(default_factory=lambda: load("default"))
    #: A one-sentence system message, the newest 30 frames as JPEG, no compaction, no face boxes.
    plain_context: bool = False
    render_width: int = 1920
    #: The model serve has play the people (`serve --human-model`): their
    #: reactions, the lines they compose and the checks on those lines.
    human_model: str = HUMAN_MODEL
    #: A serve already running, as in a container beside this one, instead of
    #: one this process starts from `ludius_root`. It runs one episode.
    serve_url: str | None = None

    def __post_init__(self):
        if not NAME.fullmatch(self.scenario):
            raise ValueError("scenario must be a declared scenario name")
        for value in (self.same_instant_limit, self.total_policy_limit):
            if type(value) is not int or value <= 0:
                raise ValueError("call limits must be positive integers")
        for value in (self.http_timeout, self.ready_timeout):
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError("timeouts must be finite and positive")
        if self.memory is not None and not isinstance(self.memory, Model):
            raise TypeError("memory is the model that writes memory, or None")
        for model in (self.actor, self.aux, self.memory):
            if model is not None and urlsplit(model.base_url).port == 0:
                raise ValueError("model endpoint port must be positive")
        if self.actor.tool_choice != "auto" or not self.actor.parallel_tool_calls:
            raise ValueError("actor requires auto tool choice and parallel calls")
        if len(set(self.episodes)) != len(self.episodes):
            raise ValueError("an episode is run once per run")
        if type(self.render_width) is not int or self.render_width <= 0 or self.render_width % 2:
            raise ValueError("render_width must be a positive even integer")
        if not isinstance(self.human_model, str) or not self.human_model.strip():
            raise ValueError("human_model names the model that plays the people")
        switches = (
            "no_renderer",
            "face_boxes",
            "history_in_prompt",
            "plain_context",
        )
        if any(type(getattr(self, name)) is not bool for name in switches):
            raise ValueError(f"{', '.join(switches)} must be boolean")
        if self.history_in_prompt and self.memory is not None:
            raise ValueError("history_in_prompt replaces memory; run it with memory None")
        if self.memory is not None and self.memory.tool_choice != "none":
            raise ValueError("the memory model writes memory; it calls no tool")
        if self.serve_url is not None:
            if urlsplit(self.serve_url).scheme not in ("http", "https"):
                raise ValueError("serve_url is an http or https URL")
            # The people's model is a flag of the serve, set where it starts.
            if self.human_model != HUMAN_MODEL:
                raise ValueError("an attached serve plays the people with its own --human-model")
        if not isinstance(self.tools, Loaded):
            raise TypeError("tools is an environment.toolset.load result")
        object.__setattr__(self, "ludius_root", Path(self.ludius_root).resolve())
        object.__setattr__(self, "run", Path(self.run).absolute())
        if self.memory_cache is not None:
            object.__setattr__(self, "memory_cache", Path(self.memory_cache).absolute())

    @property
    def toolset(self) -> Toolset:
        return self.tools.toolset

    @property
    def toolset_provenance(self) -> dict[str, str]:
        return self.tools.provenance

    @property
    def system(self) -> str:
        return PLAIN_SYSTEM if self.plain_context else SYSTEM

    @property
    def image_budget(self) -> int:
        """How many of the newest frames the model reads."""
        return PLAIN_IMAGE_BUDGET if self.plain_context else 1

    @property
    def draws_face_boxes(self) -> bool:
        return self.face_boxes and not self.plain_context

    @property
    def jpeg_views(self) -> bool:
        return self.plain_context

    def preflight(self):
        """Checks a run that starts serve from `ludius_root` makes before its first boot."""
        if self.run.exists() or self.run.is_symlink():
            raise FileExistsError("run directory must be fresh")
        require_ludius_root(self.ludius_root)
        # serve resolves a scenario only as `scenarios/<name>/`.
        if not (self.ludius_root / "scenarios" / self.scenario / "scenario.yaml").is_file():
            raise ValueError("scenario does not exist in the declared Ludius checkout")
