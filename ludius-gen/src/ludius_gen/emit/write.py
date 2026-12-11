"""Write the runtime documents to a scenario directory, and publish one only
after the caller's gates pass on it."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from ludius.episodes.model import Episode
from ludius.house.doors import Doors
from ludius.people.model import Person
from ludius.scenarios import GRADING, KEY, GradingFile, KeyFile
from ludius.scenarios.model import ScenarioFile

from ludius_gen.key.world import World
from ludius_gen.runtime.lower import LoweredScenario, lower_scenario
from ludius_gen.schema import EpisodeSpec


def write_lowered(out_dir: Path, content: LoweredScenario) -> Path:
    """Serialize prepared documents to a staging directory."""
    ScenarioFile.model_validate(content.scenario)
    for name, person in content.people.items():
        parsed = Person.model_validate(person)
        if parsed.name != name or Path(name).name != name:
            raise ValueError(f"invalid person document key: {name!r}")
    for name, episode in content.episodes.items():
        parsed = Episode.model_validate(episode)
        if parsed.id != name or Path(name).name != name:
            raise ValueError(f"invalid episode document key: {name!r}")
    for name in content.sidecars:
        if Path(name).name != name or not name.endswith(".json"):
            raise ValueError(f"invalid sidecar name: {name!r}")
    GradingFile.model_validate(content.sidecars[GRADING])
    KeyFile.model_validate(content.sidecars[KEY])
    out_dir = Path(out_dir)
    (out_dir / "episodes").mkdir(parents=True, exist_ok=True)
    (out_dir / "people").mkdir(parents=True, exist_ok=True)
    documents = {"scenario.yaml": content.scenario}
    documents.update({f"people/{k}.yaml": v for k, v in content.people.items()})
    documents.update({f"episodes/{k}.yaml": v for k, v in content.episodes.items()})
    for name, doc in documents.items():
        (out_dir / name).write_text(yaml.safe_dump(doc, sort_keys=False, allow_unicode=True))
    for name, doc in content.sidecars.items():
        (out_dir / name).write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n")
    return out_dir


def publish_scenario(
    out_dir: Path, content: LoweredScenario, *, validate: Callable[[Path], None]
) -> Path:
    """Publish once, only after the caller's runtime and placement gates pass.

    Concurrent publishers may both pass the existence check. The atomic rename
    rejects a destination another publisher populated, raising an OSError.
    """
    out_dir = Path(out_dir)
    if out_dir.exists():
        raise FileExistsError(f"Scenario already exists: {out_dir}")
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{out_dir.name}-", dir=out_dir.parent) as temporary:
        candidate = Path(temporary) / "scenario"
        write_lowered(candidate, content)
        validate(candidate)
        if out_dir.exists():
            raise FileExistsError(f"Scenario already exists: {out_dir}")
        candidate.rename(out_dir)
    return out_dir


def write_scenario(
    out_dir: Path,
    scenario_id: str,
    w: World,
    specs: list[EpisodeSpec],
    surfaces: dict[str, list[str]],
    doors: Doors,
) -> Path:
    """Write an offline reference from the same lowering path as LLM generation."""
    return write_lowered(out_dir, lower_scenario(scenario_id, w, specs, surfaces, doors))
