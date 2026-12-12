"""Score every sealed episode in an episode folder, reading only what serve wrote."""

import argparse
import json
import os
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile

import httpx
from pydantic import BaseModel, Field

from ludius import chat
from ludius.episodes.evaluation import ConversationCriterion, EvaluationSpec
from ludius.scoring.bundle import SealedBundle
from ludius.scoring.evidence import digest
from ludius.scoring.judges import DEFAULT_JUDGE_MODEL
from ludius.scoring.provider import OpenAIJudge
from ludius.scoring.results import rescore_bundle


class WeekEntry(BaseModel):
    episode: str
    day: str


class RunIdentity(BaseModel):
    """What scoring reads of the run's identity (serve's `GET /identity`)."""

    scenario: str
    episodes: list[WeekEntry] = Field(min_length=1)


def load_run(run_dir: Path) -> tuple[dict, list[tuple[Path, SealedBundle]], bool]:
    """Read an episode folder, of which scoring reads only `simulator/`: the
    folder serve was given as `--run-dir`. `simulator/run.jsonl` opens with the
    run's identity; `simulator/evaluation/` holds exactly one sealed bundle per
    week entry it names, `NNN-<episode>.json`. A bundle is sealed when its
    episode ends, so a missing one is an episode that never finished. Every
    criterion's contract is checked before any judge call."""
    with (run_dir / "simulator/run.jsonl").open() as log:
        header = json.loads(log.readline())
    if header["record"] != "run":
        raise ValueError("The log does not open with the run's identity")
    identity = header["identity"]
    expected = RunIdentity.model_validate(identity).episodes
    # This directory owns only sealed bundles. Extra JSON is an integrity error.
    paths = sorted((run_dir / "simulator/evaluation").glob("*.json"))
    if len(paths) != len(expected):
        raise ValueError("Sealed episode count does not match run identity")
    loaded = []
    needs_judge = False
    for index, (entry, path) in enumerate(zip(expected, paths, strict=True)):
        bundle = SealedBundle.read(path)
        if path.name != f"{index:03d}-{entry.episode}.json" or (bundle.episode, bundle.day) != (
            entry.episode,
            entry.day,
        ):
            raise ValueError("Sealed episode order or identity mismatch")
        if bundle.spec is None:
            if bundle.criteria or bundle.exercised is not None:
                raise ValueError("Unscored episode carries criteria")
        else:
            authored = EvaluationSpec.model_validate(bundle.spec)
            if set(bundle.criteria) != {c.id for c in authored.criteria}:
                raise ValueError("Sealed criteria do not match episode specification")
            sealed = None if bundle.exercised is None else bundle.exercised.check
            wanted = (
                None if authored.exercised is None else authored.exercised.model_dump(mode="json")
            )
            if sealed != wanted:
                raise ValueError("Sealed exercised condition does not match episode specification")
            for criterion in authored.criteria:
                needs_judge |= isinstance(criterion, ConversationCriterion)
                result = bundle.criteria[criterion.id]
                if (
                    result.check != criterion.check.model_dump(mode="json")
                    or result.required != criterion.required
                    or result.template != criterion.template
                ):
                    raise ValueError("Sealed criterion contract changed")
                if not isinstance(criterion, ConversationCriterion) and result.status == "pending":
                    raise ValueError("State criterion was not finalized")
        loaded.append((path, bundle))
    return identity, loaded, needs_judge


def score_bundles(run_dir, identity, bundles, *, model, post):
    episodes = []
    for path, bundle in bundles:
        bundle_sha256 = digest(bundle.document())
        result = rescore_bundle(
            bundle, model=model, post=post, output_dir=path.with_suffix(".scores")
        )
        episodes.append(
            {
                "episode": bundle.episode,
                "day": bundle.day,
                "bundle": str(path.relative_to(run_dir)),
                "bundle_sha256": bundle_sha256,
                "scoring_cache_key": result["cache_key"],
                "result_hash": result["result_hash"],
                **result["summary"],
            }
        )
    report = {
        "status": "complete",
        "scenario": identity["scenario"],
        "identity_sha256": digest(identity),
        "judge_model": model,
        "episode_status_counts": dict(Counter(e["status"] for e in episodes)),
        "episodes": episodes,
        "scope": "Executed episodes only; no SI weighting or counter-pair aggregation.",
    }
    directory = run_dir / "scores"
    directory.mkdir(exist_ok=True)
    path = directory / f"{digest(report)}.json"
    _publish_report(path, report)
    return report


def _publish_report(path, report):
    # Compose writes as root. Transfer only the private report before linking it.
    with NamedTemporaryFile(mode="w", dir=path.parent) as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
        stream.write("\n")
        stream.flush()
        if (uid := os.getenv("LUDIUS_REPORT_UID")) is not None:
            if not uid.isdecimal():
                raise ValueError("LUDIUS_REPORT_UID must be a numeric user ID")
            os.fchown(stream.fileno(), int(uid), -1)
        os.fsync(stream.fileno())
        try:
            os.link(stream.name, path)
        except FileExistsError:
            if json.loads(path.read_text()) != report:
                raise ValueError("Scoring report identity mismatch") from None


def judge_model(name: str) -> str:
    """An argparse `type` for the judge's model: any name the endpoint takes,
    once its prefix is not already on it (`chat.unprefixed`), refused as an
    ArgumentTypeError, which argparse prints as written."""
    try:
        return chat.unprefixed(name)
    except ValueError as refused:
        raise argparse.ArgumentTypeError(str(refused)) from refused


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--model", type=judge_model, default=DEFAULT_JUDGE_MODEL)
    args = parser.parse_args()
    # Evidence failures retain their traceback and exit 1; a missing endpoint exits 2.
    identity, bundles, needs_judge = load_run(args.run)
    if needs_judge and (absent := chat.missing()):
        parser.error(f"conversation criteria need {' and '.join(absent)}")

    def no_judge(_request):
        raise RuntimeError("Unexpected judge request in a state-only run")

    with httpx.Client(timeout=chat.TIMEOUT_S) as client:
        post = OpenAIJudge(client=client) if needs_judge else no_judge
        report = score_bundles(args.run, identity, bundles, model=args.model, post=post)
    print(json.dumps({"status": report["status"], "episodes": len(report["episodes"])}))


if __name__ == "__main__":
    main()
