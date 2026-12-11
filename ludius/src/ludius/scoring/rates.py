"""Success rates of a scenario's runs, and over several scenarios.

Each of the scenario's scored episodes (`scored` in its `grading.json`) counts
1 when it passed and 0 when it failed. It also counts 0 when the situation its
criteria were written for never happened (`invalid`), when the robot never
answered where an answer was required (`no_response`), and when the control
system gave the episode up (`forfeit`). An emotional-support
episode, rated 1 to 7 as the median of the judge's samples, passes at
`EMO_PASS` or more. An episode whose scoring erred or is pending, or that no
run holds, counts in no rate: the run failed there, not the robot. Where
several runs hold an episode, the last one named decides it.

Over several scenarios, the rate is each scenario's rate weighted by its scored
episodes, and the rate of an SI (`grading_contract.si`) pools its episodes.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from ludius.scenarios import GradingFile
from ludius.scoring.results import read_result

# On the 1 to 7 scale of `emo-support-v1`.
EMO_PASS = 5
# A run scored whole, and the launcher's episode folders, each scored on its own.
FOLDERS = ("", "episodes/*/")


def answer(result: dict) -> str | int | None:
    """`pass`, `fail`, `invalid`, `no_response`, `forfeit`, an
    emotional-support rating, or None for an episode with no verdict."""
    status = result["summary"]["status"]
    if status in ("pass", "fail", "invalid", "no_response", "forfeit"):
        return status
    if status == "unscored" and result["summary"]["numeric_scores"]:
        [rating] = [item["raw_score"] for item in result["criteria"].values() if "score" in item]
        return rating
    return None


def value(answer: str | int) -> int:
    if isinstance(answer, str):
        return int(answer == "pass")
    return int(answer >= EMO_PASS)


def scored_results(run_dir: Path) -> dict[str, dict]:
    """Episode -> scored result, from every scoring report under the run.

    The result is the file the report names by its hash, so a folder holding
    two scorings cannot be read as one. Nothing is scored here: a status is
    the one the scoring that wrote the report decided, and a folder is read
    under the current scoring code only once it is scored again.
    """
    found = {}
    for folder in FOLDERS:
        for report_path in sorted(run_dir.glob(folder + "scores/*.json")):
            owner = report_path.parent.parent
            for entry in json.loads(report_path.read_text())["episodes"]:
                episode = entry["episode"]
                if episode in found:
                    raise ValueError(f"{episode} is scored in two reports")
                scores = (owner / entry["bundle"]).with_suffix(".scores")
                matches = [
                    result
                    for path in sorted(scores.glob(entry["scoring_cache_key"] + "-*.json"))
                    if (result := read_result(path))["result_hash"] == entry["result_hash"]
                ]
                if len(matches) != 1:
                    raise ValueError(f"{episode}: {len(matches)} scored results match its report")
                found[episode] = matches[0]
    return found


def run_answers(run_dir: Path) -> dict[str, str | int]:
    """What the run says of each episode it decides: its scored answer."""
    return {
        episode: said
        for episode, result in scored_results(run_dir).items()
        if (said := answer(result)) is not None
    }


def rate(episodes) -> dict:
    values = [episode["value"] for episode in episodes]
    return {
        "episodes": len(values),
        "passed": sum(values),
        "rate": sum(values) / len(values) if values else None,
    }


def scenario_rates(grading: Path, runs: list[Path]) -> dict:
    rows = {row.episode: row for row in GradingFile.load(grading).episodes if row.scored}
    decided = {}
    for run in runs:
        held = {e: said for e, said in run_answers(run).items() if e in rows}
        if not held:
            raise ValueError(f"{run} decides none of {grading}'s scored episodes")
        decided |= {e: {"answer": said, "run": str(run)} for e, said in held.items()}
    episodes = {}
    groups = defaultdict(list)
    for e in sorted(decided):
        contract = rows[e].grading_contract
        episodes[e] = {
            **decided[e],
            "value": value(decided[e]["answer"]),
            "si": contract.si if contract else None,
        }
        if episodes[e]["si"] is not None:
            groups[episodes[e]["si"]].append(episodes[e])
    return {
        "definition": __doc__.strip(),
        "grading": str(grading),
        "scored": len(rows),
        "absent": sorted(set(rows) - set(decided)),
        "all": rate(episodes.values()),
        "by_si": {si: rate(groups[si]) for si in sorted(groups)},
        "episodes": episodes,
    }


def overall(reports: list[dict]) -> dict:
    pooled = defaultdict(lambda: {"episodes": 0, "passed": 0})
    for report in reports:
        for si, counted in report["by_si"].items():
            pooled[si]["episodes"] += counted["episodes"]
            pooled[si]["passed"] += counted["passed"]
    weight = sum(report["scored"] for report in reports)
    return {
        "scenarios": [report["grading"] for report in reports],
        "rate": sum(report["scored"] * report["all"]["rate"] for report in reports) / weight,
        "by_si": {
            si: {**counted, "rate": counted["passed"] / counted["episodes"]}
            for si, counted in sorted(pooled.items())
        },
    }


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("scenario", help="one scenario's rates from its runs")
    one.add_argument("grading", type=Path, help="the scenario's grading.json")
    one.add_argument(
        "runs",
        type=Path,
        nargs="+",
        help="its runs, in order: a later run decides the episodes it holds",
    )
    one.add_argument("--out", type=Path, required=True, help="where the report is written")
    many = commands.add_parser("overall", help="the rate over several scenarios' reports")
    many.add_argument("reports", type=Path, nargs="+")
    args = parser.parse_args()
    if args.command == "overall":
        reports = [json.loads(path.read_text()) for path in args.reports]
        print(json.dumps(overall(reports), indent=2, sort_keys=True))
        return
    report = scenario_rates(args.grading, args.runs)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    counted = report["all"]
    print(f"{counted['rate']} over {counted['episodes']} of {report['scored']} scored episodes")


if __name__ == "__main__":
    main()
