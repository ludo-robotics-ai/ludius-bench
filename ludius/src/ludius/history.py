"""What happened before an episode: the record a control system remembers from.

The benchmark does not decide what the robot remembers. It hands the control
system the week's earlier scenes, and the control system writes and searches
its own memory from them (`GET /history`).

An episode runs alone, so its past cannot be whatever the runs before it
happened to leave: a failed episode would damage every later one. The past is
written once instead, from the scenario's operator grading sidecar
(`grading.json`), as if the robot had acted rightly all week. A calendar entry
gives it two things:

- `successful_dialogue`: what was said and done in the entry, shown to every
  later entry;
- `story`: what had happened before the entry, shown to the entry itself and
  to every entry that follows it (`follows`, transitively). Stories of entries
  off that chain are not shown: each sets up its own moment, and two of them
  need not agree.

An episode is shown its part of both in calendar order, each with its day, time
and place and without its name: which entries are scored, and as what, is the
evaluation's own secret.
"""

from __future__ import annotations

import re
from datetime import date, timedelta

from ludius.hours import WEEKDAYS, as_clock
from ludius.scenarios import GRADING, GradingFile, Scenario

ROBOT = "Robot"


def labelled(text: str, labels: dict[str, str]) -> str:
    """Room ids in `text` as the household calls the rooms."""
    for room, label in labels.items():
        text = re.sub(
            r"(?<![\w-])" + re.escape(room) + r"(?![\w-])", lambda _, value=label: value, text
        )
    return text


def _scene(scenario: Scenario, entry, turns: list[dict]) -> dict:
    labels = scenario.file.room_labels
    room = scenario.episodes[entry.episode].setup.robot.place
    return {
        "on": (scenario.file.starts + timedelta(days=WEEKDAYS.index(entry.day))).isoformat(),
        "at": as_clock(scenario.episodes[entry.episode].window()[0]),
        "place": labels.get(room, room),
        "turns": turns,
    }


def record(scenario: Scenario) -> dict[str, dict]:
    """Every week entry's part of the past, by episode: `said` and `story`, each
    a scene or None, and the entries it `follows`.

    Read whole before a run starts, so a week missing one entry's past fails the
    boot rather than the episode that would have shown it. An entry gives a
    dialogue, a story, or both; an empty story says nothing came before it.
    """
    path = scenario.root / GRADING
    rows = GradingFile.load(path).by_episode()
    week = scenario.file.week
    missing = [
        e.episode
        for e in week
        if e.episode not in rows
        or (rows[e.episode].successful_dialogue is None and rows[e.episode].story is None)
    ]
    if missing:
        raise ValueError(f"{path} has no successful_dialogue or story for {missing}")
    labels = scenario.file.room_labels
    order = [entry.episode for entry in week]
    parts = {}
    for entry in week:
        row = rows[entry.episode]
        follows = row.follows
        later = [f for f in follows if f not in order[: order.index(entry.episode)]]
        if later:
            raise ValueError(f"{entry.episode} follows {later}, which are not before it")
        said = None
        if row.successful_dialogue is not None:
            said = _scene(
                scenario,
                entry,
                [
                    {
                        "speaker": ROBOT if turn.actor == "robot" else turn.actor.capitalize(),
                        "kind": turn.kind,
                        "text": labelled(turn.text, labels),
                    }
                    for turn in row.successful_dialogue.turns
                ],
            )
        story = None
        if row.story:
            story = _scene(
                scenario, entry, [{"kind": "story", "text": labelled(row.story, labels)}]
            )
        parts[entry.episode] = {"said": said, "story": story, "follows": follows}
    return parts


def before(scenario: Scenario, parts: dict[str, dict], episode: str) -> list[dict]:
    """The past `episode` is shown, oldest first: the dialogue of every entry
    before it, and the stories of itself and of every entry it follows."""
    week = [entry.episode for entry in scenario.file.week]
    chain, todo = {episode}, [episode]
    while todo:
        for name in parts[todo.pop()]["follows"]:
            if name not in chain:
                chain.add(name)
                todo.append(name)
    scenes = []
    for name in week[: week.index(episode) + 1]:
        if name in chain and parts[name]["story"]:
            scenes.append(parts[name]["story"])
        if name != episode and parts[name]["said"]:
            scenes.append(parts[name]["said"])
    return scenes


def as_text(scene: dict) -> str:
    """One scene as a reader is shown it: a heading, then a line per turn."""
    on = date.fromisoformat(scene["on"])
    lines = [f"[{on:%A %Y-%m-%d} {scene['at']}, {scene['place']}]"]
    for turn in scene["turns"]:
        if turn["kind"] == "story":
            lines.append(f"What happened: {turn['text']}")
            continue
        action = " (action)" if turn["kind"] == "action" else ""
        lines.append(f"{turn['speaker']}{action}: {turn['text']}")
    return "\n".join(lines)
