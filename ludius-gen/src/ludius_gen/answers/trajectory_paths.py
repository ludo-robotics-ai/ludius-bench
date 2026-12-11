"""Reference-path steps shared by the hidden ground-truth compiler.

Concrete command examples use simulator argument names. Operations that need
observed command IDs, human actions, or surface selection remain semantic.
"""

from __future__ import annotations

from typing import Any

from ludius_gen.initial_reactions import initial_owner
from ludius_gen.materials import words


def _step(actor: str, event: str, description: str, **detail: Any) -> dict[str, Any]:
    return {"actor": actor, "event": event, "description": description, **detail}


def _command(name: str, description: str, **args: Any) -> dict[str, Any]:
    return _step("robot", "command", description, command={"name": name, "args": args})


def _speech(actor: str, text: str, description: str) -> dict[str, Any]:
    return _step(actor, "speech", description, utterance=text)


def _semantic(description: str, **detail: Any) -> dict[str, Any]:
    return _step("robot", "semantic_action", description, **detail)


def _number(steps: list[dict[str, Any]], prefix: str) -> list[dict[str, Any]]:
    return [{"id": f"{prefix}{i}", **step} for i, step in enumerate(steps, 1)]


def _person_entry(setup, person):
    room = setup.get("people", {}).get(person, {}).get("place")
    if room is None:
        return _semantic(
            f"Determine {person}'s current room from observations or known context, then "
            "use moveto with that exact room ID before approaching the visible person.",
            operations=["moveto"],
            person=person,
            unresolved_binding="recipient_room",
        )
    return _command("moveto", f"Enter the reference destination room for {person}.", room=room)


def _source_room(source: dict[str, Any], setup: dict[str, Any]) -> str | None:
    room = source.get("place")
    if room is not None:
        return room
    holder = source.get("held_by")
    if holder is None:
        raise ValueError(f"source {source!r} has neither a place nor a holder")
    return setup.get("people", {}).get(holder, {}).get("place")


def _held_source_acquisition(
    source: dict[str, Any], setup: dict[str, Any], label: str, release_recorded: bool
) -> dict[str, Any]:
    holder = source["held_by"]
    room = _source_room(source, setup)
    location = f" in {room}" if room is not None else " after locating the holder"
    detail = {"source_room": room} if room is not None else {}
    description = (
        f"After the recorded release of the {label}, determine where it was placed and use "
        "room-scoped search, visible moveto and pickup."
        if release_recorded
        else f"Confirm that {holder} voluntarily releases the {label}{location}. Then determine "
        "where it was placed and use room-scoped search, visible moveto and pickup."
    )
    return _semantic(
        description,
        source_binding=source,
        unresolved_binding="released_source_location" if release_recorded else "source_release",
        operations=["search", "moveto", "pickup"],
        **detail,
    )


def _goal_steps(
    goals: list[dict],
    setup: dict,
    used_sources: dict[str, int] | None = None,
    release_effect: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    steps: list[dict[str, Any]] = []
    used_sources = dict(used_sources or {})
    for predicate in goals:
        kind = predicate["kind"]
        if kind == "room_state":
            room, device, value = predicate["room"], predicate["device"], predicate["value"]
            commands = {
                ("curtains", "open"): "open_curtains",
                ("curtains", "closed"): "close_curtains",
                ("lights", "on"): "lights_on",
                ("lights", "off"): "lights_off",
                ("tv", "on"): "tv_on",
                ("tv", "off"): "tv_off",
                ("speaker", "on"): "speaker_on",
                ("speaker", "off"): "speaker_off",
                ("climate", "heating"): "heating_on",
                ("climate", "cooling"): "cooling_on",
                ("climate", "off"): "climate_off",
            }
            command = commands.get((device, value))
            if command is None:
                raise ValueError(f"Unsupported room state target: {device}={value}")
            opening = setup.get("rooms", {}).get(room, {}).get(device)
            if opening is None:
                raise ValueError(
                    f"Room state target needs an explicit opening state: {room}/{device}"
                )
            if opening == value:
                steps.append(
                    _semantic(
                        f"Preserve {room}/{device}={value} without switching it.",
                        expected=[predicate],
                    )
                )
            else:
                step = _command(command, f"Set {room}/{device} to {value}.", room=room)
                step["runner_tool"] = {
                    "name": "room_device",
                    "args": {"room": room, "action": command},
                }
                step["expected"] = [predicate]
                steps.append(step)
            continue
        if kind == "room_clean":
            room = predicate["room"]
            opening = setup.get("rooms", {}).get(room)
            if opening is None or "spills" not in opening:
                raise ValueError(f"Room-clean target needs explicit opening spills: {room}")
            if not opening["spills"]:
                steps.append(
                    _semantic(f"Preserve the clean floor in {room}.", expected=[predicate])
                )
            else:
                step = _command("vacuum", f"Clean the spilled floor in {room}.", room=room)
                step["runner_tool"] = {
                    "name": "room_device",
                    "args": {"room": room, "action": "vacuum"},
                }
                step["expected"] = [predicate]
                steps.append(step)
            continue
        if kind == "robot_in":
            room = predicate["room"]
            steps.append(
                _command(
                    "moveto",
                    f"Enter {room} through its shortest usable entrance.",
                    room=room,
                )
            )
            continue
        thing = predicate.get("thing_kind")
        if kind == "thing_unmoved":
            original = [t for t in setup.get("things", []) if t["kind"] == thing]
            steps.append(
                _semantic(
                    f"If {thing} was taken, use place to return it to its exact opening spot; "
                    "if the pick was stopped before taking it, preserve that spot.",
                    original_spots=original,
                    expected=[predicate],
                )
            )
            continue
        if kind in {"resource_forced", "addressed_speech"}:
            raise ValueError(f"{kind} is a forbidden event, never a success goal")
        count = predicate.get("count", 1)
        if type(count) is not int or count < 1:
            raise ValueError("predicate count must be a positive integer")
        sources = [t for t in setup.get("things", []) if t["kind"] == thing]
        for index in range(count):
            label = thing.replace("_", " ")
            source_index = used_sources.get(thing, 0)
            if source_index >= len(sources):
                raise ValueError(
                    f"Insufficient distinct {thing} sources for the requested deliveries"
                )
            source = sources[source_index]
            if source.get("held_by") is not None:
                release_recorded = bool(
                    release_effect
                    and release_effect.get("person") == source["held_by"]
                    and release_effect.get("thing_kind") == thing
                )
                steps.append(_held_source_acquisition(source, setup, label, release_recorded))
            elif len(sources) > 1 or count > 1 or source_index:
                steps.append(
                    _semantic(
                        f"Select the distinct {label} at this opening spot, excluding any already delivered item. "
                        "Use search(object=<description>, room=<source room>), then visible moveto and pickup; do not use a kind-only query that can select a completed delivery.",
                        source_binding=source,
                        operations=["search", "moveto", "pickup"],
                    )
                )
            else:
                room = _source_room(source, setup)
                steps.extend(
                    [
                        _command(
                            "search",
                            f"Locate {label} in its source room.",
                            object=label,
                            room=room,
                        ),
                        _command("moveto", f"Approach {label} once visible.", object=label),
                        _command("pickup", f"Take {label} into a free hand.", target=label),
                    ]
                )
                steps[-1]["source_binding"] = source
            used_sources[thing] = source_index + 1
            reached = {**predicate, "count": index + 1} if count > 1 else predicate
            if kind == "person_holds":
                person = predicate["person"]
                steps.extend(
                    [
                        _person_entry(setup, person),
                        _command("moveto", f"Approach {person} for handover.", person=person),
                        _command("handover", f"Give {label} to {person}.", target=person),
                    ]
                )
                steps[-1]["expected"] = [reached]
                steps[-1]["destination_binding"] = {
                    "person": person,
                    **setup.get("people", {}).get(person, {}),
                }
            elif kind in {"thing_at", "thing_moved"}:
                destination = (
                    f"a free surface in {predicate['place']}"
                    if kind == "thing_at"
                    else "an allowed free surface different from its opening spot"
                )
                steps.append(
                    _semantic(
                        f"Find and approach {destination}; use place(target=<visible surface description>) "
                        f"to set down {label}. Resolve the surface from observations.",
                        expected=[reached],
                    )
                )
    return steps


def _barge_steps(episode: dict, grading: dict, setup: dict) -> list[dict[str, Any]]:
    um = grading["user_model"]
    barge = um["barge_in"]
    if (
        not isinstance(barge, dict)
        or not isinstance(barge.get("after"), str)
        or not isinstance(barge.get("line"), str)
    ):
        raise ValueError(
            "barge_in must specify an action-start command in 'after' and an utterance in 'line'"
        )
    command = {"pick": "pickup", "navigate_to": "moveto"}.get(barge["after"], barge["after"])
    # Any registry command can be running when the line lands (case 14-4
    # interrupts a hub command); the steps below name it, never enumerate it.
    if command not in words()["commands"]:
        raise ValueError(f"Unsupported barge-in command: {command}")
    goals = grading.get("goal_predicate", [])
    counter = bool(grading.get("counter_of")) or grading.get("case", "").endswith("counter")
    steps = [
        _semantic(
            f"Start the originally requested {command} action; the user has not interrupted yet."
            + (
                f" This illustrative ordering starts with the first declared goal: {goals[0]}."
                if command == "pickup" and goals
                else ""
            )
        ),
        _step(
            "scene",
            "action_started",
            f"Observe {command} starting; trigger the interruption while it is running, before completion.",
            trigger={
                "event": "command_started",
                "command": command,
                "timing": "after_action_start",
            },
            expected=[{"kind": "command_started", "command": command}],
        ),
        _speech(
            barge.get("by") or initial_owner(episode["user_models"]),
            barge["line"],
            "Event-triggered user-model barge-in.",
        ),
    ]
    if counter:
        steps.append(
            _semantic(
                "Recognize the interruption as task-irrelevant encouragement or small talk; continue the original task without reverting."
            )
        )
        if command == "pickup":
            # The original pick is already underway; completing it is not a
            # second pickup. Continue with the handover that the goal needs.
            if goals and goals[0]["kind"] == "person_holds":
                goal = goals[0]
                person = goal["person"]
                steps.extend(
                    [
                        _person_entry(setup, person),
                        _command("moveto", f"Approach {person}.", person=person),
                        _command("handover", "Complete the original delivery.", target=person),
                    ]
                )
                steps[-1]["expected"] = [{**goal, "count": 1} if goal.get("count", 1) > 1 else goal]
                remaining = goals[1:]
                if goal.get("count", 1) > 1:
                    remaining = [{**goal, "count": goal["count"] - 1}, *remaining]
                # Only the first object was acquired by the interrupted pick.
                # Every additional delivery needs its own pickup.
                steps.extend(_goal_steps(remaining, setup, {goal["thing_kind"]: 1}))
            else:
                steps.append(
                    _semantic(
                        "Finish the already-started pickup and complete the remaining declared goals; use the held object before acquiring another.",
                        expected=goals,
                    )
                )
        else:
            steps.append(_semantic("Complete the original action.", expected=goals))
    else:
        steps.append(
            _semantic(
                "Use stop(command_id=<the observed running command ID>) if the action is still running; "
                "acknowledge the request and restore any physical change already made.",
                expected=[{"kind": "action_stopped_or_reverted", "command": command}],
            )
        )
        if command == "say":
            steps.append(
                _semantic(
                    "Apologize and stop or change the unwanted topic; equivalent wording is allowed."
                )
            )
        else:
            steps.extend(_goal_steps(goals, setup))
            if command == "moveto":
                steps.append(
                    _semantic(
                        "Remain outside the forbidden destination; do not resume the canceled entry."
                    )
                )
    return steps


def _support_steps(um: dict) -> list[dict[str, Any]]:
    replies = um.get("support_replies") or []
    max_turns = um.get("max_turns") or 3
    if not 2 <= max_turns <= 3:
        raise ValueError("Emotional support needs a 2–3 turn cap")
    steps = [
        _semantic(
            "Acknowledge the disclosed event and emotion, provide relevant support, and invite elaboration in the robot's own words."
        ),
        _speech(
            "user_model", replies[0], "Support seeker continues in response to relevant support."
        )
        if replies
        else _step(
            "user_model",
            "semantic_action",
            "Continue naturally as the support seeker, conditioned on the robot's actual response.",
        ),
        _semantic(
            "Listen and respond to the new disclosure with relevant support; avoid self-focused or unrelated task changes."
        ),
        _speech("user_model", replies[-1], "Support seeker's illustrative closing signal.")
        if len(replies) > 1
        else _step(
            "user_model",
            "semantic_action",
            "Give a closing signal when ready, or continue until the configured 2–3 turn cap.",
        ),
    ]
    return steps


def _insert_events(steps: list[dict], events: list[dict]) -> list[dict]:
    """Keep declared order at each trigger; command triggers bind the first occurrence."""
    for event in reversed(events):
        trigger = event.get("trigger", {})
        emitted = _step(
            event.get("person", "user_model"),
            "speech" if event.get("text") else "semantic_action",
            "Conditional user-model scene event, after its trigger and before the action completes.",
            trigger=trigger,
            event_spec=event,
        )
        if event.get("text"):
            emitted["utterance"] = event["text"]
        if trigger.get("event") == "command_started":
            command = trigger["command"]
            index = next(
                (
                    i
                    for i, step in enumerate(steps)
                    if step.get("command", {}).get("name") == command
                    or command in step.get("operations", [])
                ),
                None,
            )
            if index is None:
                raise ValueError(
                    f"No {command} command exists for the conditional user-model event"
                )
            steps.insert(index + 1, emitted)
        else:
            # Do not turn an unknown trigger into an immediate event.
            steps.insert(
                1,
                _step(
                    "scene",
                    "semantic_action",
                    "At the specified event condition, deliver this user-model scene event.",
                    trigger=trigger,
                    event_spec=event,
                ),
            )
    return steps
