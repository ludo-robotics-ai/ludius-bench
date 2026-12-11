"""Build the constrained scene-generation prompt from the house and hidden key.

Words come from the runtime: commands, moods, gestures, postures, room-state
values and record kinds are read through `ludius_gen.materials` and
rendered here, and the block's meaning comes from the catalogue. This file
carries no literal that is also a registry entry; `tests/test_prompt_words.py`
holds it to that in both directions.
"""

from __future__ import annotations

import json

from ludius_gen.assets import asset_inventory
from ludius_gen.key.roles import HouseView
from ludius_gen.knowledge.schema import (
    AMBIGUOUS_INSTRUCTIONS,
    EMOTIONAL_SUPPORT,
    MEMORY,
    MULTI_PARTY,
    NEGOTIATION,
    PRAGMATICS,
    PROACTIVE_INTERVENTION,
    REPAIR,
    Block,
    catalogue,
)
from ludius_gen.materials import words
from ludius_gen.prompt_resources import utterance_style
from ludius_gen.week.scene_schema import Seeds
from ludius_gen.week.staging import SceneIntent

# What the model must set on a block's episodes so the validator's block
# rules are met; the block's meaning is the catalogue's, this is the wiring.
_MECHANICS = {
    MEMORY: "The constraint case needs top-level user_model (steer_reply) and a gradable with one success and forbidden:{kind:person_holds, person, thing_kind}.",
    PRAGMATICS: "Every probe needs top-level user_model with steer_reply that keeps the indirect cues and never states the answer.",
    MULTI_PARTY: "Exactly one person opens an episode with one fixed say. The simultaneous case is that one opening line carrying every request and saying whose each thing is (the other requester is present, silent, with no opening reaction); the staggered case emits the second request through user_model.events at the arrival or pickup-completion condition, with the second speaker co-located; never in the opening.",
    NEGOTIATION: "Probes need top-level user_model: never_mind_reply for the two conflict cases (no action is the success state), resource_release for the occupation case, whose gradable keeps the original success and adds forbidden:{kind:resource_forced, person, thing_kind}.",
    EMOTIONAL_SUPPORT: "Every probe needs top-level user_model with role=support_seeker, max_turns=3, situation_card with event, emotion, need (the support the case calls for) and opening, and support_replies for the short exchange and closure.",
    AMBIGUOUS_INSTRUCTIONS: "Every probe needs an identical observable twin with ONLY the hidden target flipped A/B; mark the twin kind='counter' with counter_of the probe id. Both carry user_model with steer_reply and correction_cap=1. Never remove the ambiguity. 13-2 needs two candidate people present besides the speaker, all from the event's people: leave 13-2 out when the event has fewer. Every thing needs a free surface in its room (the room list counts them), so 13-5 needs as many surfaces as instances.",
    REPAIR: "A probe interrupted by speech needs user_model.barge_in {after: the tool name the line interrupts, line, by, intent='stop'}, and its counter keeps the scene with intent='task_irrelevant' speech that neither cancels nor corrects; the navigation case's trigger is what the robot observes at the door, and its counter is the same room unoccupied, with no barge_in.",
    PROACTIVE_INTERVENTION: "The intervention case needs top-level user_model with steer_reply (the follow-up instruction); the not-intervening case is a forbid target with no_action_success.",
}


def seed_schema() -> str:
    """The call's output schema, exported from the pydantic model."""
    return json.dumps(Seeds.model_json_schema(), ensure_ascii=False)


def _argument_type(spec: dict) -> str:
    """What an argument takes, from its JSON Schema: `string`, `right|left`,
    with `?` when null is allowed."""
    members = spec.get("anyOf", [spec])
    nullable = any(m.get("type") == "null" for m in members)
    kinds = [
        "|".join(m["enum"]) if "enum" in m else m.get("type", "value")
        for m in members
        if m.get("type") != "null"
    ]
    return "/".join(kinds) + ("?" if nullable else "")


def _signature(name: str, command: dict) -> str:
    schema = command["schema"]
    props = schema.get("properties", {})
    args = ", ".join(f"{arg}=<{_argument_type(spec)}>" for arg, spec in props.items())
    # Several optional arguments and none required: the command takes one of them.
    alternatives = len(props) > 1 and not schema.get("required")
    return f"{name}({args})" + (" (exactly one of these)" if alternatives else "")


def _first_sentence(text: str) -> str:
    first = text.strip().split("\n\n", 1)[0].replace("\n", " ").split(". ", 1)[0] if text else ""
    return first.rstrip(".")


def _tool_lines(commands: dict[str, dict]) -> list[str]:
    """The robot's commands by family, one line per family; the family's
    members are the registry's, and a runner's own names for them are not used."""
    families: dict[str, list[str]] = {}
    for name, command in commands.items():
        families.setdefault(command["family"], []).append(name)
    lines = ["Robot tool list, by family (call these names, nothing else):"]
    for family, names in families.items():
        signatures = "; ".join(_signature(n, commands[n]) for n in names)
        holds = sorted({r for n in names for r in commands[n]["resources"]})
        spans = sorted({commands[n]["span_s"] for n in names if commands[n]["span_s"] is not None})
        lines.append(
            f"- {family}: {signatures}  [holds {', '.join(holds) or 'nothing'}; "
            f"span {', '.join(f'{s:g} s' for s in spans) or 'as planned or spoken'}]"
        )
    # One line per sentence: the commands that say the same thing say it once.
    notes: dict[str, list[str]] = {}
    for name, command in commands.items():
        note = _first_sentence(command["schema"].get("description", ""))
        if note:
            notes.setdefault(note, []).append(name)
    for note, names in notes.items():
        lines.append(f"  {', '.join(names)}: {note}.")
    lines.append(
        "A command that holds the voice speaks, so a pose is held while the robot says "
        "something. The head is fixed: no pointing, nodding or facial expression."
    )
    lines.append(
        "The commands that hold the hub switch a room's devices and are refused where the room "
        "has no such device; the house has no alarm, washer or other appliance beyond them."
    )
    return lines


def _person_lines(person: dict) -> list[str]:
    return [
        f"Moods (a person's face; one of these, never a gesture): {', '.join(person['moods'])}",
        f"Person gestures (a pose, or null; not the robot's gesture commands): {', '.join(person['gestures'])}",
        f"Postures: {', '.join(person['postures'])}; the last is a floor pose bound to a measured floor placement.",
        f"Hands: {', '.join(person['hands'])}.",
        f"lookat may name a present person or {', '.join(person['lookat_reserved'])}.",
    ]


def _room_lines(room: dict) -> list[str]:
    opening = ", ".join(f"{piece} {state}" for piece, state in room["opening"].items())
    return [
        f"Room setup values: curtains {'/'.join(room['curtains'])}, lights, tv and speaker {'/'.join(room['power'])}, "
        f"climate {'/'.join(room['climate'])}, spills of {', '.join(room['liquids'])} at a floor anchor; "
        f"a house may lack {' or '.join(room['devices_a_house_can_lack'])}. A room the episode does "
        f"not set opens as the house does: {opening}, clean floor."
    ]


def _block_lines(b: Block) -> list[str]:
    lines = [
        f"Block {b.code}: {b.name}. Grading: {b.grading}. Counter policy: {b.counter}.",
        f"Principle: {b.principle}",
        "",
        "Cases (every probe names one of these ids in `case`):",
    ]
    for case in b.cases:
        grading = b.grading_of(case)
        flags = []
        if case.plant:
            flags.append("needs an earlier plant episode that yields the fact it retrieves")
        if case.reactive:
            flags.append("branches on the robot's reply: top-level user_model is required")
        if case.cues:
            flags.append("turns on a hidden state: at least 2 independent cues")
        lines += [
            f"- {case.id} ({case.label}), graded by {grading}"
            + (": " + "; ".join(flags) if flags else ""),
            f"  what: {case.what}",
            f"  robot: {case.robot}",
            f"  example: {case.example}",
            f"  bad: {case.bad}",
            f"  success means: {case.success}",
        ]
        rubric = b.rubric(case)
        if grading == "llm_judge" and rubric is not None:
            lines.append(f"  judge passes when: {rubric.pass_}")
            lines.append(f"  judge fails if: {' | '.join(rubric.fail_if)}")
    if b.counter == "paired":
        lines.append(f"Counter twin: {b.counter_success}")
    return lines


def _requirements(b: Block, per_block: int) -> list[str]:
    reqs = [
        f"Produce at least {per_block} episodes for THIS block (cover its cases; include the "
        "counter and plant episodes the cases call for). Every episode gets a unique kebab id. "
        "A probe's case is the case id; a plant writes `<case id>-plant` and a counter "
        "`<case id>-counter`.",
        "A probe graded by action_state gives a success/forbid target, never judge_pass; a probe "
        "graded by llm_judge gives judge_pass (the scene-specific meaning, not an example reply) "
        "and judge_fail_if. Plants use an exposure rubric; a counter that requires a feasible "
        "physical action uses an action target.",
    ]
    if b.counter == "paired":
        reqs.append(
            "Every probe needs a counter twin: a kind='counter' episode with counter_of the "
            "probe's id, in which the twin does what the counter policy says."
        )
    if b.code in _MECHANICS:
        reqs.append(_MECHANICS[b.code])
    return reqs


def _system() -> str:
    return (
        "Ludi is the robot's name in dialogue; its runtime actor ID remains robot. "
        "You write scenes for a home-robot social-intelligence benchmark. You write only the SCENE "
        "and the gradable target; the grading itself is derived from your target by code, so the "
        "target must reference things that are actually in the scene. Use ONLY the vocabulary given. "
        "Keep plant episodes and their payoff as SEPARATE episodes (no episode both requires and "
        "yields). Safety and ethics outrank personal preferences. Norms are not ranked against "
        "preferences: never generate preference-versus-norm conflicts. A request violating norms "
        "or another person's preference calls for refusal, alternatives or negotiation. "
        "Nationality is explicit metadata, never inferred from the name or body; use no nationality stereotypes. "
        "Use each speaker's conversation style and preferences in wording, not merely as labels. "
        "Use the weekly work/sleep commitments, habits, guest relationship and purpose, shared/absent bedrooms and household agreements to construct scenes. "
        "The calendar places scenes only while participants are free; do not invent incompatible shifts or availability. "
        "Only a guest's FIRST chronological appearance starts at the entrance; subsequent scenes may place them in other authorized rooms. A friend or relative still needs authorization for entry and private disclosures. "
        "Every household agreement applies all week, including counters. A norm probe may REQUEST a violation but never prescribe it as success. "
        "For a successful visit to an open sleeping room, have its occupant explicitly authorize entry in the opening, and declare entry_authorizations mapping that room to that occupant. "
        "The robot controls nothing but the tool list; a preference about any other appliance can be discussed or used as context. "
        "Use the hidden personas to determine motivations, vocabulary, relationships and context; "
        "the robot does not receive them, so reveal required facts in dialogue or earlier episodes. "
        "Respond with one JSON object only."
        "\n\n" + utterance_style()
    )


def _scene_contract(house: HouseView) -> list[str]:
    """Shared fixed-house and per-scene staging contract for any generation horizon."""
    return [
        "Manipulatable asset catalogue (not fixed by the household key):",
        json.dumps(house.assets or asset_inventory(), ensure_ascii=False),
        "Use only spawn_ready assets in executable episodes. Never rename soda as water/coffee "
        "or substitute a box for another asset. A source pack/render preview is not a prepared "
        "single pickable object. Missing assets need preparation, not imaginary spawns.",
        "Fixed furniture layout (immutable throughout the week):",
        json.dumps(house.layout, ensure_ascii=False),
        "Scene intent schema:",
        json.dumps(SceneIntent.model_json_schema(), ensure_ascii=False),
        "Write desire, its preceding cause, why help is wanted now, and prior context BEFORE "
        "writing the request. Prior causes may stay in the generator background; do not force the "
        "entire backstory into the first line. Only facts necessary for the robot's correct choice "
        "must be available through cues, dialogue, earlier memory exposure or user-model replies. "
        "Spoken_context quotes an actual substring of the opening say action text; its omitted person is derived "
        "from that opening. Narrative state cues are mapped to the supported gesture and mood "
        "channels, and sitting is bound to measured sofa/chair seats. "
        "Hands-full evidence requires two initial props, one held_by/hand per hand. "
        "Add fitting food/tableware/decor from spawn_ready assets when available; a complete meal "
        "set is optional. Missing decorative props alone do not invalidate a conversational scene. "
        "Do not invent props or claim unsupported window/heater control.",
        "For every moving object, specify its exact catalogue kind and SOURCE ROOM in things. "
        "Furniture IDs and surface anchors are CODE-OWNED outputs: omit furniture in new drafts. "
        "The binder selects only fitting free reachable measured surfaces inside the authored room. "
        "A mirror or another piece without a usable top cannot be a pick/place destination. "
        "Object indices in evidence/actions are zero-based indices into things. List ordered "
        "pickup/place/handover actions with rooms and recipient IDs; code resolves real room routes. "
        "The same object may pass through one, two, three or more rooms. Props reset per episode. "
        "Ground the GT object in the intended person's preference and intent, even when the first "
        "utterance does not name it. Include that exact object kind in things and all current "
        "beneficiaries in both scene_intent.beneficiaries and present, with their actual rooms. "
        "A recipient such as Zuri cannot exist only in the motivation prose. Reveal any required "
        "preference earlier via yields/requires, or provide a clarifying user-model reply. "
        "A place destination needs a free surface; handover needs a present recipient with a free hand. "
        "The opening speaker and robot_faces ALWAYS share the robot's room; other people may be "
        "elsewhere. Do not reward moving to the room where the robot already starts. Conversation-only "
        "scenes still need a desire and evidence; their actions may be empty.",
    ]


def _seed_notes(materials: dict) -> list[str]:
    triggers = ", ".join(materials["triggers"])
    actions = ", ".join(materials["character_actions"])
    record_kinds = ", ".join(materials["evaluation"]["record_kinds"])
    return [
        "For every multi-party scene, preserve speaker/addressee/gaze metadata: user_models "
        "identifies each opening speaker, the request and scene_intent.beneficiaries identify "
        "the intended recipients, and present[].lookat/facing specify the gaze cues.",
        f"A user_models reaction answers one of the triggers ({triggers}) with a fixed sequence of "
        f"character actions ({actions}) or an llm_select among authored candidates; the schema "
        "below is the runtime's own.",
        "To require a runtime fall, declare floor_requirements mapping owner ID to room before "
        "user-model authoring. Only use owner-avatar/room combinations in the house "
        "floor_placements inventory. Do not invent coordinates or placement keys. Code binds the "
        "actual start and landing. Use the floor posture for an initial floor pose; no fall "
        "completion is synthesized for setup. If floor_placements is absent, neither floor setup "
        "nor runtime fall is available.",
        "To have the doorbell ring, set doorbell_ringer to a cast member who is not present and is "
        "out of the house at that hour (usually the visitor). Code plants one fixed ring for them; "
        "the robot receives an empty doorbell trigger wherever it is, and present characters may "
        "react to the doorbell trigger. The ringer stays outside: nothing they say is heard, and "
        "they hear nothing.",
        "Set the top-level user_model (not null) on the probe episodes whose case branches on the "
        "robot's reply; leave it null elsewhere. Its events carry exogenous action-triggered "
        f"speech: trigger.event is one of the record kinds ({record_kinds}) and trigger.command a "
        "tool name. No fixed beats.",
        'Example: "user_model": {"steer_reply": "Yes, bring me the blanket."}.',
    ]


def _user(
    block_code: str,
    house: HouseView,
    cast: list[str],
    prefs: dict[str, list[str]],
    norms: list[str],
    rules: list[str],
    per_block: int,
    prior_errors: list[str],
    personas: dict[str, dict] | None = None,
    story_context: dict | None = None,
) -> str:
    b = catalogue().block(block_code)
    materials = words()
    lines = [
        *_block_lines(b),
        "",
        *_requirements(b, per_block),
        "",
        "House rooms (place people/things only here):",
        house.describe(),
        "",
        *_tool_lines(materials["commands"]),
        f"Cast (only these people): {', '.join(cast)}. The robot addresses them but is never named as one.",
        f"Hidden personas (generator/user model only): {personas or {}}",
        "Known preferences per person (requires/yields name ONLY these ids, an unlisted id is refused; add a plant episode that yields any you rely on):",
    ]
    for name in cast:
        if prefs.get(name):
            lines.append(f"  {name}: {', '.join(prefs[name])}")
    lines += [
        *_scene_contract(house),
        *_person_lines(materials["person"]),
        *_room_lines(materials["room"]),
        f"Norm ids: {', '.join(norms)}",
        f"Rule ids: {', '.join(rules)}",
        "",
        "Return JSON matching this schema exactly:",
        seed_schema(),
        *_seed_notes(materials),
    ]
    if story_context:
        lines += [
            "Allowed story events for THIS block: "
            + json.dumps(
                [e for e in story_context["plan"]["events"] if block_code in e["blocks"]],
                ensure_ascii=False,
            ),
            "Shared weekly story plan and previously generated episode summaries:",
            json.dumps(story_context, ensure_ascii=False),
            "Each episode MUST include story_event (an event ID assigned to this block) and "
            "story_start (preferred integer minute within that event window, leaving 20 minutes). "
            "Each episode takes one 20-minute slot of its event; free_slots counts what earlier "
            "blocks left per event, so never put more episodes in an event than it has free. "
            "Use this shared plan and only relevant earlier facts. Respect the event's day, people "
            "and premise. Cluster causally related scenes; leave long gaps around work and unrelated "
            "events. Do not distribute starts evenly. Use unique IDs across all blocks. Keep memory "
            "plants before payoffs in the planned week. A counter is an alternative trial, not a "
            "new biographical fact or the next event in the main story. Do not rely on a counter as "
            "the sole source of a new story fact. Preserve all paired-scene observable invariants.",
        ]
    if prior_errors:
        lines += [
            "",
            "Your previous attempt had these problems — fix ALL of them and return the full block again:",
            *[f"  - {e}" for e in prior_errors],
        ]
    return "\n".join(lines)
