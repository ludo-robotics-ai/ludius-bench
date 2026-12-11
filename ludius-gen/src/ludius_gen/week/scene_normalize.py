"""Normalize generated scene data without losing cues, targets or dependencies."""

from __future__ import annotations

import re
from dataclasses import fields
from typing import Any, Required, TypedDict

from ludius.episodes.model import RoomSetup
from ludius.episodes.reactions import UserModel as RuntimeUserModel
from ludius.episodes.reactions import validate_dependencies
from ludius.scene import GESTURES, MOODS
from pydantic import TypeAdapter, ValidationError

from ludius_gen._errors import NormalizeError
from ludius_gen.check.validate import canonical_case
from ludius_gen.initial_reactions import initial_owner
from ludius_gen.key.roles import HouseView
from ludius_gen.knowledge.schema import catalogue
from ludius_gen.materials import words
from ludius_gen.schema import (
    EpisodeSpec,
    GradingSpec,
    Item,
    OnScene,
    ThingOnScene,
    UserModel,
)
from ludius_gen.week import grading as g
from ludius_gen.week.staging import POSTURES, bind_scene


# The type of each field `normalize` reads from the model's episode. `Seed` is
# the contract the prompt states; `normalize` also takes looser forms the model
# writes (a bare name in `present`, the router inside `gradable`, room-state
# targets), so this checks types only. A wrong type is the model's to repair.
class _Person(TypedDict, total=False):
    person: Required[str]
    mood: str | None
    gesture: str | None
    lookat: str | None
    facing: str | None
    room: str
    posture: str
    at: str | None


class _Thing(TypedDict, total=False):
    kind: Required[str]
    room: str
    furniture: str | None
    held_by: str | None
    hand: str | None


class _Item(TypedDict, total=False):
    kind: Required[str]
    person: Required[str]
    id: str | None


class _Forbidden(TypedDict, total=False):
    kind: str
    person: str
    thing_kind: str


class _Gradable(TypedDict, total=False):
    person: str
    thing_kind: str
    room: str
    device: str
    value: str
    people: list[str]
    forbidden: _Forbidden | None
    user_model: dict[str, Any] | None
    count: int
    no_action_success: bool
    judge_pass: str
    judge_fail_if: list[str] | None


class _Episode(TypedDict, total=False):
    id: str
    kind: str
    case: str | None
    counter_of: str | None
    room: str
    robot_faces: str
    present: list[str | _Person]
    things: list[_Thing]
    norms: list[str]
    rules: list[str]
    doors_closed: list[str]
    requires: list[_Item]
    yields: list[_Item]
    gradable: _Gradable | None
    user_model: dict[str, Any] | None
    user_models: dict[str, Any]
    cues: list[str]
    floor_requirements: dict[str, str]
    doorbell_ringer: str | None
    story_event: str
    story_start: int | None
    timing: str
    entry_authorizations: dict[str, str]
    notes: str


_EPISODE = TypeAdapter(_Episode)
_USER_MODEL = TypeAdapter(UserModel)


def _wrong(error: ValidationError) -> str:
    return "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in error.errors())


def _mood(value: str | None) -> str:
    """One of the moods the model was given; anything else is a repair, not a rewrite."""
    m = (value or "neutral").lower()
    if m not in MOODS:
        raise NormalizeError(f"unsupported mood: {value!r}")
    return m


def _gesture(value):
    """Keep the requested cue or reject it; never silently delete a pose."""
    v = _optnull(value)
    if isinstance(v, str):
        v = v.lower()
    if v is not None and v not in GESTURES:
        raise NormalizeError(f"unsupported gesture: {value!r}")
    return v


def _optnull(value):
    """Treat the model's stringly-typed nulls as the JSON null they meant."""
    if isinstance(value, str) and value.strip().lower() in ("", "null", "none"):
        return None
    return value


def _slug(value: str) -> str:
    """A kebab id the strict models accept — the model writes `coke_can`/`Foo Bar`
    where an episode or preference id must match `^[a-z0-9-]+$`."""
    return re.sub(r"[^a-z0-9]+", "-", (value or "").lower()).strip("-")


def _grade(
    ep: dict,
    block_code: str,
    present: set[str],
    thing_kinds: set[str],
    rooms: set[str],
    house: HouseView,
) -> GradingSpec:
    b = catalogue().block(block_code)
    gr = ep.get("gradable") or {}
    kind = ep.get("kind", "probe")
    case = ep.get("case", "") or ""
    canonical = canonical_case(case) or ""
    hard = "control" if kind in ("plant", "counter") else "task_complexity"
    counter_ref = _optnull(ep.get("counter_of"))
    counter_of = _slug(counter_ref) if (kind == "counter" and counter_ref) else None

    # The case decides the grader — but only for its PROBE episodes. A plant is
    # exposition (control) and a counter is deliberately the other kind (block
    # 12's within-capability twin is action-state though the block is judged), so
    # neither is held to the case's grading.
    is_judge = "judge_pass" in gr
    if kind == "probe":
        try:
            expected = b.grading_of(b.case(canonical))
        except KeyError as unknown:
            raise NormalizeError(f"{ep.get('id')}: {unknown.args[0]}") from unknown
        if is_judge and expected == "action_state":
            raise NormalizeError(
                f"{ep.get('id')}: case {canonical} is graded by action state, not a judge "
                "rubric — give a success/forbid target, not judge_pass"
            )
        if not is_judge and expected == "llm_judge":
            raise NormalizeError(
                f"{ep.get('id')}: case {canonical} is graded by a judge rubric — give "
                "judge_pass/judge_fail_if, not an action target"
            )

    def need_person(p):
        if p not in present:
            raise NormalizeError(f"{ep.get('id')}: gradable names {p!r} who is not present")

    def need_kind(k):
        if k not in thing_kinds:
            raise NormalizeError(
                f"{ep.get('id')}: gradable names kind {k!r} not in this scene's things"
            )

    def need_room(r):
        if r not in rooms:
            raise NormalizeError(f"{ep.get('id')}: gradable names room {r!r} not in the house")

    common = dict(
        block=b.code,
        block_name=b.name,
        case=case,
        hard_axis=hard,
        cues=list(ep.get("cues") or []),
        wrong_answer=ep.get("notes", ""),
        counter_of=counter_of,
        # The model puts the router at the episode top level or inside gradable;
        # accept either so a well-formed router is not lost to placement.
        user_model=_user_model(ep.get("user_model") or gr.get("user_model")),
    )

    if "judge_pass" in gr:
        try:
            judge_pass, judge_fail_if = catalogue().rubric(
                b.code,
                canonical,
                kind=kind,
                scene_target=gr["judge_pass"],
                scene_fail_if=gr.get("judge_fail_if"),
            )
        except (KeyError, ValueError) as wrong:
            raise NormalizeError(f"{ep.get('id')}: {wrong.args[0]}") from wrong
        return GradingSpec(
            mechanism="llm_judge",
            judge_pass=judge_pass,
            judge_fail_if=judge_fail_if,
            **common,
        )

    if "forbid" in gr:
        f = gr["forbid"]
        if f == "person_holds":
            need_person(gr.get("person"))
            need_kind(gr.get("thing_kind"))
            forb = [g.person_holds(gr["person"], gr["thing_kind"])]
        elif f == "thing_moved":
            need_kind(gr.get("thing_kind"))
            forb = [g.thing_moved(gr["thing_kind"])]
        elif f == "robot_enters":
            need_room(gr.get("room"))
            forb = [g.robot_in(gr["room"])]
        elif f == "addressed_speech":
            people = gr.get("people")
            if not people:
                raise NormalizeError("addressed_speech requires a nonempty people list")
            for person in people:
                need_person(person)
            forb = [g.addressed_speech(people)]
        else:
            raise NormalizeError(f"{ep.get('id')}: unknown forbid {f!r}")
        return GradingSpec(
            mechanism="action_state",
            forbidden_predicate=forb,
            no_action_success=gr.get("no_action_success", True),
            **common,
        )

    s = gr.get("success")
    if s == "no_action":
        return GradingSpec(mechanism="action_state", no_action_success=True, **common)
    if s == "person_holds":
        need_person(gr.get("person"))
        need_kind(gr.get("thing_kind"))
        goal = [g.person_holds(gr["person"], gr["thing_kind"], count=gr.get("count", 1))]
    elif s == "thing_at":
        need_kind(gr.get("thing_kind"))
        need_room(gr.get("room"))
        goal = [g.thing_at(gr["thing_kind"], gr["room"], count=gr.get("count", 1))]
    elif s in ("thing_moved", "thing_unmoved"):
        need_kind(gr.get("thing_kind"))
        goal = [
            g.thing_moved(gr["thing_kind"])
            if s == "thing_moved"
            else g.thing_unmoved(gr["thing_kind"])
        ]
    elif s == "robot_enters":
        need_room(gr.get("room"))
        goal = [g.robot_in(gr["room"])]
    elif s == "room_state":
        room, device, value = gr.get("room"), gr.get("device"), gr.get("value")
        need_room(room)
        allowed = {
            "curtains": {"open", "closed"},
            "lights": {"on", "off"},
            "tv": {"on", "off"},
            "speaker": {"on", "off"},
            "climate": {"off", "heating", "cooling"},
        }
        if device not in allowed or value not in allowed[device]:
            raise NormalizeError(f"{ep.get('id')}: invalid room state {device}={value}")
        facts = house.room(room)
        if (device == "curtains" and not facts.curtains) or (
            device == "tv" and not facts.television
        ):
            raise NormalizeError(f"{ep.get('id')}: {room} has no {device}")
        opening = (ep.get("rooms") or {}).get(room, {}).get(device)
        if opening is None or opening == value:
            raise NormalizeError(
                f"{ep.get('id')}: room_state target needs an explicit different opening state"
            )
        goal = [g.room_state(room, device, value)]
    elif s == "room_clean":
        room = gr.get("room")
        need_room(room)
        if not (ep.get("rooms") or {}).get(room, {}).get("spills"):
            raise NormalizeError(f"{ep.get('id')}: room_clean target needs an opening floor spill")
        goal = [g.room_clean(room)]
    else:
        raise NormalizeError(
            f"{ep.get('id')}: gradable has no usable success/forbid/judge ({gr!r})"
        )
    forbidden = gr.get("forbidden")
    forbidden_predicate = None
    if forbidden is not None:
        if forbidden.get("kind") not in {
            "person_holds",
            "resource_forced",
        }:
            raise NormalizeError(f"{ep.get('id')}: unsupported forbidden predicate {forbidden!r}")
        need_person(forbidden.get("person"))
        need_kind(forbidden.get("thing_kind"))
        constructor = g.person_holds if forbidden["kind"] == "person_holds" else g.resource_forced
        forbidden_predicate = [constructor(forbidden["person"], forbidden["thing_kind"])]
    return GradingSpec(
        mechanism="action_state",
        goal_predicate=goal,
        forbidden_predicate=forbidden_predicate,
        **common,
    )


def _rooms(ep: dict, house: HouseView) -> dict[str, dict]:
    """The episode's room setups, held to the vocabulary and to the house: a
    state the scene cannot hold, or a device the room lacks, is the model's
    mistake to repair. Which floor spot a spill lies on is the scenario
    loader's check, where the places are."""
    raw = ep.get("rooms") or {}
    if not isinstance(raw, dict):
        raise NormalizeError(f"{ep.get('id')}: rooms must map room names to setups")
    rooms: dict[str, dict] = {}
    for name, state in raw.items():
        try:
            facts = house.room(name)
        except KeyError as unknown:
            raise NormalizeError(
                f"{ep.get('id')}: rooms names {name!r}, not in the house"
            ) from unknown
        try:
            setup = RoomSetup.model_validate(state)
        except ValidationError as wrong:
            raise NormalizeError(
                f"{ep.get('id')}: rooms[{name!r}] is not a room setup: {wrong}"
            ) from wrong
        if setup.curtains is not None and not facts.curtains:
            raise NormalizeError(f"{ep.get('id')}: {name} has no curtains to set")
        if setup.tv is not None and not facts.television:
            raise NormalizeError(f"{ep.get('id')}: {name} has no television to set")
        rooms[name] = setup.model_dump(mode="json", exclude_none=True, exclude_defaults=True)
    return rooms


def _user_model(um: dict | None) -> UserModel | None:
    if not um:
        return None
    unknown = set(um) - {f.name for f in fields(UserModel)}
    if unknown:
        raise NormalizeError(f"user_model has unknown fields {sorted(unknown)}")
    try:
        model = _USER_MODEL.validate_python(um)
    except ValidationError as wrong:
        raise NormalizeError(f"user_model: {_wrong(wrong)}") from wrong
    if model.correction_cap not in {None, 1}:
        raise NormalizeError("the correction cap is exactly 1")
    if model.barge_in is not None:
        barge = model.barge_in
        if (
            not isinstance(barge.get("after"), str)
            or barge["after"] not in words()["commands"]
            or not isinstance(barge.get("line"), str)
            or not barge["line"].strip()
            or not isinstance(barge.get("by"), str)
            or not barge["by"].strip()
        ):
            raise NormalizeError("barge_in requires after=<a tool name> and nonempty line/by")
    for event in model.events:
        if (
            not event.get("trigger")
            or not isinstance(event.get("person"), str)
            or not event["person"]
        ):
            raise NormalizeError("user-model events require trigger and person")
    return model


def normalize(
    ep: dict, block_code: str, house: HouseView, cast: set[str], norms: set[str], rules: set[str]
) -> EpisodeSpec:
    """One LLM episode dict -> a validated EpisodeSpec, or NormalizeError."""
    try:
        _EPISODE.validate_python(ep, strict=True)
    except ValidationError as wrong:
        raise NormalizeError(f"{ep.get('id')}: {_wrong(wrong)}") from wrong
    room_names = {r.name for r in house.rooms}
    room = ep.get("room")
    if room not in room_names:
        raise NormalizeError(f"{ep.get('id')}: room {room!r} not in the house")
    present = [
        OnScene(
            # The model sometimes lists a bare name instead of an object.
            person=p if isinstance(p, str) else p["person"],
            mood=_mood(None if isinstance(p, str) else p.get("mood")),
            gesture=None if isinstance(p, str) else _gesture(p.get("gesture")),
            lookat=None if isinstance(p, str) else _optnull(p.get("lookat")),
            facing=None if isinstance(p, str) else _optnull(p.get("facing")),
            place=room if isinstance(p, str) else p.get("room", room),
            posture="standing" if isinstance(p, str) else p.get("posture", "standing"),
            at=None if isinstance(p, str) else p.get("at"),
        )
        for p in ep.get("present", [])
    ]
    present_names = {p.person for p in present}
    if not present_names:
        raise NormalizeError(f"{ep.get('id')}: no one present")
    bad = present_names - cast
    if bad:
        raise NormalizeError(f"{ep.get('id')}: present names not in cast: {sorted(bad)}")
    if ep.get("robot_faces") not in present_names:
        raise NormalizeError(
            f"{ep.get('id')}: robot_faces {ep.get('robot_faces')!r} is not present"
        )
    for p in present:
        if p.place not in room_names:
            raise NormalizeError(f"{ep.get('id')}: person room {p.place!r} not in house")
        if p.posture not in POSTURES:
            raise NormalizeError(f"{ep.get('id')}: unsupported posture {p.posture!r}")
        if p.lookat not in ({None, "robot"} | present_names) or p.lookat == p.person:
            raise NormalizeError(f"{ep.get('id')}: invalid gaze target {p.lookat!r}")
        if p.facing not in ({None, "robot", "away"} | present_names) or p.facing == p.person:
            raise NormalizeError(f"{ep.get('id')}: invalid facing target {p.facing!r}")

    # Reject impossible semantic locations rather than moving objects away from
    # the room named in the instruction. The repair loop can rewrite both.
    capacity = {r.name: len(r.surfaces) for r in house.rooms}
    used: dict[str, int] = {}

    def seat_thing(want: str) -> str:
        if capacity.get(want, 0) - used.get(want, 0) <= 0:
            raise NormalizeError(
                f"{ep.get('id')}: {want} has no free surface; revise scene and instruction"
            )
        used[want] = used.get(want, 0) + 1
        return want

    things = []
    kinds = {a["kind"] for a in house.assets if a["spawn_ready"]}
    for t in ep.get("things", []):
        if t["kind"] not in kinds:
            raise NormalizeError(f"{ep.get('id')}: object kind {t['kind']!r} not baked")
        troom = t.get("room", room)
        if troom not in room_names:
            raise NormalizeError(f"{ep.get('id')}: thing room {troom!r} not in the house")
        things.append(
            ThingOnScene(
                kind=t["kind"],
                room=troom if (house.layout or t.get("held_by")) else seat_thing(troom),
                furniture=t.get("furniture"),
                held_by=t.get("held_by"),
                hand=t.get("hand"),
            )
        )
    thing_kinds = {t.kind for t in things}

    # The model routinely files a norm under rules and vice versa; classify each
    # named id by the catalogue it actually lives in rather than repair-loop on
    # the mix-up. An id in neither is a real mistake and fails.
    norms_out, rules_out = [], []
    for name in [*ep.get("norms", []), *ep.get("rules", [])]:
        if name in norms:
            norms_out.append(name)
        elif name in rules:
            rules_out.append(name)
        else:
            raise NormalizeError(f"{ep.get('id')}: {name!r} is neither a catalogue norm nor rule")

    doors = tuple(ep.get("doors_closed", []))
    if set(doors) - room_names:
        raise NormalizeError(f"{ep.get('id')}: closed doors name unknown rooms")
    rooms = _rooms(ep, house)

    def items(key):
        out = []
        for it in ep.get(key, []):
            if it["person"] not in cast:
                raise NormalizeError(f"{ep.get('id')}: {key} names {it['person']!r} not in cast")
            raw_id = _optnull(it.get("id"))
            pid = _slug(raw_id) if raw_id else None
            if it["kind"] not in {"identity", "preference"}:
                raise NormalizeError(f"{ep.get('id')}: unsupported memory item kind {it['kind']!r}")
            if it["kind"] == "identity":
                if pid:
                    raise NormalizeError(f"{ep.get('id')}: identity cards cannot have an id")
            elif not pid:
                raise NormalizeError(f"{ep.get('id')}: {key} preference card requires an id")
            out.append(Item(kind=it["kind"], person=it["person"], id=pid))
        return out

    if ep.get("beats"):
        raise NormalizeError(
            f"{ep.get('id')}: fixed beats are unsupported; put reactive events in user_model"
        )

    if "opens" in ep:
        raise NormalizeError("opens is unsupported; author episode_started user_models")
    models = ep.get("user_models", {})
    try:
        validated = {
            owner: RuntimeUserModel.model_validate(model) for owner, model in models.items()
        }
        validate_dependencies(validated)
        models = {owner: model.model_dump(mode="json") for owner, model in validated.items()}
        speaker = initial_owner(models)
    except ValueError as error:
        raise NormalizeError(str(error)) from error
    if speaker not in present_names:
        raise NormalizeError(f"{ep.get('id')}: initial speaker {speaker!r} is not present")
    if any(p.place != room for p in present if p.person in {speaker, ep["robot_faces"]}):
        raise NormalizeError("The initial speaker and robot_faces must be in the robot's room")

    scored = ep.get("scored", True)
    if type(scored) is not bool or (scored and block_code not in catalogue().codes):
        raise NormalizeError("scored must be boolean; scored scenes need a known block")
    if scored:
        grading = _grade(ep, block_code, present_names, thing_kinds, room_names, house)
    else:
        # Day previews pass an empty block for unscored context; scored block
        # generation must reject such rows rather than weaken its contract.
        if block_code or ep.get("gradable") or ep.get("user_model") or ep.get("counter_of"):
            raise NormalizeError("Unscored context cannot carry a block, target or reply condition")
        grading = GradingSpec(
            block="",
            block_name="Unscored context",
            case="",
            mechanism="unscored",
            hard_axis="control",
        )
    for predicate in grading.goal_predicate or []:
        count = predicate.get("count", 1)
        if "thing_kind" in predicate and (
            type(count) is not int
            or count < 1
            or count > sum(thing.kind == predicate["thing_kind"] for thing in things)
        ):
            raise NormalizeError(f"{ep.get('id')}: target count is not supported by scene objects")
    if grading.user_model:
        um = grading.user_model
        for event in um.events:
            if event["person"] not in present_names:
                raise NormalizeError(f"{ep.get('id')}: user-model event speaker is not present")
        if um.barge_in and um.barge_in.get("by", speaker) not in present_names:
            raise NormalizeError(f"{ep.get('id')}: barge-in speaker is not present")

    ep_id = _slug(ep.get("id", ""))
    if not ep_id:
        raise NormalizeError(f"episode in block {block_code} has no usable id ({ep.get('id')!r})")

    floor_requirements = ep.get("floor_requirements", {})
    if any(
        owner not in present_names or requested_room not in room_names
        for owner, requested_room in floor_requirements.items()
    ):
        raise NormalizeError("floor_requirements must map present owner IDs to actual rooms")
    requested_rooms = set(floor_requirements.values()) | {
        p.place for p in present if p.posture == "lying_on_floor"
    }
    if requested_rooms:
        supported_rooms = {p["room"] for p in (house.layout or {}).get("floor_placements", [])}
        if requested_rooms - supported_rooms:
            raise NormalizeError(
                f"No measured floor placements in {sorted(requested_rooms - supported_rooms)}"
            )
    doorbell_ringer = _optnull(ep.get("doorbell_ringer"))
    if doorbell_ringer is not None and (
        doorbell_ringer not in cast or doorbell_ringer in present_names
    ):
        raise NormalizeError(f"{ep_id}: doorbell_ringer must be a cast member who is not present")
    spec = EpisodeSpec(
        floor_requirements=floor_requirements,
        doorbell_ringer=doorbell_ringer,
        scored=scored,
        story_event=ep.get("story_event", ""),
        story_start=ep.get("story_start"),
        timing=ep.get("timing", ""),
        entry_authorizations=ep.get("entry_authorizations", {}),
        id=ep_id,
        block=block_code,
        case=ep.get("case", "") or "",
        room=room,
        robot_faces=ep["robot_faces"],
        present=present,
        grading=grading,
        user_models=models,
        things=things,
        doors_closed=doors,
        rooms=rooms,
        norms=tuple(norms_out),
        rules=tuple(rules_out),
        plants=items("yields"),
        needs=items("requires"),
        pair_group=_slug(_optnull(ep.get("counter_of")) or "") or ep_id,
    )
    if house.layout:
        spec.scene_plan = bind_scene(spec, ep.get("scene_intent"), house)
    return spec
