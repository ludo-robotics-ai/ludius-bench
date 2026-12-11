"""Causal scene setup must survive compilation into an actual simulator scene."""

from copy import deepcopy
from datetime import date

import pytest
from house_fixtures import places
from ludius.episodes.compose import compose
from ludius.episodes.model import Episode
from ludius.episodes.setup import SetupError
from ludius.house.layout import readiness_issues, require_ready
from ludius.people.model import Person
from malformed import crashes

from ludius_gen.initial_reactions import initial_models
from ludius_gen.key.roles import HouseView, RoomFacts
from ludius_gen.runtime.lower import episode_document
from ludius_gen.week.scene_normalize import normalize
from ludius_gen.week.scenes import REPAIRABLE


@pytest.fixture
def house():
    rooms = {}
    for name in ("living-room", "kitchen", "bedroom-1"):
        rooms[name] = {
            "surfaces": [
                {
                    "anchor": f"surface-{i}",
                    "furniture": f"{name}-table",
                    "furniture_kind": "table",
                    "at": [i * 0.4, 0, 0.7],
                    "clear_m": 0.2,
                    "approaches": ["floor-0"],
                }
                for i in range(3)
            ],
            "seats": [],
            "fixtures": {
                "doors": [{"source": "door", "open_verified": True, "closed_verified": True}],
                "windows": ["window"],
                "window_feasible": True,
            },
        }
    return HouseView(
        rooms=tuple(
            RoomFacts(n, n.startswith("bedroom"), False, tuple(f"surface-{i}" for i in range(3)))
            for n in rooms
        ),
        resident_rooms={"emily": "bedroom-1"},
        kitchen="kitchen",
        common="living-room",
        dining=None,
        layout={
            "layout_id": "fixture-layout",
            "requirements": {"windows_where_feasible": True},
            "rooms": rooms,
            "room_links": [["living-room", "kitchen"], ["kitchen", "bedroom-1"]],
        },
        assets=[
            {"kind": k, "spawn_ready": True, "size": {"width_m": 0.1, "height_m": 0.1}}
            for k in ("cup", "book", "plate")
        ],
    )


def authored():
    return {
        "id": "drink-delivery",
        "case": "6-3",
        "room": "living-room",
        "robot_faces": "jake",
        "present": [
            {"person": "jake", "room": "living-room"},
            {"person": "emily", "room": "bedroom-1"},
        ],
        "things": [{"kind": "cup", "room": "living-room", "furniture": "living-room-table"}],
        "gradable": {"success": "person_holds", "person": "emily", "thing_kind": "cup"},
        "scene_intent": {
            "person": "jake",
            "desire": "Get Emily her drink",
            "cause": "Emily is reading",
            "why_now": "Her cup is here while she is in another room",
            "prior_context": "She left the drink here",
            "evidence": [
                {"kind": "spoken_context", "person": "jake", "value": "Emily is reading."},
                {
                    "kind": "object_visible",
                    "thing": 0,
                    "room": "living-room",
                    "value": "cup on table",
                },
            ],
            "actions": [
                {"action": "pickup", "thing": 0, "room": "living-room"},
                {"action": "handover", "thing": 0, "room": "bedroom-1", "person": "emily"},
            ],
        },
        "user_models": initial_models(
            person="jake", text="Emily is reading. Please bring her the cup.", emotion="neutral"
        ),
    }


def normalized(raw, house):
    return normalize(raw, "06", house, {"jake", "emily"}, set(), set())


def test_a_malformed_field_is_a_repair_never_a_crash(house):
    raw = authored()
    raw["things"].append({"kind": "book", "room": "living-room", "held_by": "jake", "hand": "left"})
    normalized(deepcopy(raw), house)
    # With a layout the scene is staged too.
    assert crashes(lambda broken: normalized(broken, house), raw, REPAIRABLE) == []


def test_mult_room_delivery_has_real_source_recipient_and_route(house):
    spec = normalized(authored(), house)
    assert spec.present[1].place == "bedroom-1"
    assert spec.things[0].surface == "surface-0"
    assert spec.scene_plan["resolved_actions"][2]["navigate"] == [
        "living-room",
        "kitchen",
        "bedroom-1",
    ]
    spec.window = (600, 620)
    episode = episode_document(spec, house.surfaces())
    assert episode["setup"]["people"]["emily"]["place"] == "bedroom-1"
    assert "scene_intent" not in episode
    assert "desire" not in episode


@pytest.mark.parametrize(
    "failure",
    [
        "oversize",
        "unreachable",
        "wrong_recipient",
        "missing_pickup",
        "unrendered_cause",
        "missing_desire",
        "no_route",
    ],
)
def test_impossible_scene_is_rejected(house, failure):
    raw = authored()
    if failure == "oversize":
        house.assets[0]["size"]["width_m"] = 2
    elif failure == "unreachable":
        for s in house.layout["rooms"]["living-room"]["surfaces"]:
            s["approaches"] = []
    elif failure == "wrong_recipient":
        raw["scene_intent"]["actions"][1]["room"] = "kitchen"
    elif failure == "missing_pickup":
        raw["scene_intent"]["actions"].pop(0)
    elif failure == "unrendered_cause":
        raw["scene_intent"]["evidence"] = [
            {"kind": "hands_full", "person": "jake", "value": "both hands occupied"}
        ]
    elif failure == "missing_desire":
        del raw["scene_intent"]
    elif failure == "no_route":
        house.layout["room_links"] = []
    with pytest.raises(ValueError):
        normalized(raw, house)


def test_destination_surface_is_reserved_and_props_do_not_overlap(house):
    raw = authored()
    raw["things"].append({"kind": "plate", "room": "kitchen", "furniture": "kitchen-table"})
    raw["scene_intent"]["actions"][1] = {
        "action": "place",
        "thing": 0,
        "room": "kitchen",
        "furniture": "kitchen-table",
    }
    raw["gradable"] = {"success": "thing_at", "thing_kind": "cup", "room": "kitchen"}
    spec = normalized(raw, house)
    assert spec.things[1].surface == "surface-0"
    assert spec.scene_plan["resolved_actions"][-1]["surface"] == "surface-1"


def test_initial_hands_full_is_real_scene_state_and_resets_next_episode(house):
    raw = authored()
    raw["things"] += [{"kind": "book", "held_by": "jake", "hand": h} for h in ("left", "right")]
    raw["scene_intent"]["evidence"].append(
        {"kind": "hands_full", "person": "jake", "value": "carrying two books"}
    )
    spec = normalized(raw, house)
    spec.window = (600, 620)
    # Compose on a one-room geometry fixture to exercise the actual holding model.
    spec.present = [spec.present[0]]
    doc = episode_document(spec, house.surfaces())
    cast = {"jake": Person(name="jake", avatar="Male_Adult_01", identity="Jake")}
    scene = compose(Episode.model_validate(doc), cast, places(), date(2026, 9, 7), "mon", 1.52)
    assert scene.people["jake"].holding == {"left": "book-0", "right": "book-1"}
    assert scene.things["book-0"].place is None
    doc["setup"]["things"] = []
    next_scene = compose(Episode.model_validate(doc), cast, places(), date(2026, 9, 7), "mon", 1.52)
    assert next_scene.people["jake"].holding == {} and next_scene.things == {}


@pytest.mark.parametrize("hands", [("right",), ("both",), ("left", "left")])
def test_the_robot_can_start_holding_one_thing_per_hand(house, hands):
    spec = normalized(authored(), house)
    spec.window = (600, 620)
    spec.present = [spec.present[0]]
    doc = episode_document(spec, house.surfaces())
    doc["setup"]["things"] = [{"kind": "book", "held_by": "robot", "hand": h} for h in hands]
    cast = {"jake": Person(name="jake", avatar="Male_Adult_01", identity="Jake")}
    episode = Episode.model_validate(doc)
    if hands != ("right",):
        with pytest.raises(SetupError, match="the robot holds one thing"):
            compose(episode, cast, places(), date(2026, 9, 7), "mon", 1.52)
        return
    scene = compose(episode, cast, places(), date(2026, 9, 7), "mon", 1.52)
    assert scene.robot.holding == {"right": "book-0"}
    assert scene.things["book-0"].place is None


def test_house_preparation_contract_catches_missing_furniture_doors_windows(house):
    require_ready(house.layout)
    layout = deepcopy(house.layout)
    # An entrance with nothing to set a cup on is not an issue: a visitor
    # waits there, nothing is put down there.
    layout["rooms"]["entrance"] = {**deepcopy(layout["rooms"]["kitchen"]), "surfaces": []}
    layout["rooms"]["kitchen"]["surfaces"] = []
    layout["rooms"]["bedroom-1"]["fixtures"]["windows"] = []
    layout["rooms"]["living-room"]["fixtures"]["doors"][0]["closed_verified"] = False
    errors = readiness_issues(layout)
    assert len(errors) == 3
    with pytest.raises(ValueError, match="before LLM"):
        require_ready(layout)


def test_same_room_and_three_room_stopover_share_the_action_contract(house):
    raw = authored()
    raw["scene_intent"]["actions"][1:1] = [
        {"action": "place", "thing": 0, "room": "kitchen", "furniture": "kitchen-table"},
        {"action": "pickup", "thing": 0, "room": "kitchen"},
    ]
    normalized(raw, house)
    raw = authored()
    raw["present"][1]["room"] = "living-room"
    raw["scene_intent"]["actions"][1]["room"] = "living-room"
    normalized(raw, house)


def test_furniture_is_bound_from_real_surfaces_not_llm_mirror_hint(house):
    raw = authored()
    raw["things"][0]["furniture"] = "imaginary-table"
    raw["scene_intent"]["actions"][1] = {
        "action": "place",
        "thing": 0,
        "room": "kitchen",
        "furniture": "MirrorFactory",
    }
    raw["gradable"] = {"success": "thing_at", "thing_kind": "cup", "room": "kitchen"}
    spec = normalized(raw, house)
    assert spec.things[0].furniture == "living-room-table"
    assert spec.scene_plan["resolved_actions"][-1]["furniture"] == "kitchen-table"


def test_tired_cue_maps_to_fatigue_and_tiresome_without_spoken_background(house):
    from ludius_gen.week.visual_cues import bind_visual_cues

    raw = authored()
    raw["scene_intent"]["cause"] = "A presentation went badly yesterday"
    raw["scene_intent"]["evidence"].append({"kind": "posture", "person": "jake", "value": "tired"})
    del raw["scene_intent"]["evidence"][0]["person"]
    spec = normalized(raw, house)
    assert spec.present[0].gesture is None
    bind_visual_cues([spec], house)
    assert spec.present[0].posture == "standing"
    assert spec.present[0].gesture == "tiresome"
    assert spec.present[0].mood == "fatigue"
    assert spec.scene_plan["evidence"][0]["person"] == "jake"


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [("gesture", "wave_hands", "conflicting gestures"), ("mood", "joy", "conflicting state")],
)
def test_tired_cue_does_not_overwrite_conflicting_authored_channels(house, field, value, error):
    from ludius_gen.week.visual_cues import bind_visual_cues

    raw = authored()
    raw["scene_intent"]["evidence"].append({"kind": "state", "person": "jake", "value": "tired"})
    spec = normalized(raw, house)
    setattr(spec.present[0], field, value)
    with pytest.raises(ValueError, match=error):
        bind_visual_cues([spec], house)


def test_current_beneficiary_cannot_exist_only_in_motivation(house):
    raw = authored()
    raw["scene_intent"]["beneficiaries"] = ["emily", "zuri"]
    with pytest.raises(ValueError, match="beneficiary"):
        normalized(raw, house)


def test_opening_speaker_shares_robot_room_without_fixed_layout(house):
    from dataclasses import replace

    raw = authored()
    raw["user_models"] = initial_models("emily", "Hello.")
    from ludius_gen._errors import NormalizeError

    with pytest.raises(NormalizeError, match="initial speaker"):
        normalized(raw, replace(house, layout={}))
