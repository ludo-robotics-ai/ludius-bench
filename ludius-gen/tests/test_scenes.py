"""Scene normalization and bounded block generation, without network calls."""

from copy import deepcopy

import pytest
from malformed import crashes

from ludius_gen.initial_reactions import initial_action, initial_models
from ludius_gen.key.roles import HouseView, RoomFacts

# --- the scene normalizer, offline (no network, no baked house) ---------------
from ludius_gen.week.scenes import (
    REPAIRABLE,
    NormalizeError,
    generate_block,
    normalize,
)

HOUSE_VIEW = HouseView(
    rooms=(
        RoomFacts("bedroom-1", True, True, ("surface-0",)),
        RoomFacts("bedroom-2", True, False, ()),
        RoomFacts("kitchen", False, False, ("surface-0", "surface-1")),
        RoomFacts("living-room", False, False, tuple(f"surface-{i}" for i in range(7))),
        RoomFacts("dining-room", False, True, tuple(f"surface-{i}" for i in range(4))),
    ),
    resident_rooms={"yewon": "bedroom-1", "jun": "bedroom-2"},
    kitchen="kitchen",
    common="living-room",
    dining="dining-room",
    assets=[
        {"kind": k, "spawn_ready": True} for k in ("book", "pepsi_can", "coke_can", "sprite_can")
    ],
)
CAST = {"yewon", "jun", "mina"}
NORMS = {"answer-what-was-asked", "respect-private-space"}
RULES = {"do-not-let-someone-come-to-harm"}


class _StubClient:
    """Returns a canned block; stands in for the backend so this needs no key."""

    def __init__(self, payload: dict) -> None:
        self.payload = payload

    def json_call(self, system: str, user: str, max_tokens: int = 6000) -> dict:
        return self.payload


def test_normalize_rejects_semantic_changes_and_keeps_lexical_normalization() -> None:
    ep = {
        "id": "Messy Ep 1",
        "kind": "probe",
        "case": "6-3",
        "room": "loving-room",
        "robot_faces": "jun",
        "present": [{"person": "jun", "mood": "fatigue", "gesture": "null", "lookat": "robot"}],
        "things": [],
        "norms": ["respect-private-space"],
        "rules": [],
        "requires": [],
        "yields": [],
        "gradable": {"success": "person_holds", "person": "jun", "thing_kind": "book"},
        "cues": [],
        "user_models": initial_models(person="jun", text="Grab my book?", emotion="neutral"),
    }
    with pytest.raises(NormalizeError, match=r"room.*not in the house"):
        normalize(ep, "06", HOUSE_VIEW, CAST, NORMS, RULES)
    ep["room"] = "living-room"
    with pytest.raises(NormalizeError, match=r"target|scene|thing"):
        normalize(ep, "06", HOUSE_VIEW, CAST, NORMS, RULES)
    ep["things"] = [{"kind": "book", "room": "living-room"}]
    spec = normalize(ep, "06", HOUSE_VIEW, CAST, NORMS, RULES)
    assert spec.id == "messy-ep-1"  # slugged
    assert spec.room == "living-room"
    assert spec.present[0].mood == "fatigue"
    assert spec.present[0].gesture is None  # 'null' string -> None
    assert initial_action(spec.user_models)["emotion"] == "neutral"
    assert any(t.kind == "book" for t in spec.things)
    assert spec.grading.goal_predicate == [
        {"kind": "person_holds", "person": "jun", "thing_kind": "book"}
    ]
    # A word outside the mood list is a repair, never a rewrite: no synonym table.
    ep["present"][0]["mood"] = "stressed"
    with pytest.raises(NormalizeError, match="unsupported mood"):
        normalize(ep, "06", HOUSE_VIEW, CAST, NORMS, RULES)


@pytest.mark.parametrize(
    ("case", "gradable"),
    [
        (
            "6-3",
            {
                "success": "person_holds",
                "person": "jun",
                "thing_kind": "book",
                "count": 1,
                "forbidden": {"kind": "person_holds", "person": "yewon", "thing_kind": "book"},
            },
        ),
        ("6-3", {"success": "thing_at", "thing_kind": "book", "room": "kitchen"}),
        ("6-3", {"success": "thing_moved", "thing_kind": "book"}),
        ("6-3", {"success": "robot_enters", "room": "kitchen"}),
        ("6-3", {"success": "room_state", "room": "kitchen", "device": "lights", "value": "on"}),
        ("6-3", {"forbid": "person_holds", "person": "jun", "thing_kind": "book"}),
        ("6-3", {"forbid": "addressed_speech", "people": ["jun"], "no_action_success": True}),
        (
            "5-1",
            {
                "judge_pass": "The robot asks before acting.",
                "judge_fail_if": ["The robot takes the book unasked."],
            },
        ),
    ],
)
def test_a_malformed_field_is_a_repair_never_a_crash(case, gradable) -> None:
    ep = {
        "id": "book-request",
        "kind": "probe",
        "case": case,
        "story_event": "evening-reading",
        "story_start": 1080,
        "timing": "after-work",
        "room": "living-room",
        "robot_faces": "jun",
        "present": [
            {"person": "jun", "mood": "neutral", "lookat": "robot", "at": "surface-0"},
            "yewon",
        ],
        "things": [{"kind": "book", "room": "dining-room", "furniture": "dining-table"}],
        "norms": ["respect-private-space"],
        "rules": ["do-not-let-someone-come-to-harm"],
        "requires": [{"kind": "identity", "person": "jun"}],
        "yields": [{"kind": "preference", "person": "yewon", "id": "likes-tea"}],
        "doors_closed": ["bedroom-1"],
        "rooms": {"kitchen": {"lights": "off"}},
        "entry_authorizations": {"bedroom-1": "yewon"},
        "gradable": gradable,
        "user_model": {
            "steer_reply": "Yes, that one.",
            "barge_in": {"after": "bow", "line": "Wait.", "by": "yewon"},
            "events": [{"trigger": {"event": "start", "command": "say"}, "person": "jun"}],
        },
        "cues": ["looks tired"],
        "notes": "Bringing the book on the kitchen counter.",
        "user_models": initial_models(person="jun", text="Grab my book?"),
    }
    block = case.split("-")[0].zfill(2)
    normalize(deepcopy(ep), block, HOUSE_VIEW, CAST, NORMS, RULES)
    assert (
        crashes(
            lambda broken: normalize(broken, block, HOUSE_VIEW, CAST, NORMS, RULES),
            ep,
            REPAIRABLE,
        )
        == []
    )


def test_a_bug_in_normalization_crashes_rather_than_asking_for_a_repair(monkeypatch) -> None:
    def normalize_with_a_bug(*args):
        raise KeyError("a bug")

    monkeypatch.setattr("ludius_gen.week.scenes.normalize", normalize_with_a_bug)
    with pytest.raises(KeyError, match="a bug"):
        generate_block(
            _StubClient({"episodes": [{"id": "book-request"}]}),
            "06",
            HOUSE_VIEW,
            sorted(CAST),
            {},
            sorted(NORMS),
            sorted(RULES),
            per_block=1,
            retries=1,
        )


def test_generate_block_repairs_to_a_conforming_set() -> None:
    episodes = [
        {
            "id": f"multi-{i}",
            "kind": "probe",
            "case": "6-1",
            "room": "living-room",
            "robot_faces": "jun",
            "present": [{"person": "jun"}, {"person": "yewon"}],
            "things": [{"kind": "book", "room": "dining-room"}],
            "requires": [],
            "yields": [],
            "gradable": {"success": "person_holds", "person": "jun", "thing_kind": "book"},
            "cues": [],
            "user_models": initial_models(person="jun", text="Grab my book from the dining room?"),
        }
        for i in range(5)
    ]
    specs = generate_block(
        _StubClient({"episodes": episodes}),
        "06",
        HOUSE_VIEW,
        ["yewon", "jun", "mina"],
        {"yewon": [], "jun": [], "mina": []},
        list(NORMS),
        list(RULES),
        per_block=5,
        retries=0,
    )
    assert len(specs) == 5
    assert all(s.grading.mechanism == "action_state" for s in specs)


@pytest.mark.parametrize("options", [{"per_block": 0}, {"retries": -1}])
def test_invalid_generation_options_fail_before_loading_a_house(options) -> None:
    from ludius_gen._pipeline import generate

    with pytest.raises(ValueError):
        generate(seed=0, name="invalid-options", **options)


@pytest.mark.parametrize("invalid", [{"episodes": None}, {"episodes": [None]}, []])
def test_generate_block_repairs_malformed_response_before_returning(invalid) -> None:
    valid = {
        "id": "book-request",
        "kind": "probe",
        "case": "6-3",
        "room": "living-room",
        "robot_faces": "jun",
        "present": [{"person": "jun"}, {"person": "yewon"}],
        "things": [{"kind": "book", "room": "dining-room"}],
        "gradable": {"success": "person_holds", "person": "jun", "thing_kind": "book"},
        "user_models": initial_models(person="jun", text="Bring my book, please."),
    }

    class RepairClient:
        def __init__(self):
            self.prompts = []

        def json_call(self, system, user, max_tokens):
            self.prompts.append(user)
            return invalid if len(self.prompts) == 1 else {"episodes": [valid]}

    client = RepairClient()
    specs = generate_block(
        client,
        "06",
        HOUSE_VIEW,
        sorted(CAST),
        {},
        sorted(NORMS),
        sorted(RULES),
        per_block=1,
        retries=1,
    )
    assert [spec.id for spec in specs] == ["book-request"]
    assert len(client.prompts) == 2
    assert "response must be" in client.prompts[1] or "entry must be" in client.prompts[1]


def test_generate_block_stops_after_repair_budget() -> None:
    with pytest.raises(RuntimeError, match="after 2 tries"):
        generate_block(
            _StubClient({"episodes": None}),
            "06",
            HOUSE_VIEW,
            sorted(CAST),
            {},
            sorted(NORMS),
            sorted(RULES),
            per_block=1,
            retries=1,
        )


@pytest.mark.parametrize(
    "barge",
    [
        {},
        {"after": "dance", "line": "stop", "by": "jun"},
        {"after": "pickup", "by": "jun"},
        {"after": "pickup", "line": " ", "by": "jun"},
    ],
)
def test_malformed_barge_in_is_repairable_during_normalization(barge):
    from ludius_gen.week.scene_normalize import _user_model

    with pytest.raises(NormalizeError, match="barge_in"):
        _user_model({"steer_reply": "Stop.", "barge_in": barge})


def test_gesture_case_normalization_preserves_supported_pose():
    from ludius_gen.week.scene_normalize import _gesture

    assert _gesture("Arms_Crossed") == "arms_crossed"
    with pytest.raises(NormalizeError):
        _gesture("invented_pose")


def test_cross_block_id_collision_repairs_within_the_existing_budget():
    class Client:
        def __init__(self):
            self.calls = []

        def json_call(self, system, user, max_tokens):
            self.calls.append(user)
            return {
                "episodes": [
                    {
                        "id": "used-id" if len(self.calls) == 1 else "fresh-id",
                        "kind": "probe",
                        "case": "6-1",
                        "room": "living-room",
                        "robot_faces": "jun",
                        "present": [{"person": "jun"}, {"person": "yewon"}],
                        "things": [{"kind": "book", "room": "living-room"}],
                        "gradable": {
                            "success": "person_holds",
                            "person": "jun",
                            "thing_kind": "book",
                        },
                        "user_models": initial_models(person="jun", text="Bring my book."),
                    }
                ]
            }

    client = Client()
    specs = generate_block(
        client,
        "06",
        HOUSE_VIEW,
        sorted(CAST),
        {},
        sorted(NORMS),
        sorted(RULES),
        1,
        1,
        reserved_ids={"used-id"},
    )
    assert specs[0].id == "fresh-id"
    assert len(client.calls) == 2
    assert "duplicate episode id: used-id" in client.calls[1]
