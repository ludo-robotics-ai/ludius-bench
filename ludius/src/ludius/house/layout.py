"""A generator's immutable inventory of a measured, furnished house.

This does not invent geometry or claim that a pictured window is operable.
The offline fixture audit owns door/window evidence; missing evidence is a
failed preparation requirement, never permission to invent scene state.
"""

import hashlib
import json
import math

from ludius.house.body import MANIPULATION_REACH_M
from ludius.house.spec import INTERACTION_VARIANTS, HouseSpec
from ludius.house.store import BakedHouse
from ludius.spots import ENTRANCE, split_spot, spot_name


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def snapshot(house: BakedHouse) -> dict:
    root = house.blend.parent
    objects = house.objects
    nav = house.nav
    # Fixture evidence is an independently versioned offline measurement. Old
    # bakes can be inspected, but cannot pass the new readiness contract.
    fixture_path = root / "fixtures.json"
    fixtures = json.loads(fixture_path.read_text()) if fixture_path.is_file() else None
    files = {
        n: digest(root / n) for n in ("scene.blend", "places.json", "objects.json", "nav.json")
    }
    if fixtures is not None:
        if fixtures.get("schema_version") != 1:
            raise ValueError("Unsupported fixture audit schema")
        if (
            fixtures.get("house_key") != house.spec.key
            or fixtures.get("blend_sha256") != files["scene.blend"]
        ):
            raise ValueError("Fixture evidence belongs to different house geometry")
        files["fixtures.json"] = digest(fixture_path)
    rooms = {}
    for room in house.places.rooms:
        floors = room.of_kind("floor")
        surfaces = []
        for spot in room.of_kind("surface"):
            card = objects.card(spot.source)
            surfaces.append(
                {
                    "anchor": spot.name,
                    "furniture": spot.source,
                    "furniture_kind": card.kind,
                    "at": spot.at,
                    "clear_m": spot.clear_m,
                    "approaches": [
                        a.name
                        for a in floors
                        if math.dist(a.at[:2], spot.at[:2]) <= MANIPULATION_REACH_M
                        and nav.sees(spot_name(room.name, a.name), spot_name(room.name, spot.name))
                    ],
                }
            )
        rooms[room.name] = {
            "area_m2": room.floor_area_m2,
            "floors": [a.model_dump() for a in floors],
            "surfaces": surfaces,
            "seats": [a.model_dump() for a in room.of_kind("seat")],
            "furniture": [c.model_dump() for c in objects.cards if c.room == room.name],
            "fixtures": fixtures["rooms"].get(room.name) if fixtures else None,
        }
    links = set()
    for edge in nav.edges:
        a, b = split_spot(edge.a)[0], split_spot(edge.b)[0]
        if a != b:
            links.add(tuple(sorted((a, b))))
    result = {
        "schema_version": 1,
        "house_key": house.spec.key,
        "fixed_for": "entire_week",
        "requirements": {
            "living_room_sofa": isinstance(house.spec, HouseSpec)
            and house.spec.variant == "twobed-interaction-v2",
            # The interaction bake puts a window on every exterior wall that
            # fits one; an editor house's windows are its author's.
            "windows_where_feasible": isinstance(house.spec, HouseSpec)
            and house.spec.variant in INTERACTION_VARIANTS,
        },
        "artifact_sha256": files,
        "rooms": rooms,
        "room_links": sorted(links),
        "door_bindings": fixtures["door_bindings"] if fixtures else [],
    }
    if house.floor_placements is not None:
        result["floor_placements"] = [
            {"key": p.key, "avatar": p.avatar, "room": p.room, "start_anchor": p.start_anchor}
            for p in house.floor_placements.placements
        ]
        files["floor_placements.json"] = digest(root / "floor_placements.json")
    result["layout_id"] = hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()
    result["issues"] = readiness_issues(result)
    return result


def readiness_issues(layout: dict) -> list[str]:
    issues = []
    for door in layout.get("door_bindings", []):
        if not door["rooms"] or not door["open_verified"] or not door["closed_verified"]:
            issues.append(f"{door['source']}: unverified door binding")
    for name, room in layout["rooms"].items():
        # The entrance is where a visitor waits: nothing is set down there and
        # no scene looks out of it, so it needs no surface and no window. Its
        # door leaf is checked with every other room's below.
        entrance = name == ENTRANCE
        if not entrance and not any(s["approaches"] and s["clear_m"] > 0 for s in room["surfaces"]):
            issues.append(f"{name}: add furniture with a reachable pick/place surface and rebake")
        if layout.get("requirements", {}).get("living_room_sofa") and name.startswith(
            "living-room"
        ):
            sofas = {c["id"] for c in room["furniture"] if c["kind"] == "sofa"}
            if not sofas or len([s for s in room["seats"] if s["source"] in sofas]) < 2:
                issues.append(f"{name}: add a real sofa with at least two measured sitting anchors")
        fixtures = room["fixtures"]
        if not fixtures:
            issues.append(f"{name}: door operation and exterior-window feasibility are unverified")
            continue
        open_connection = any(
            c.get("walkable_verified") and c.get("source") and c.get("crossing_edges")
            for c in fixtures.get("open_connections", [])
        )
        if (not fixtures.get("doors") and not open_connection) or not all(
            d.get("open_verified") and d.get("closed_verified") and d.get("source")
            for d in fixtures.get("doors", [])
        ):
            issues.append(f"{name}: needs a verified door or a measured open connection")
        if entrance or not layout.get("requirements", {}).get("windows_where_feasible"):
            continue
        if fixtures.get("window_feasible") is True and not fixtures.get("windows"):
            issues.append(f"{name}: an exterior window is feasible but missing")
        if fixtures.get("window_feasible") is not True and not fixtures.get("window_exception"):
            issues.append(f"{name}: missing geometric evidence for the window exception")
    return issues


def require_ready(layout: dict) -> None:
    issues = readiness_issues(layout)
    if issues:
        raise ValueError("House preparation failed before LLM generation:\n" + "\n".join(issues))
