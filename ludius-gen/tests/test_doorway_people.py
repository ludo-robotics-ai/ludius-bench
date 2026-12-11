"""The generator offers the doorway blockades the runtime enforces."""

from house_fixtures import doorway_world, leaf
from test_user_model_author import fixture_inputs

from ludius_gen.runtime.user_model_author import interaction_manifest


def test_generator_candidates_match_runtime_including_actual_anchor_posture(tmp_path):
    world, scene = doorway_world(tmp_path)
    inputs = fixture_inputs()
    inputs.update(places=world.places, doors=world.doors)
    manifest = interaction_manifest(**inputs)
    candidates = {
        door["id"]: door["blocking_anchors"] for door in manifest["scene_catalogue"]["doors"]
    }
    assert candidates == world.doors.blocking_anchors(world.places)
    assert candidates[leaf().id] == ("hallway/floor-3",)
    for room in world.places.rooms:
        for anchor in room.of_kind("floor"):
            placed = scene.model_copy(
                update={
                    "people": {
                        "emily": scene.people["emily"].model_copy(
                            update={"place": room.name, "at": anchor.name}
                        )
                    }
                }
            )
            assert (len(world.navigation(placed).edges) < len(world.nav.edges)) == any(
                f"{room.name}/{anchor.name}" in spots for spots in candidates.values()
            )
