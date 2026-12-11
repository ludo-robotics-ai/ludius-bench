from floor_fixtures import placements
from reaction_fixtures import errand_world, scene_with
from test_floor_occupancy import fallen

from ludius.simulator.perception import hearing_between


def test_floor_head_occlusion_does_not_block_same_room_hearing(tmp_path):
    scene = fallen(scene_with({}))
    world = errand_world(tmp_path).model_copy(
        update={"floor_placements": placements(visible=False)}
    )
    assert world.nav.sees("hall/floor-2", "hall/floor-0")
    for a, b in (("robot", "emily"), ("emily", "robot")):
        assert hearing_between(world, scene, a, b).audible
    world = world.model_copy(update={"floor_placements": placements()})
    assert hearing_between(world, scene, "robot", "emily").audible
    assert hearing_between(world, scene, "emily", "robot").audible
    located = world.whereabouts("emily", scene)
    assert located.key == "hall/fall-0"
    assert located.height_m < 0.5


def test_navigation_removes_paths_through_whole_floor_body(tmp_path):
    scene = fallen(scene_with({}))
    world = errand_world(tmp_path).model_copy(update={"floor_placements": placements()})
    assert world.nav.edges
    projected = world.navigation(scene)
    assert all("hall/floor-1" not in (e.a, e.b) for e in projected.edges)


def test_moveto_resolves_fallen_person_through_navigation(tmp_path):
    from test_fall_reactions import make

    sim = make(tmp_path)
    sim.advance(until=sim.scene.at)
    nav = sim.world.navigation(sim.scene)
    assert nav.sees("hall/floor-2", "hall/fall-0")
    cid = sim.issue("moveto", {"person": "emily"})
    while sim.scene.running:
        event = sim.advance()
    assert event.command_id == cid


def test_human_ray_occlusion_does_not_block_same_room_hearing(tmp_path):
    from ludius.house.floor_placements import person_head_endpoint
    from ludius.house.occupancy import actor_geometry, segment_hits

    scene = fallen(scene_with({}))
    other = scene_with({}).people["emily"].model_copy(update={"at": "floor-3"})
    scene = scene.model_copy(update={"people": {**scene.people, "other": other}})
    world = errand_world(tmp_path)
    catalog = placements()
    body = catalog.get("hall/fall-0")
    person = actor_geometry("other", scene, world.places, catalog)
    endpoint = person_head_endpoint(person.key)
    assert person.head == catalog.point(endpoint)
    # A thin obstruction intersects the higher human ray, but not the camera ray.
    lo = (1.148, 0.1, 0.9591853658536585)
    hi = (1.152, 0.15, 0.9791853658536586)
    assert segment_hits(person.head, body.head, lo, hi)
    assert not segment_hits(catalog.point(person.key), body.head, lo, hi)
    visibility = dict(catalog.visibility)
    visibility["|".join(sorted((endpoint, body.key)))] = False
    catalog = catalog.model_copy(update={"visibility": visibility})
    world = world.model_copy(update={"floor_placements": catalog})
    for source, target in (("emily", "other"), ("other", "emily")):
        assert hearing_between(world, scene, source, target).audible
