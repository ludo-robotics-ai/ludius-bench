"""One card per fixed piece of furniture: its word, its room, its box and
what stands beside it."""

from __future__ import annotations

import math
import re
import sys

from ludius.house.bake.anchors import SEAT_FACTORIES
from ludius.house.bake.mesh import DOOR_FACTORIES, _local_box, on_floor
from ludius.house.bake.surfaces import SURFACE_FACTORIES
from ludius.house.objects import FurnitureCard, Objects
from ludius.house.spec import EditorHouseSpec, HouseSpec

# The human word per factory — what the matcher compares a sentence against,
# because `TVStandFactory` is not a word anybody says. Closed, and complete by
# force: a factory with no word here crashes the bake, since a piece without a
# word could never be asked for and nobody would be told.
KIND_WORDS: dict[str, str] = {
    "BasketBaseFactory": "basket",
    "SpiderPlantFactory": "potted plant",
    "BookColumnFactory": "books",
    "BookStackFactory": "books",
    "CeilingLightFactory": "ceiling light",
    "CellShelfFactory": "shelf",
    "DeskLampFactory": "lamp",
    "GlassPanelDoorFactory": "door",
    "KitchenCabinetFactory": "kitchen cabinet",
    "LargePlantContainerFactory": "potted plant",
    "LargeShelfFactory": "shelf",
    "MirrorFactory": "mirror",
    "MonitorFactory": "monitor",
    "NatureShelfTrinketsFactory": "trinkets",
    "PanelDoorFactory": "door",
    "LouverDoorFactory": "door",
    "WindowedDoorFactory": "door",
    "RugFactory": "rug",
    "SideTableFactory": "side table",
    "SimpleDeskFactory": "desk",
    "SingleCabinetFactory": "cabinet",
    "SofaFactory": "sofa",
    "TVStandFactory": "tv stand",
    "WallArtFactory": "picture",
    "WindowFactory": "window",
    "ChairFactory": "chair",
    "BedFactory": "bed",
    "StoolFactory": "stool",
    "ArmChairFactory": "armchair",
    # The fullhouse solve brought the rest of the catalogue with it.
    "BathtubFactory": "bathtub",
    "BeverageFridgeFactory": "fridge",
    "BlanketFactory": "blanket",
    "BottleFactory": "bottle",
    "BowlFactory": "bowl",
    "CanFactory": "can",
    "ChopsticksFactory": "chopsticks",
    # Infinigen's creature factories, placed indoors as decor: a person seeing
    # one says statue, not species.
    "CarnivoreFactory": "animal statue",
    "HerbivoreFactory": "animal statue",
    "BoxComforterFactory": "comforter",
    "ComforterFactory": "comforter",
    "FloorLampFactory": "lamp",
    "FoodBagFactory": "food bag",
    "FoodBoxFactory": "food box",
    "HardwareFactory": "wall fixture",
    "JarFactory": "jar",
    "KitchenSpaceFactory": "kitchen counter",
    "MattressFactory": "mattress",
    "OvenFactory": "oven",
    "PillowFactory": "pillow",
    "PlantContainerFactory": "potted plant",
    "PointLampFactory": "lamp",
    "PotFactory": "pot",
    "SimpleBookcaseFactory": "bookcase",
    "StandingSinkFactory": "sink",
    "TableDiningFactory": "dining table",
    "ToiletFactory": "toilet",
    "TowelFactory": "towel",
    "WineglassFactory": "wineglass",
    # The editor's furnished houses (ten-homes-editor-20260913) place these.
    "BarChairFactory": "bar stool",
    "BathroomSinkFactory": "washbasin",
    "BookFactory": "book",
    "BoxFactory": "box",
    "CabinetFactory": "cabinet",
    "CoffeeTableFactory": "coffee table",
    "CupFactory": "cup",
    "ForkFactory": "fork",
    "FruitFactory": "fruit",
    "KitchenIslandFactory": "kitchen island",
    "KnifeFactory": "knife",
    "OfficeChairFactory": "office chair",
    "PanFactory": "pan",
    "PepperGrinderFactory": "pepper grinder",
    "PlantPotFactory": "plant pot",
    "PlateFactory": "plate",
    "PlateOnRackBaseFactory": "dish rack",
    "RefrigeratorFactory": "fridge",
    "SinkFactory": "sink",
    "SnakePlantFactory": "potted plant",
    "SoapDispenserFactory": "soap dispenser",
    "SpoonFactory": "spoon",
    "TapFactory": "tap",
    "ToasterFactory": "toaster",
    "VaseFactory": "vase",
    "DishwasherFactory": "dishwasher",
    "FruitContainerFactory": "fruit bowl",
    "MicrowaveFactory": "microwave",
    "SpatulaFactory": "spatula",
    "TVFactory": "television",
}
FACTORY_NAME = re.compile(r"^(?P<factory>[A-Za-z]+Factory)")

# Complete relative to every factory the bake gives a role (seats, surfaces,
# doors), and checked at import so the gap is found before a twenty-minute
# bake, not after.
_worded = set(KIND_WORDS)
_named = set(SEAT_FACTORIES) | set(SURFACE_FACTORIES) | set(DOOR_FACTORIES)
if _named - _worded:
    raise RuntimeError(f"factories with a role but no word: {sorted(_named - _worded)}")


# Two pieces whose boxes come within this of each other, in one room, are
# "beside" each other — a relation the matcher can hand a sentence like "the
# lamp beside the sofa". Edge to edge, because two centres a room apart can
# belong to touching furniture.
BESIDE_M = 0.5

# A piece whose box comes within this of a wall is "against" it. The walls in
# the shipped house are 0.10 m of the room boundary; anything nearer than a
# body's width is against the wall for a sentence's purposes.
AGAINST_WALL_M = 0.15


def _gap(a: FurnitureCard, b: FurnitureCard) -> float:
    """Edge-to-edge distance between two boxes, in all three dimensions.

    Three, not two: a ceiling light and the rug under it overlap in x and y
    and are a room's height apart, and "beside" is a word about standing next
    to something.
    """
    dx = max(a.box_lo[0] - b.box_hi[0], b.box_lo[0] - a.box_hi[0], 0.0)
    dy = max(a.box_lo[1] - b.box_hi[1], b.box_lo[1] - a.box_hi[1], 0.0)
    dz = max(a.box_lo[2] - b.box_hi[2], b.box_lo[2] - a.box_hi[2], 0.0)
    return math.hypot(dx, dy, dz)


def xy_reach(tris, point: tuple[float, float]) -> float:
    """How far a point is from a floor, as the true distance to its triangles.

    Zero inside. Outside, the nearest point of a triangle is on one of its
    edges — measuring to vertices instead systematically overestimates along a
    wall's middle, which is exactly where the wall-mounted pieces sit whose
    room this decides, and can hand a window to whichever room has the nearer
    corner.
    """
    px, py = point
    best = math.inf
    for tri in tris:
        d1 = _side(tri[0], tri[1], point)
        d2 = _side(tri[1], tri[2], point)
        d3 = _side(tri[2], tri[0], point)
        if (d1 >= 0 and d2 >= 0 and d3 >= 0) or (d1 <= 0 and d2 <= 0 and d3 <= 0):
            return 0.0
        for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
            best = min(best, _to_segment(a, b, px, py))
    return best


def _side(a, b, p) -> float:
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


def _to_segment(a, b, px: float, py: float) -> float:
    ax, ay, bx, by = a[0], a[1], b[0], b[1]
    dx, dy = bx - ax, by - ay
    length_sq = dx * dx + dy * dy
    t = (
        0.0
        if length_sq == 0.0
        else max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / length_sq))
    )
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def beside(cards: tuple[FurnitureCard, ...]) -> dict[str, tuple[str, ...]]:
    """Who stands near whom, per card — symmetric, sorted, within one room.

    One room, because two boxes back to back through a wall are centimetres
    apart and a room apart, and "beside" is a within-the-room word.
    """
    near: dict[str, list[str]] = {c.id: [] for c in cards}
    ordered = sorted(cards, key=lambda c: c.id)
    for i, a in enumerate(ordered):
        for b in ordered[i + 1 :]:
            if a.room == b.room and _gap(a, b) <= BESIDE_M:
                near[a.id].append(b.id)
                near[b.id].append(a.id)
    return {id_: tuple(sorted(ids)) for id_, ids in near.items()}


def infinigen_word(obj) -> str:
    """The word for a piece Infinigen named: its factory, looked up."""
    matched = FACTORY_NAME.match(obj.name)
    if matched is None:
        # Not a vocabulary gap: the name does not follow the pattern the
        # lookup reads, and "add the word" would point at the wrong fix.
        sys.exit(
            f"ERROR: {obj.name} does not start with <SomethingFactory>, so its "
            "word cannot be looked up"
        )
    if matched.group("factory") not in KIND_WORDS:
        sys.exit(
            f"ERROR: {obj.name} has no word in KIND_WORDS — a piece without a word "
            "could never be asked for, and nobody would be told. Add the word."
        )
    return KIND_WORDS[matched.group("factory")]


def furniture_cards(
    named_floors, furniture, walls, spec: HouseSpec | EditorHouseSpec, word_of
) -> Objects:
    """One card per fixed piece: its box, its word, its room, its relations.

    The room is the floor that contains the piece's centre, and for a piece
    mounted in or on a wall — a window, a mirror — whose centre is inside the
    wall itself, the floor nearest that centre. One rule, no second guess: a
    door between two rooms lands with whichever floor reaches nearer, and a tie
    breaks on room name.
    """
    from mathutils import Vector

    cards: list[FurnitureCard] = []
    for obj, _tree, (lo, hi) in furniture:
        kind = word_of(obj)
        centre = ((lo.x + hi.x) / 2, (lo.y + hi.y) / 2)
        room = None
        nearest = math.inf
        for name, tris in sorted(named_floors.items()):
            if on_floor(tris, *centre):
                room, nearest = name, 0.0
                break
            reach = xy_reach([[(v.x, v.y) for v in tri] for tri in tris], centre)
            if reach < nearest:
                room, nearest = name, reach
        if obj.get("lutopia_room"):
            room = obj["lutopia_room"]
        # Probes on the piece's own side faces, in its own frame — the world
        # box is loose on anything rotated, and its face midpoints can sit in
        # empty air off the real surface. Same reasoning as the seat and
        # surface sampling (`anchors.py`, `surfaces.py`): Infinigen does not
        # place furniture square to the room.
        olo, ohi = _local_box(obj)
        omx, omy, omz = (olo.x + ohi.x) / 2, (olo.y + ohi.y) / 2, (olo.z + ohi.z) / 2
        probes = tuple(
            obj.matrix_world @ Vector(p)
            for p in (
                (olo.x, omy, omz),
                (ohi.x, omy, omz),
                (omx, olo.y, omz),
                (omx, ohi.y, omz),
                (olo.x, olo.y, omz),
                (olo.x, ohi.y, omz),
                (ohi.x, olo.y, omz),
                (ohi.x, ohi.y, omz),
            )
        )
        to_wall = math.inf
        for _wobj, wtree, _wbox in walls:
            for probe in probes:
                hit = wtree.find_nearest(probe, AGAINST_WALL_M * 2)
                if hit is not None and hit[0] is not None:
                    to_wall = min(to_wall, hit[3])
        cards.append(
            FurnitureCard(
                id=obj.name,
                kind=kind,
                room=room,
                box_lo=(round(lo.x, 4), round(lo.y, 4), round(lo.z, 4)),
                box_hi=(round(hi.x, 4), round(hi.y, 4), round(hi.z, 4)),
                against_wall=to_wall <= AGAINST_WALL_M,
            )
        )

    near = beside(tuple(cards))
    cards = [c.model_copy(update={"besides": near[c.id]}) for c in cards]
    cards.sort(key=lambda c: c.id)
    return Objects(house_key=spec.key, cards=tuple(cards))
