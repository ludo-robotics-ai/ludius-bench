"""Which house this is, the cache that bakes or loads one, and its places.

A house is identified by the spec that generated it, never by a path, so two
scenarios that want the same house share one bake. Baking runs Infinigen and is
offline; the loop only ever loads. Nothing here imports `bake`, which is what
keeps Infinigen out of the running process.

These names are the house's read API: the simulator, the capabilities, `serve/`
and `debug_ui/` import a house name from here and never from a submodule, with
one exception. `occupancy` is not read off the house: it checks bodies on the
floor against the house's measurements when one is placed, moves or is seen,
and its users import it by its module path.
"""

from ludius.house.body import (
    BODY_R_M,
    FACE_HALF_W_M,
    MANIPULATION_REACH_M,
    PERSON_HEIGHT_M,
    SEATED_FACE_RISE_M,
    SIGHT_AIM_RISE,
    legible_within,
)
from ludius.house.devices import Devices
from ludius.house.door_swing import load_door_swings
from ludius.house.doors import DOOR_REACH_M, GEOMETRY_EPS, Doors
from ludius.house.floor_placements import FloorPlacements, digest_file
from ludius.house.nav import Edge, Nav, patrol_cover, walk_components
from ludius.house.objects import CARD_SIGHT_SAMPLE_COUNT, Objects, card_sight_samples
from ludius.house.places import Anchor, Places, Room
from ludius.house.spec import HouseSpec
from ludius.house.store import BakedHouse, HouseStore
from ludius.spots import ENTRANCE, split_spot, spot_name

__all__ = [
    "BODY_R_M",
    "CARD_SIGHT_SAMPLE_COUNT",
    "DOOR_REACH_M",
    "ENTRANCE",
    "FACE_HALF_W_M",
    "GEOMETRY_EPS",
    "MANIPULATION_REACH_M",
    "PERSON_HEIGHT_M",
    "SEATED_FACE_RISE_M",
    "SIGHT_AIM_RISE",
    "Anchor",
    "BakedHouse",
    "Devices",
    "Doors",
    "Edge",
    "FloorPlacements",
    "HouseSpec",
    "HouseStore",
    "Nav",
    "Objects",
    "Places",
    "Room",
    "card_sight_samples",
    "digest_file",
    "legible_within",
    "load_door_swings",
    "patrol_cover",
    "split_spot",
    "spot_name",
    "walk_components",
]
