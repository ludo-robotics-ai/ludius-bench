"""A spot's name, `<room>/<kind>-<n>`, written and read back into its room and anchor."""

from __future__ import annotations

import re
from functools import cache

# What an anchor's name looks like, so that something which is not one can be
# told apart from a person's name without loading the house.
ANCHOR_NAME = re.compile(r"^[a-z]+-\d+$")

# A spot is an anchor with its room in front, `bedroom/floor-2`, because anchor
# names repeat per room and an edge or a cover has to name spots globally. The
# room part allows a digit so a disambiguated room (bedroom-1, bathroom-2, when a
# house has two of a kind) is a legal spot; the `/` keeps it from reaching into
# the anchor's own `<kind>-<n>`.
SPOT_NAME = re.compile(
    r"^(?P<room>[a-z][a-z0-9-]*)/(?P<anchor>" + ANCHOR_NAME.pattern[1:-1] + r")$"
)

# The open zone the bake's `partition_entrance` carves out of the room with the
# front door after the doors are measured. The cut runs through one open space,
# so a door on either side of it keeps spots on the other side. A door of that
# room keeps a spot inside the zone. A door whose approach fell inside the zone
# (whose room `Doors.rename_spots` renames to it) keeps a spot left in the room.
ENTRANCE = "entrance"


def spot_name(room: str, anchor: str) -> str:
    name = f"{room}/{anchor}"
    if not SPOT_NAME.match(name):
        raise ValueError(f"{name!r} is not <room>/<kind>-<n>")
    return name


# Cached: a house names a few hundred spots and the walk and hearing searches
# split them in their inner loops, where the match costs five times a partition.
@cache
def split_spot(spot: str) -> tuple[str, str]:
    """The room and the anchor a spot name joins."""
    match = SPOT_NAME.match(spot)
    if match is None:
        raise ValueError(f"{spot!r} is not <room>/<kind>-<n>")
    return match["room"], match["anchor"]
