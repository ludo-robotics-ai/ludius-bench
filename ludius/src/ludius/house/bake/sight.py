"""Real mesh rays over the baked obstacles, and the sight table they measure."""

from __future__ import annotations

from ludius.house.body import ROBOT_EYE_M, SIGHT_AIM_RISE
from ludius.house.objects import card_sight_samples
from ludius.house.places import Places
from ludius.spots import spot_name

# A ray stops this short of its aim point, so the target's own geometry — the
# counter lip under a surface spot, the card's own panels — never reads as the
# thing blocking it.
SIGHT_EPS_M = 0.05


class Rays:
    """Real mesh rays over the baked obstacles — the renderer's geometry,
    asked yes/no. Numpy prunes by bounding box so 600 spots x 1000 targets
    stays in seconds; only boxes the segment enters get a BVH cast."""

    def __init__(self, every) -> None:
        import numpy as np

        self._np = np
        self._objects = [(o.name, tree) for o, tree, _box in every]
        self._lo = np.array([[box[0].x, box[0].y, box[0].z] for _o, _t, box in every])
        self._hi = np.array([[box[1].x, box[1].y, box[1].z] for _o, _t, box in every])

    def clear(self, origin, point, skip: frozenset = frozenset()) -> bool:
        """No obstacle cuts the segment, ignoring the names in `skip`."""
        from mathutils import Vector

        np = self._np
        o = np.array(origin)
        d = np.array(point) - o
        length = float(np.linalg.norm(d))
        # Anything within the epsilon of the eye is trivially seen — and a
        # shorter segment would hand ray_cast a negative distance, whose
        # behaviour is undefined and at best a silent "no hit".
        if length <= SIGHT_EPS_M:
            return True
        # Slab test per axis, vectorised over every box at once.
        with np.errstate(divide="ignore", invalid="ignore"):
            t0 = (self._lo - o) / d
            t1 = (self._hi - o) / d
        near = np.fmin(t0, t1)
        far = np.fmax(t0, t1)
        # An axis the segment does not move along: inside the slab or a miss.
        flat = np.abs(d) < 1e-12
        inside = (o >= self._lo) & (o <= self._hi)
        near = np.where(flat, np.where(inside, -np.inf, np.inf), near)
        far = np.where(flat, np.where(inside, np.inf, -np.inf), far)
        enter = near.max(axis=1)
        exit_ = far.min(axis=1)
        hits = np.nonzero((enter <= exit_) & (exit_ >= 0.0) & (enter <= 1.0))[0]

        direction = Vector((d[0], d[1], d[2])) / length
        start = Vector(origin)
        for i in hits:
            name, tree = self._objects[i]
            if name in skip:
                continue
            hit = tree.ray_cast(start, direction, length - SIGHT_EPS_M)
            if hit is not None and hit[0] is not None:
                return False
        return True


def sightlines(
    places: Places, cards, rays: Rays
) -> tuple[dict[str, set[str]], dict[str, dict[str, int]]]:
    """The sight table: from every floor spot, which anchors and cards a real
    ray reaches. Anchors are aimed at by kind (`SIGHT_AIM_RISE`); a card is
    seen when any of six sample points on its box is — centre, top centre and
    the four top corners pulled in a fifth — with its own geometry never
    counting as the thing in the way. This is what fixes both halves of the
    height-field's failure: walls block (a wall is somebody's mesh now), and a
    dining table no longer hides behind its own top.
    """
    aimed: list[tuple[str, tuple[float, float, float], frozenset]] = []
    for room in places.rooms:
        for a in room.anchors:
            aim = (a.at[0], a.at[1], a.at[2] + SIGHT_AIM_RISE[a.kind])
            skip = frozenset({a.source}) if a.source else frozenset()
            aimed.append((spot_name(room.name, a.name), aim, skip))

    sampled = [(card.id, card_sight_samples(card), frozenset({card.id})) for card in cards]

    sees: dict[str, set[str]] = {}
    clear_samples: dict[str, dict[str, int]] = {}
    for room in places.rooms:
        for spot in room.of_kind("floor"):
            eye = (spot.at[0], spot.at[1], spot.at[2] + ROBOT_EYE_M)
            seen: set[str] = set()
            for key, aim, skip in aimed:
                if rays.clear(eye, aim, skip):
                    seen.add(key)
            row = {}
            for key, samples, skip in sampled:
                mask = sum(
                    1 << i for i, sample in enumerate(samples) if rays.clear(eye, sample, skip)
                )
                row[key] = mask
                if mask:
                    seen.add(key)
            name = spot_name(room.name, spot.name)
            sees[name] = seen
            clear_samples[name] = row
    return sees, clear_samples
