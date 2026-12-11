"""Explicitly synthetic floor geometry for runtime contract tests."""

from ludius.house.body import ROBOT_EYE_M, SIGHT_AIM_RISE
from ludius.house.floor_placements import FloorPlacement, FloorPlacements, person_head_endpoint


def placements(*, visible=True, door_bounds=None):
    pose = FloorPlacement(
        key="hall/fall-0",
        room="hall",
        start_anchor="floor-0",
        avatar="Female_Adult_01",
        rig_matrix=((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)),
        bounds_min=(-0.5, -0.05, 0.01),
        bounds_max=(0.65, 0.3, 0.35),
        head=(0.6, 0.125, 0.25),
        body_points=((0.6, 0.125, 0.25), (0, 0.125, 0.2)),
        floor_z=0,
        contact_vertices=4,
        minimum_gap_m=0.01,
    )
    points = {f"hall/floor-{i}": (0.125 + 0.5 * i, 0.125, ROBOT_EYE_M) for i in range(4)}
    points.update(
        {
            person_head_endpoint(key): (point[0], point[1], SIGHT_AIM_RISE["floor"])
            for key, point in tuple(points.items())
        }
    )
    points[pose.key] = pose.head
    return FloorPlacements(
        house_key="k",
        house_digest="a",
        places_digest="b",
        pose_digest="c",
        avatar_digests={pose.avatar: "d"},
        placements=(pose,),
        points=points,
        visibility={
            "|".join(sorted((key, pose.key))): visible for key in points if key != pose.key
        },
        body_samples={
            key + "|" + pose.key: 3 if visible else 0 for key in points if key != pose.key
        },
        door_bounds={} if door_bounds is None else door_bounds,
    )
