"""A four-link robot written to a temp directory, shared by the two robot tests.

The real G1 is a 30 MB download, so no test loads it. What the
downloaded robot has to be is checked by `tools/maintainer/fetch_hub.py assets` every time it
arrives, which is the only moment that can be checked.

This fixture exists to be the shapes that make the real one hard:

- **`head_link`'s frame sits at its parent's origin**, with the head geometry up
  inside the mesh. A camera mount read off the link frame lands at the hip.
- **two materials, one shared by two visuals**, so "one material per finish" is
  a claim with something to be wrong about.
- **a revolute joint with a declared limit** to exceed, and a fixed joint to be
  refused a value.
"""

from __future__ import annotations

from pathlib import Path

# The fixture body, in its own link frames.
TORSO_Z = (0.0, 0.40)
HEAD_Z = (0.40, 0.60)  # inside head_link, whose frame is at the torso's origin
FOOT_Z = (-0.05, 0.0)  # inside foot_link, whose frame is 0.5 m below the base
ANKLE_DROP = 0.5
LIMIT = 1.0

URDF = """<?xml version="1.0"?>
<robot name="fixture">
  <link name="base_link"/>
  <link name="torso_link">
    <visual><origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry><mesh filename="package://fixture/meshes/torso.stl"/></geometry>
      <material name="shell"><color rgba="0.7 0.7 0.7 1"/></material></visual>
  </link>
  <link name="head_link">
    <visual><origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry><mesh filename="package://fixture/meshes/head.stl"/></geometry>
      <material name="lens"><color rgba="0.2 0.2 0.2 1"/></material></visual>
  </link>
  <link name="foot_link">
    <visual><origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry><mesh filename="package://fixture/meshes/foot.stl"/></geometry>
      <material name="shell"><color rgba="0.7 0.7 0.7 1"/></material></visual>
  </link>
  <joint name="waist_joint" type="revolute">
    <origin xyz="0 0 0" rpy="0 0 0"/>
    <parent link="base_link"/><child link="torso_link"/>
    <axis xyz="0 1 0"/><limit lower="-1.0" upper="1.0" effort="1" velocity="1"/>
  </joint>
  <joint name="neck_joint" type="fixed">
    <origin xyz="0 0 0" rpy="0 0 0"/>
    <parent link="torso_link"/><child link="head_link"/>
  </joint>
  <joint name="ankle_joint" type="revolute">
    <origin xyz="0 0 -0.5" rpy="0 0 0"/>
    <parent link="base_link"/><child link="foot_link"/>
    <axis xyz="0 1 0"/><limit lower="-1.0" upper="1.0" effort="1" velocity="1"/>
  </joint>
</robot>
"""

FACES = ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3))


def write_box(path: Path, z_lo: float, z_hi: float, half: float = 0.1) -> None:
    """An ASCII STL box. Its vertices carry the offset, exactly as the G1's do."""
    corners = [
        (-half if i & 1 else half, -half if i & 2 else half, z_lo if i & 4 else z_hi)
        for i in range(8)
    ]
    out = ["solid box"]
    for a, b, c, d in FACES:
        for tri in ((a, b, c), (a, c, d)):
            out.append("facet normal 0 0 0\n  outer loop")
            out += [f"    vertex {corners[v][0]} {corners[v][1]} {corners[v][2]}" for v in tri]
            out.append("  endloop\nendfacet")
    out.append("endsolid box")
    path.write_text("\n".join(out))


def files(tmp_path: Path) -> tuple[Path, Path]:
    """The URDF and the mesh directory, written under `tmp_path`."""
    meshes = tmp_path / "meshes"
    meshes.mkdir()
    write_box(meshes / "torso.stl", *TORSO_Z)
    write_box(meshes / "head.stl", *HEAD_Z)
    write_box(meshes / "foot.stl", *FOOT_Z)
    urdf = tmp_path / "fixture.urdf"
    urdf.write_text(URDF)
    return urdf, meshes
