"""A URDF, read once, and the arithmetic that poses it. No Blender in here.

This module names no robot. It knows links, joints, axes, limits, the meshes a
visual points at and the colour it declares — and it hands back world matrices.
Which URDF, where its meshes are and where a camera is bolted belong to the
module that knows the robot.

The split is what makes forward kinematics testable: the whole of it runs in the
one-second suite, with no 438 MB house open and no `bpy` session to hold. It is
also why Blender ends up holding no kinematic state at all — 54 matrices are
computed here and assigned there, so posing the same joints twice writes the
same numbers.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np


def _rpy(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """URDF's fixed-axis convention: Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )


def _homogeneous(xyz: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    m = np.eye(4)
    m[:3, :3] = rotation
    m[:3, 3] = xyz
    return m


def _about(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rodrigues. The axis is unit by construction — `_Joint` normalises it."""
    k = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    return np.eye(3) + np.sin(angle) * k + (1.0 - np.cos(angle)) * (k @ k)


def _origin_of(element: ET.Element | None) -> np.ndarray:
    """A URDF `<origin>`, or the identity when the element omits it."""
    if element is None:
        return np.eye(4)
    found = element.find("origin")
    if found is None:
        return np.eye(4)
    xyz = np.array([float(v) for v in found.get("xyz", "0 0 0").split()])
    rpy = [float(v) for v in found.get("rpy", "0 0 0").split()]
    return _homogeneous(xyz, _rpy(*rpy))


@dataclass(frozen=True)
class Visual:
    """One piece of geometry: which link carries it, offset, mesh and colour."""

    link: str
    mesh: str
    origin: np.ndarray
    material: str


@dataclass(frozen=True)
class _Joint:
    name: str
    parent: str
    child: str
    origin: np.ndarray
    axis: np.ndarray | None
    limit: tuple[float, float] | None


class Urdf:
    """One parsed description. Immutable once loaded, and `fk` is a pure read."""

    def __init__(
        self,
        links: tuple[str, ...],
        joints: tuple[_Joint, ...],
        revolute: tuple[str, ...],
        fixed: tuple[str, ...],
        visuals: tuple[Visual, ...],
        materials: dict[str, tuple[float, float, float, float]],
    ) -> None:
        self.links = links
        self.revolute = revolute
        self.fixed = fixed
        self.visuals = visuals
        self.materials = materials
        self._joints = joints
        self._by_name = {j.name: j for j in joints}
        parents = {j.parent for j in joints}
        children = {j.child for j in joints}
        roots = sorted(parents - children)
        if len(roots) != 1:
            raise ValueError(f"expected one root link, found {roots}")
        self.base = roots[0]
        # Ordered so that `fk` is a single pass: every joint's parent is already
        # placed by the time the joint is reached.
        self._order = self._toposort()

    @property
    def limits(self) -> dict[str, tuple[float, float]]:
        return {n: self._by_name[n].limit for n in self.revolute}  # type: ignore[misc]

    @property
    def mesh_names(self) -> tuple[str, ...]:
        return tuple(sorted({v.mesh for v in self.visuals}))

    @classmethod
    def load(cls, path: Path) -> Urdf:
        """Parse, and refuse anything this module cannot pose exactly."""
        root = ET.parse(path).getroot()

        links = tuple(el.get("name") for el in root.findall("link"))
        if any(name is None for name in links):
            raise ValueError(f"{path}: a <link> has no name")

        joints: list[_Joint] = []
        revolute: list[str] = []
        fixed: list[str] = []
        for el in root.findall("joint"):
            name, kind = el.get("name"), el.get("type")
            if name is None or kind is None:
                raise ValueError(f"{path}: a <joint> has no name or no type")
            axis_el, limit_el = el.find("axis"), el.find("limit")
            axis = None
            limit = None
            if kind == "revolute":
                if axis_el is None or limit_el is None:
                    raise ValueError(f"{path}: revolute joint {name!r} has no axis or no limit")
                raw = np.array([float(v) for v in axis_el.get("xyz", "").split()])
                length = float(np.linalg.norm(raw))
                if length == 0.0:
                    raise ValueError(f"{path}: joint {name!r} has a zero-length axis")
                axis = raw / length
                limit = (float(limit_el.get("lower")), float(limit_el.get("upper")))
                revolute.append(name)
            elif kind == "fixed":
                fixed.append(name)
            else:
                # Prismatic, continuous and planar are all posable and none of
                # them is here. Guessing at one would place geometry silently.
                raise ValueError(f"{path}: joint {name!r} is {kind!r}, which is not built")
            joints.append(
                _Joint(
                    name=name,
                    parent=el.find("parent").get("link"),
                    child=el.find("child").get("link"),
                    origin=_origin_of(el),
                    axis=axis,
                    limit=limit,
                )
            )

        visuals: list[Visual] = []
        materials: dict[str, tuple[float, float, float, float]] = {}
        for link_el in root.findall("link"):
            for visual_el in link_el.findall("visual"):
                mesh_el = visual_el.find("geometry/mesh")
                if mesh_el is None:
                    raise ValueError(
                        f"{path}: a visual on {link_el.get('name')!r} is not a mesh; "
                        "boxes and cylinders are not built"
                    )
                material_el = visual_el.find("material")
                colour_el = None if material_el is None else material_el.find("color")
                if material_el is None or material_el.get("name") is None:
                    raise ValueError(
                        f"{path}: a visual on {link_el.get('name')!r} declares no material"
                    )
                material = material_el.get("name")
                if colour_el is not None:
                    rgba = tuple(float(v) for v in colour_el.get("rgba", "").split())
                    if len(rgba) != 4:
                        raise ValueError(f"{path}: material {material!r} has no rgba")
                    if materials.setdefault(material, rgba) != rgba:
                        # Two colours under one name would make the appearance
                        # depend on which visual was read last.
                        raise ValueError(
                            f"{path}: material {material!r} is {rgba} here and "
                            f"{materials[material]} elsewhere"
                        )
                visuals.append(
                    Visual(
                        link=link_el.get("name"),
                        mesh=mesh_el.get("filename", "").replace("\\", "/").rsplit("/", 1)[-1],
                        origin=_origin_of(visual_el),
                        material=material,
                    )
                )
        undeclared = sorted({v.material for v in visuals} - set(materials))
        if undeclared:
            raise ValueError(f"{path}: materials named but never given a colour: {undeclared}")

        return cls(
            links,
            tuple(joints),
            tuple(revolute),
            tuple(fixed),
            visuals=tuple(visuals),
            materials=materials,
        )

    def _toposort(self) -> tuple[_Joint, ...]:
        placed = {self.base}
        order: list[_Joint] = []
        remaining = list(self._joints)
        while remaining:
            ready = [j for j in remaining if j.parent in placed]
            if not ready:
                stuck = sorted(j.name for j in remaining)
                raise ValueError(f"these joints hang off no reachable link: {stuck}")
            for joint in ready:
                if joint.child in placed:
                    raise ValueError(f"link {joint.child!r} is the child of two joints")
                placed.add(joint.child)
                order.append(joint)
                remaining.remove(joint)
        unreached = sorted(set(self.links) - placed)
        if unreached:
            raise ValueError(f"these links are in no joint's chain: {unreached}")
        return tuple(order)

    def fk(self, joints: Mapping[str, float]) -> dict[str, np.ndarray]:
        """Every link's transform relative to the base, for these joint values.

        Joints the caller does not name stay at the value the URDF declares,
        which is the pose the file says this robot is in — not a substituted
        default. That is what makes a request naming only the fourteen arm
        joints a complete description of a picture.
        """
        for name, value in joints.items():
            joint = self._by_name.get(name)
            if joint is None or joint.axis is None:
                raise KeyError(
                    f"{name!r} is not a revolute joint of this robot; it has {len(self.revolute)}"
                )
            lower, upper = joint.limit  # type: ignore[misc]
            if not lower <= value <= upper:
                raise ValueError(
                    f"{name!r} is {value:.4f} rad, outside its declared [{lower:.4f}, {upper:.4f}]"
                )

        world = {self.base: np.eye(4)}
        for joint in self._order:
            local = joint.origin
            if joint.axis is not None:
                angle = joints.get(joint.name, 0.0)
                if angle:
                    local = local @ _homogeneous(np.zeros(3), _about(joint.axis, angle))
            world[joint.child] = world[joint.parent] @ local
        return world
