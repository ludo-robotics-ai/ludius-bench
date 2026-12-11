"""The robot's own body, and the 360° camera bolted to its head.

Blender holds no kinematic state. `ludius.urdf` computes every link's transform in
numpy and this module assigns it, so posing the same joints twice writes the
same matrices and nothing has to be reset between frames.

**The camera is 15 cm above the head mesh, not above the head link's frame.** On
the G1 those are 53 cm apart: `head_link`'s frame origin sits on the pelvis's,
and the head geometry is up inside the mesh. Reading the frame would put the
360° camera at hip height, raise nothing, and return a picture that looks like
something. So the offset is measured off the imported geometry, once, and
expressed in the link's frame — which is also what makes it lean with the waist
instead of sliding sideways.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix

from ludius import component
from ludius.simulator.render.config import FETCH_ASSETS
from ludius.urdf import Urdf, Visual

# Downloaded, not committed: a week fetch (or `tools/maintainer/fetch_hub.py assets`)
# fills `assets/` with the published assets, and the robot is one directory in it,
# beside the avatars, both versioned together, one version naming one
# set of bodies. `component.ASSETS` is the one place that
# computes where that tree sits, so a file move cannot leave the robot and the
# avatars reading different trees.
G1_ASSETS = component.ASSETS / "g1"
G1_MESHES = G1_ASSETS / "meshes"
G1_CAMERA_LINK = "head_link"
# How much clear air there is between the top of the head and the camera.
CAMERA_ABOVE_HEAD_M = 0.15


@dataclass(frozen=True)
class Shading:
    """How one part of a body takes the light.

    STL carries no material and a URDF colour carries no metallic and no
    roughness, so a colour on its own cannot say whether a shell is painted
    plastic or brushed metal. `name` is the Blender material's name and its
    identity: two visuals asking for one name must ask for the same finish.
    """

    name: str
    rgba: tuple[float, float, float, float]
    metallic: float
    roughness: float


# What the machine looks like, which is not what its description says. The URDF
# declares two colours, `white` on 42 visuals and `dark` on 7, and the split is
# not the product's: all sixteen Dex3 hand links are `white` in the file and
# black on the robot — seven finger links a side plus a palm, which is two more
# than the fourteen hand joints. So the hands are a rule of their own, and it
# earns its place by being wrong without it rather than by being tidy with it.
G1_SHELL = Shading("shell", (0.66, 0.67, 0.70, 1.0), metallic=0.85, roughness=0.25)
G1_DARK = Shading("dark", (0.045, 0.045, 0.05, 1.0), metallic=0.5, roughness=0.38)
# Matte, because the Dex3 hand is. A near-black surface in a lit room is not
# black pixels, so that this reads as black was measured rather than looked at.
G1_HAND = Shading("hand", (0.022, 0.022, 0.024, 1.0), metallic=0.0, roughness=0.72)
G1_BY_URDF_MATERIAL = {"white": G1_SHELL, "dark": G1_DARK}


def g1_shading(visual: Visual) -> Shading:
    """Silver body, black hands. A URDF material this robot does not have crashes.

    The colour is looked up first and then overridden, rather than short-circuited
    on the link name: the hand rule outranks what the description says, but it
    does not excuse the description from saying something this robot knows. Skip
    the lookup and a renamed material would be silently ignored on the sixteen
    hand links and refused on the other thirty-three.
    """
    declared = G1_BY_URDF_MATERIAL[visual.material]
    return G1_HAND if "_hand_" in visual.link else declared


def g1_urdf() -> Path:
    """The one URDF under the downloaded assets.

    Found rather than named, because `tools/maintainer/fetch_hub.py assets` finds it the same
    way and two spellings of "where is the URDF" is one too many — a re-export
    under a version-suffixed filename would otherwise pass the fetch and then
    fail here, telling somebody to run a download that already worked. What
    identifies this robot is not its filename but the 43 joints, 54 links and
    link heights the fetch checks. Exactly one, so there is never a question of
    which was drawn.
    """
    found = sorted(G1_ASSETS.glob("urdf/*.urdf"))
    if not found:
        raise FileNotFoundError(f"no urdf/*.urdf under {G1_ASSETS} — {FETCH_ASSETS}")
    if len(found) > 1:
        raise ValueError(f"{len(found)} URDFs under {G1_ASSETS}: {[p.name for p in found]}")
    return found[0]


def load_g1() -> RobotBody:
    """The G1, from the downloaded assets. Says how to get them if they are not
    there, because a missing 30 MB download is the first thing anybody hits."""
    return RobotBody(
        Urdf.load(g1_urdf()),
        G1_MESHES,
        camera_link=G1_CAMERA_LINK,
        camera_above_m=CAMERA_ABOVE_HEAD_M,
        shading=g1_shading,
    )


@dataclass(frozen=True)
class Placed:
    """Where the body ended up. `camera` is the mount frame, not the camera's
    own convention — an equirectangular camera's upright correction belongs to
    the module that knows it is equirectangular."""

    camera: Matrix
    height_m: float


@dataclass(frozen=True)
class _Piece:
    """One imported visual: its Blender object, its link, and its geometry.

    `verts` is every vertex in the link's frame, kept so that "the lowest point
    of the posed body" is a dot product rather than a walk over 300 000 Python
    objects per frame.
    """

    obj: object
    link: str
    local: np.ndarray
    verts: np.ndarray


class RobotBody:
    """One body, imported once, posed many times."""

    def __init__(
        self,
        urdf: Urdf,
        mesh_root: Path,
        camera_link: str,
        camera_above_m: float,
        shading: Callable[[Visual], Shading],
        prefix: str = "robot",
    ) -> None:
        self.urdf = urdf
        self.camera_link = camera_link
        if camera_link not in urdf.links:
            raise KeyError(f"no link {camera_link!r} to mount a camera on; have {len(urdf.links)}")

        self._materials: dict[str, tuple[Shading, object]] = {}
        self.pieces = tuple(
            self._import(visual, index, Path(mesh_root), shading(visual), prefix)
            for index, visual in enumerate(urdf.visuals)
        )

        top = max(
            (piece.verts[:, 2].max() for piece in self.pieces if piece.link == camera_link),
            default=None,
        )
        if top is None:
            raise KeyError(f"link {camera_link!r} carries no geometry to measure a height off")
        # In the link's frame, so it rotates with the link rather than sliding.
        self.mount = np.eye(4)
        self.mount[2, 3] = float(top) + camera_above_m

    def _material(self, finish: Shading):
        """One Principled BSDF per finish, made the first time one is asked for."""
        known = self._materials.get(finish.name)
        if known is not None:
            if known[0] != finish:
                # Otherwise the appearance would depend on which visual was
                # imported last, which is a picture nobody could reproduce.
                raise ValueError(
                    f"finish {finish.name!r} is {finish} here and {known[0]} elsewhere"
                )
            return known[1]
        material = bpy.data.materials.new(finish.name)
        material.use_nodes = True
        bsdf = next(n for n in material.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
        bsdf.inputs["Base Color"].default_value = finish.rgba
        bsdf.inputs["Metallic"].default_value = finish.metallic
        bsdf.inputs["Roughness"].default_value = finish.roughness
        self._materials[finish.name] = (finish, material)
        return material

    def _import(self, visual, index: int, mesh_root: Path, finish: Shading, prefix: str) -> _Piece:
        path = mesh_root / visual.mesh
        if not path.is_file():
            raise FileNotFoundError(
                f"{visual.mesh} is named by {visual.link!r} and is not in {mesh_root} — {FETCH_ASSETS}"
            )
        before = set(bpy.data.objects)
        bpy.ops.wm.stl_import(filepath=str(path))
        new = [o for o in bpy.data.objects if o not in before]
        if len(new) != 1:
            raise ValueError(f"{visual.mesh} imported as {len(new)} objects, wanted 1")
        obj = new[0]
        obj.name = f"{prefix}_{visual.link}_{index}"
        obj.data.materials.clear()
        obj.data.materials.append(self._material(finish))
        # The visual's own offset is folded in here so that posing is one matrix
        # multiply and the vertex cache is already in the link's frame.
        verts = np.array([(*vertex.co, 1.0) for vertex in obj.data.vertices]).T
        return _Piece(
            obj=obj,
            link=visual.link,
            local=visual.origin,
            verts=(visual.origin @ verts).T[:, :3],
        )

    def pose(
        self,
        joints: dict[str, float],
        floor_z: float,
        at_xy: tuple[float, float],
        yaw: float = 0.0,
    ) -> Placed:
        """Stand this body at `at_xy`, turned by `yaw`, lowest point on `floor_z`.

        The lift is worked out from the posed geometry rather than from a stated
        height, so a bent knee settles the body and takes the camera with it.
        """
        links = self.urdf.fk(joints)
        base = np.eye(4)
        base[:3, :3] = [
            [np.cos(yaw), -np.sin(yaw), 0.0],
            [np.sin(yaw), np.cos(yaw), 0.0],
            [0.0, 0.0, 1.0],
        ]
        base[0, 3], base[1, 3] = at_xy
        lowest = min(
            float((piece.verts @ links[piece.link][2, :3]).min() + links[piece.link][2, 3])
            for piece in self.pieces
        )
        base[2, 3] = floor_z - lowest

        for piece in self.pieces:
            piece.obj.matrix_world = Matrix((base @ links[piece.link] @ piece.local).tolist())

        camera = Matrix((base @ links[self.camera_link] @ self.mount).tolist())
        bpy.context.view_layer.update()
        return Placed(camera=camera, height_m=camera.translation.z - floor_z)
