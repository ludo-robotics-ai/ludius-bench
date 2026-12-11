"""One supine recipe shared by offline measurement and rendering."""

from __future__ import annotations

import math

import bpy
from mathutils import Matrix, Vector

from ludius.simulator.render.person.body import face_towards, pose_standing


def evaluated_geometry(mesh):
    evaluated = mesh.evaluated_get(bpy.context.evaluated_depsgraph_get())
    data = evaluated.to_mesh()
    data.calc_loop_triangles()
    vertices = [evaluated.matrix_world @ vertex.co for vertex in data.vertices]
    triangles = [tuple(triangle.vertices) for triangle in data.loop_triangles]
    evaluated.to_mesh_clear()
    return vertices, triangles


def apply_floor_pose(rig, mesh, *, anchor=None, heading=None, rig_matrix=None):
    """Reset all bones, lower arms, then apply a measured transform or bake one."""
    if (anchor is None) != (heading is None) or ((rig_matrix is None) == (anchor is None)):
        raise ValueError("supply either rig_matrix or both anchor and heading")
    rig.matrix_world = Matrix.Diagonal((*rig.scale, 1.0))
    for bone in rig.pose.bones:
        bone.matrix_basis = Matrix.Identity(4)
    bpy.context.view_layer.update()
    pose_standing(rig, out=0.0)
    if rig_matrix is not None:
        rig.matrix_world = Matrix(rig_matrix)
    else:
        forward = Vector((heading[0], heading[1], 0))
        if forward.length < 1e-6:
            raise ValueError("floor heading must be nonzero")
        forward.normalize()
        face_towards(rig, forward)
        right = forward.cross(Vector((0, 0, 1))).normalized()
        rig.matrix_world = Matrix.Rotation(math.pi / 2, 4, right) @ rig.matrix_world
        rig.location = Vector(anchor)
        bpy.context.view_layer.update()
        vertices, _ = evaluated_geometry(mesh)
        rig.location.z += anchor[2] - min(v.z for v in vertices)
    bpy.context.view_layer.update()
    bones = rig.pose.bones
    head = rig.matrix_world @ bones["Bip01 Head"].head
    eyes = rig.matrix_world @ ((bones["Bip01 LEye"].head + bones["Bip01 REye"].head) / 2)
    if eyes.z <= head.z:
        raise ValueError("floor pose must be supine: eyes must be above the head bone")
    return evaluated_geometry(mesh)
