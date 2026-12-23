"""Meshes with a known skeleton, shared by the tests."""

from __future__ import annotations

import numpy as np
import trimesh

from mesh_skeleton import CleaningConfig, PipelineConfig, SkeletonPipeline, VoxelConfig

CAPSULE_RADIUS = 0.3
TILT_ANGLE, TILT_AXIS = 0.7, (1, 2, 3)
TILT = trimesh.transformations.rotation_matrix(TILT_ANGLE, TILT_AXIS)[:3, :3]


def cylinder(radius: float, height: float, sections: int = 24) -> trimesh.Trimesh:
    """Cylinder along z, centred at the origin."""
    return trimesh.creation.cylinder(radius=radius, height=height, sections=sections)


def capsule() -> trimesh.Trimesh:
    """Capsule whose skeleton is the segment from z = -1 to z = 1."""
    mesh = trimesh.creation.capsule(height=2, radius=CAPSULE_RADIUS, count=[32, 32])
    mesh.apply_translation(-mesh.bounds.mean(axis=0))
    return mesh


def cross() -> trimesh.Trimesh:
    """Two overlapping rods, one along z and a shorter one along y."""
    upright, level = cylinder(0.1, 3, 32), cylinder(0.1, 2, 32)
    level.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
    return trimesh.util.concatenate([upright, level])


def torus() -> trimesh.Trimesh:
    return trimesh.creation.torus(1, 0.25, major_sections=64, minor_sections=32)


def moved(mesh: trimesh.Trimesh, offset) -> trimesh.Trimesh:
    mesh = mesh.copy()
    mesh.apply_translation(offset)
    return mesh


def tilted(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Copy of the mesh that is not aligned with the voxel grid."""
    mesh = mesh.copy()
    mesh.apply_transform(trimesh.transformations.rotation_matrix(TILT_ANGLE, TILT_AXIS))
    return mesh


def with_holes(mesh: trimesh.Trimesh, every: int) -> trimesh.Trimesh:
    """Copy of the mesh without every n-th triangle."""
    mesh = mesh.copy()
    mesh.update_faces(np.arange(len(mesh.faces)) % every != 0)
    return mesh


def extract(
    mesh: trimesh.Trimesh,
    resolution: int = 64,
    *,
    closing_iterations=0,
    clip_base=0.0,
    up=None,
    **cleaning,
):
    voxels = VoxelConfig(resolution, closing_iterations, clip_base, up)
    return SkeletonPipeline(PipelineConfig(voxels, CleaningConfig(**cleaning))).extract(mesh)
