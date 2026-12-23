"""Turns a triangle mesh into a voxel solid."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cached_property

import numpy as np
import trimesh
from scipy.ndimage import (
    binary_closing,
    binary_fill_holes,
    distance_transform_edt,
    generate_binary_structure,
)
from scipy.spatial import cKDTree

from ..config import VoxelConfig
from .crossings import LineCrossings
from .grid import VoxelGrid


@dataclass(frozen=True)
class Solid:
    """The voxels inside a mesh, and points on its surface about one voxel apart."""

    grid: VoxelGrid
    inside: np.ndarray
    surface: np.ndarray

    @cached_property
    def depth(self) -> np.ndarray:
        """Distance of every voxel to the nearest empty voxel, in voxels."""
        return distance_transform_edt(self.inside).astype(np.float32)

    @cached_property
    def _surface_tree(self) -> cKDTree:
        return cKDTree(self.surface)

    def radius(self, points: np.ndarray) -> np.ndarray:
        """Distance from points to the surface."""
        return self._surface_tree.query(points)[0]

    def contains(self, points: np.ndarray) -> np.ndarray:
        """Whether the voxels around points belong to the solid."""
        indices = np.rint(self.grid.to_indices(points)).astype(int)
        return self.inside[tuple(indices.T)]

    def without_base(self, fraction: float, axis: int) -> Solid:
        """The solid without the lowest ``fraction`` of its height along ``axis``."""
        inside = self.inside.copy()
        n_layers = round(fraction * (inside.shape[axis] - 2))
        np.moveaxis(inside, axis, 0)[: n_layers + 1] = False
        return replace(self, inside=inside)


class Voxelizer:
    """Finds the voxels whose centre is inside a mesh.

    We follow grid lines through the mesh and count how often each line enters and leaves it. One
    direction is enough for a closed mesh. If the mesh has holes, a line through a hole does not
    leave as often as it enters. We ignore such lines and let the lines along the three axes vote.
    """

    def __init__(self, config: VoxelConfig = VoxelConfig()) -> None:
        self._config = config

    def fill(self, mesh: trimesh.Trimesh, grid: VoxelGrid | None = None) -> Solid:
        """The solid enclosed by a mesh, on a grid that encloses it or on one made to fit."""
        if len(mesh.faces) == 0:
            raise ValueError("The mesh has no faces.")
        grid = grid or VoxelGrid.around(mesh, self._config.resolution)
        vertices = grid.to_indices(mesh.vertices)
        crossings = [LineCrossings.find(vertices, mesh.faces, axis) for axis in range(3)]
        closed = mesh.is_watertight
        votes = np.zeros(grid.shape, dtype=np.int8)
        for along_axis in crossings[:1] if closed else crossings:
            votes += along_axis.vote(grid.shape, mesh.is_winding_consistent)
        inside = self._close_gaps(votes > 0)
        if not closed:
            inside = binary_fill_holes(inside)
        surface = np.concatenate([along_axis.on_boundary(inside) for along_axis in crossings])
        solid = Solid(grid, inside, grid.to_world(surface))
        if self._config.clip_base > 0:
            up = self._config.up
            axis = "xyz".index(up) if up else int(np.argmax(mesh.extents))
            solid = solid.without_base(self._config.clip_base, axis)
        return solid

    def _close_gaps(self, inside: np.ndarray) -> np.ndarray:
        iterations = self._config.closing_iterations
        if iterations == 0:
            return inside
        margin = iterations + 1
        structure = generate_binary_structure(3, 2)
        closed = binary_closing(np.pad(inside, margin), structure, iterations)
        return closed[(slice(margin, -margin),) * 3]
