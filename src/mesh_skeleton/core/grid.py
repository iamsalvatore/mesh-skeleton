"""A regular voxel grid."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import trimesh


@dataclass(frozen=True)
class VoxelGrid:
    """A regular grid of cubic voxels. Voxel ``i`` has its centre at ``origin + (i + 0.5) * size``."""

    origin: np.ndarray
    size: float
    shape: tuple[int, int, int]

    @classmethod
    def around(cls, mesh: trimesh.Trimesh, resolution: int) -> VoxelGrid:
        """Grid with ``resolution`` voxels along the longest side, and one empty voxel around it."""
        size = float(mesh.extents.max()) / resolution
        shape = np.ceil(mesh.extents / size - 1e-9).astype(int) + 2
        return cls(mesh.bounds[0] - size, size, tuple(int(n) for n in shape))

    def to_world(self, indices: np.ndarray) -> np.ndarray:
        return self.origin + (indices + 0.5) * self.size

    def to_indices(self, points: np.ndarray) -> np.ndarray:
        """Fractional indices, whole numbers at the voxel centres."""
        return (points - self.origin) / self.size - 0.5

    @property
    def diagonal(self) -> float:
        """Length of the diagonal, without the empty voxels around the mesh."""
        return float(np.linalg.norm(np.array(self.shape) - 2)) * self.size
