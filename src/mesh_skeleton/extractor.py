"""The interface of version 1, kept so that existing code continues to work."""

from __future__ import annotations

import warnings
from pathlib import Path

import networkx as nx
import numpy as np
import trimesh

from .config import CleaningConfig, PipelineConfig, VoxelConfig
from .core.skeleton import Skeleton
from .pipeline import SkeletonPipeline


class SkeletonExtractor:
    """Wraps :class:`SkeletonPipeline` and its result in one object. New code should use those."""

    def __init__(
        self,
        mesh: trimesh.Trimesh,
        voxel_resolution: int = 256,
        closing_iterations: int | None = None,
    ) -> None:
        self.mesh = mesh
        self._voxels = VoxelConfig(voxel_resolution, closing_iterations or 0)
        self._skeleton = Skeleton.empty()

    def extract_skeleton(self, simplify: bool = True, clip_base: float = 0.0) -> np.ndarray:
        """Run the pipeline and return the node positions ``(N, 3)``."""
        voxels = VoxelConfig(self._voxels.resolution, self._voxels.closing_iterations, clip_base)
        config = PipelineConfig(voxels, CleaningConfig(simplify=simplify))
        self._skeleton = SkeletonPipeline(config).extract(self.mesh)
        return self._skeleton.points

    @property
    def skeleton_graph(self) -> nx.Graph:
        return self._skeleton.graph

    @property
    def skeleton_coords(self) -> np.ndarray:
        return self._skeleton.points

    @property
    def endpoints(self) -> list[int]:
        return self._skeleton.endpoints

    @property
    def junctions(self) -> list[int]:
        return self._skeleton.junctions

    @property
    def main_path(self) -> list[int]:
        return self._skeleton.main_path

    @property
    def branch_paths(self) -> list[list[int]]:
        return self._skeleton.branches

    def get_ordered_centerline(self, start_point=None, end_point=None) -> np.ndarray:
        """Positions along the skeleton between the nodes nearest to two points."""
        try:
            path = self._skeleton.path_between(start_point, end_point)
        except nx.NetworkXNoPath:
            warnings.warn("The points lie on separate pieces. Returning the main path.")
            path = self.main_path
        return self._skeleton.points[path]

    def save_skeleton(self, skeleton_coords: np.ndarray, output_path: str | Path) -> None:
        """Write a PLY file and a JSON file. Only the extracted skeleton can be saved."""
        self._skeleton.save(output_path)

    def visualize(self, skeleton_coords: np.ndarray, show: bool = True, save_path=None) -> None:
        """Plot the extracted skeleton."""
        from .visualization.preview import preview

        preview(self._skeleton, show, save_path)
