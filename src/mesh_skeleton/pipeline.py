"""The extraction from end to end: mesh, voxel solid, thinned voxels, skeleton."""

from __future__ import annotations

import logging

import numpy as np
import trimesh

from .config import PipelineConfig
from .core.cleaning import cleaning_steps
from .core.graph import SkeletonGraph
from .core.skeleton import Skeleton
from .core.solid import Solid, Voxelizer
from .core.thinning import LayerObserver, thin

logger = logging.getLogger(__name__)


class SkeletonPipeline:
    """Extracts the skeleton of a mesh.

    :meth:`extract` runs three stages. Each is also a method of its own, so that a stage can be
    repeated with other settings, or replaced in a subclass, without touching the others.
    """

    def __init__(self, config: PipelineConfig = PipelineConfig()) -> None:
        self._config = config

    def extract(self, mesh: trimesh.Trimesh) -> Skeleton:
        """Extract the skeleton, which is empty if no voxel lies inside the mesh."""
        solid = self.fill(mesh)
        return self.build_skeleton(solid, self.thin(solid))

    def fill(self, mesh: trimesh.Trimesh) -> Solid:
        """Stage 1: find the voxels inside the mesh, which may have holes."""
        solid = Voxelizer(self._config.voxels).fill(mesh)
        logger.info("Filled %s of %s voxels", f"{solid.inside.sum():,}", f"{solid.inside.size:,}")
        if not solid.inside.any():
            logger.warning("No voxel lies inside the mesh. Try a higher resolution.")
        return solid

    def thin(self, solid: Solid, observer: LayerObserver | None = None) -> np.ndarray:
        """Stage 2: thin the solid to the indices of voxels that form curves.

        ``observer`` is called with the remaining voxels after every layer.
        """
        voxels = thin(solid.inside, solid.depth, observer)
        logger.info("Thinned the solid to %s voxels", f"{len(voxels):,}")
        return voxels

    def build_skeleton(self, solid: Solid, voxels: np.ndarray) -> Skeleton:
        """Stage 3: join the voxels into a graph and clean it."""
        graph = SkeletonGraph(solid, voxels)
        if len(voxels):
            for step in cleaning_steps(self._config.cleaning):
                step.apply(graph)
        skeleton = graph.finish()
        logger.info(
            "Skeleton with %s nodes in %d piece(s), %d endpoints and %d junctions",
            f"{len(skeleton.points):,}",
            skeleton.n_pieces,
            len(skeleton.endpoints),
            len(skeleton.junctions),
        )
        return skeleton
