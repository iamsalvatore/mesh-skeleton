"""Extracts connected curve skeletons from triangle meshes by voxel thinning.

skeleton = SkeletonPipeline().extract(mesh)
skeleton.save("skeleton.ply")
"""

from .config import CleaningConfig, PipelineConfig, VoxelConfig
from .core.skeleton import Skeleton
from .core.solid import Solid, Voxelizer
from .extractor import SkeletonExtractor
from .pipeline import SkeletonPipeline

__version__ = "2.1.1"

__all__ = [
    "CleaningConfig",
    "PipelineConfig",
    "Skeleton",
    "SkeletonExtractor",
    "SkeletonPipeline",
    "Solid",
    "VoxelConfig",
    "Voxelizer",
]
