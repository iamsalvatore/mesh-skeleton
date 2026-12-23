"""Settings of the pipeline, with defaults and validation."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class VoxelConfig:
    """How the mesh is turned into a voxel solid.

    ``resolution`` is the number of voxels along the longest side. ``closing_iterations`` closes gaps
    up to about twice that many voxels wide. ``clip_base`` is the fraction of the height to cut off
    at the bottom, along the axis ``up`` or, without one, the longest side.
    """

    resolution: int = 256
    closing_iterations: int = 0
    clip_base: float = 0.0
    up: str | None = None

    def __post_init__(self) -> None:
        if self.resolution < 1 or self.closing_iterations < 0:
            raise ValueError("resolution must be positive and closing_iterations not negative")
        if not 0 <= self.clip_base < 1:
            raise ValueError("clip_base must be at least 0 and less than 1")
        if self.up not in (None, "x", "y", "z"):
            raise ValueError("up must be x, y or z")


@dataclass(frozen=True)
class CleaningConfig:
    """How the thinned voxels become a clean graph.

    ``max_gap`` is the widest gap that is bridged, as a fraction of the bounding box diagonal, and
    ``min_fragment_nodes`` the size below which a separate piece is dropped. The other settings only
    apply with ``simplify``. A curve that runs into a corner is cut back while the radius shrinks by
    more than ``corner_slope`` per unit of distance, which for right angles is 0.58 to 0.71. A side
    branch must stick out by ``min_protrusion`` voxels.
    """

    simplify: bool = True
    keep_loops: bool = False
    max_gap: float = 0.1
    min_fragment_nodes: int = 10
    corner_slope: float = 0.5
    min_protrusion: float = 3.0
    smoothing_steps: int = 10

    def __post_init__(self) -> None:
        if self.max_gap < 0 or self.corner_slope <= 0:
            raise ValueError("max_gap must not be negative and corner_slope must be positive")


@dataclass(frozen=True)
class PipelineConfig:
    """All settings of an extraction."""

    voxels: VoxelConfig = field(default_factory=VoxelConfig)
    cleaning: CleaningConfig = field(default_factory=CleaningConfig)
