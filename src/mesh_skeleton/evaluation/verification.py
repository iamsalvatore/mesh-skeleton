"""Runs the pipeline on known shapes and on a mesh, and writes metrics and figures."""

from __future__ import annotations

import dataclasses
import json
import logging
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import trimesh
from matplotlib.figure import Figure
from scipy.spatial.transform import Rotation

from ..config import CleaningConfig, PipelineConfig, VoxelConfig
from ..core.skeleton import Skeleton
from ..pipeline import SkeletonPipeline
from ..visualization.figures import KnownShapeCut, plot_known_shapes, plot_overview
from ..visualization.view import FrontView
from .evaluator import compare
from .reference_shapes import REFERENCE_SHAPES, ReferenceShape

logger = logging.getLogger(__name__)

N_POSES = 5


class Verification:
    """Collects the metrics and figures of several extractions in one folder."""

    def __init__(self, resolution: int, out: Path) -> None:
        self._voxels = VoxelConfig(resolution=resolution)
        self._out = out
        self._metrics: dict[str, dict] = {"resolution": resolution}
        out.mkdir(parents=True, exist_ok=True)

    def check_known_shapes(self) -> None:
        """Compare with shapes whose skeleton is known, each in several random orientations."""
        poses = Rotation.random(N_POSES, random_state=0)
        drawn = []
        for shape in (shape_type() for shape_type in REFERENCE_SHAPES):
            skeletons = [self._extract_posed(shape, pose) for pose in poses]
            self._record(shape.name, dataclasses.asdict(compare(shape, skeletons)))
            drawn.append(_cut(shape, skeletons[0]))
        self._save(plot_known_shapes(drawn), "known_shapes")

    def _extract_posed(self, shape: ReferenceShape, pose: Rotation) -> Skeleton:
        """Skeleton of the rotated shape, rotated back."""
        mesh = shape.mesh()
        mesh.vertices = pose.apply(mesh.vertices)
        config = PipelineConfig(self._voxels, CleaningConfig(keep_loops=shape.has_loop))
        skeleton = SkeletonPipeline(config).extract(mesh)
        return dataclasses.replace(skeleton, points=pose.inv().apply(skeleton.points))

    def check_mesh(self, mesh: trimesh.Trimesh, name: str, up: str) -> None:
        """Describe the skeleton of a mesh whose true skeleton is unknown."""
        pipeline = SkeletonPipeline(PipelineConfig(self._voxels))
        start = time.perf_counter()
        solid = pipeline.fill(mesh)
        skeleton = pipeline.build_skeleton(solid, pipeline.thin(solid))
        report = {
            "faces": len(mesh.faces),
            "seconds": round(time.perf_counter() - start, 1),
            "nodes": len(skeleton.points),
            "pieces": skeleton.n_pieces,
            "endpoints": len(skeleton.endpoints),
            "junctions": len(skeleton.junctions),
            "inside_rate": float(np.mean(solid.contains(skeleton.points))),
        }
        self._record(name, report)
        self._save(plot_overview(mesh, skeleton, FrontView(mesh, up)), "overview")

    def _record(self, name: str, report: dict) -> None:
        self._metrics[name] = report
        text = json.dumps(self._metrics, indent=2)
        (self._out / "metrics.json").write_text(text + "\n", encoding="utf-8")
        logger.info("%s: %s", name, json.dumps(report))

    def _save(self, figure: Figure, name: str) -> None:
        figure.savefig(self._out / f"{name}.png", dpi=130)
        plt.close(figure)


def _cut(shape: ReferenceShape, skeleton: Skeleton) -> KnownShapeCut:
    """The plane that shows the curve of a shape best, with every fifth node."""
    in_plane = [axis for axis in range(3) if axis != shape.normal]
    half_size = 0.53 * shape.mesh().extents[in_plane]
    points = np.zeros((400, 400, 3))
    points[..., in_plane] = np.stack(
        np.meshgrid(*(np.linspace(-half, half, 400) for half in half_size)), axis=2
    )
    distance = shape.distance_to_axis(points.reshape(-1, 3)).reshape(400, 400)
    nodes = skeleton.points[::5, in_plane]
    return KnownShapeCut(shape.name, shape.radius, half_size, distance, nodes)
