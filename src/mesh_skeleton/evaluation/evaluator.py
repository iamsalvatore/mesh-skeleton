"""Compares skeletons with known curves."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from ..core.skeleton import Skeleton
from .reference_shapes import ReferenceShape


@dataclass(frozen=True)
class ShapeReport:
    """Errors over several poses of a shape, in percent of its radius.

    ``axis_error`` is the distance from a node to the known curve, ``coverage_gap`` the largest
    distance from the curve to the nearest node, and ``radius_error`` the error of the radii.
    """

    axis_error_mean: float
    axis_error_p95: float
    coverage_gap: float
    radius_error_mean: float
    pieces: list[int]
    endpoints: list[int]
    junctions: list[int]


def compare(shape: ReferenceShape, skeletons: Sequence[Skeleton]) -> ShapeReport:
    """Measure skeletons given in the coordinates of the shape."""
    points = np.concatenate([skeleton.points for skeleton in skeletons])
    radii = np.concatenate([skeleton.radii for skeleton in skeletons])
    samples = shape.axis_samples(500)
    percent = 100 / shape.radius
    distances = percent * shape.distance_to_axis(points)
    gaps = [cKDTree(skeleton.points).query(samples)[0].max() for skeleton in skeletons]
    # The largest ball around a node that is off the curve is smaller by its distance to the curve.
    expected = shape.radius - shape.distance_to_axis(points)
    return ShapeReport(
        axis_error_mean=float(distances.mean()),
        axis_error_p95=float(np.percentile(distances, 95)),
        coverage_gap=float(percent * max(gaps)),
        radius_error_mean=float(percent * np.abs(radii - expected).mean()),
        pieces=[skeleton.n_pieces for skeleton in skeletons],
        endpoints=[len(skeleton.endpoints) for skeleton in skeletons],
        junctions=[len(skeleton.junctions) for skeleton in skeletons],
    )
