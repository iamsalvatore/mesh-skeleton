"""Interactive preview of a skeleton."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Line3DCollection

from ..core.skeleton import Skeleton
from .style import BLUE, DARK_BLUE, INK, ORANGE


def preview(skeleton: Skeleton, show: bool = True, save_path=None) -> None:
    """Plot the skeleton in 3D with its main path, endpoints and junctions."""
    figure = plt.figure(figsize=(10, 9))
    axes = figure.add_subplot(projection="3d")
    points = skeleton.points
    if len(points):
        axes.add_collection3d(
            Line3DCollection(points[skeleton.edges], colors=DARK_BLUE, linewidths=1)
        )
        axes.plot(*points[skeleton.main_path].T, color=ORANGE, linewidth=2.5, label="main path")
        for nodes, color, name in (
            (skeleton.endpoints, BLUE, "endpoints"),
            (skeleton.junctions, INK, "junctions"),
        ):
            axes.scatter(*points[nodes].T, color=color, s=14, label=f"{len(nodes)} {name}")
        middle = (points.min(axis=0) + points.max(axis=0)) / 2
        reach = max(np.ptp(points, axis=0).max() / 2, 1e-6)
        axes.set(**{f"{a}lim": (m - reach, m + reach) for a, m in zip("xyz", middle)})
        axes.legend()
    axes.set(xlabel="x", ylabel="y", zlabel="z", title=f"Skeleton ({len(points)} nodes)")
    if save_path:
        figure.savefig(save_path, dpi=150)
    if show:
        plt.show()
    plt.close(figure)
