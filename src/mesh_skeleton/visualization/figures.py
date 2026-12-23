"""Still figures of the result on a mesh and on known shapes."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import trimesh
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.figure import Figure

from ..core.skeleton import Skeleton
from .style import BLUE, DARK_BLUE, INK, MUTED, ORANGE, ORANGES, PALE_BLUE
from .view import FrontView


def plot_overview(mesh: trimesh.Trimesh, skeleton: Skeleton, view: FrontView) -> Figure:
    """The mesh, its skeleton coloured by radius, and the parts of the graph."""
    figure, panels = plt.subplots(1, 3, figsize=(13, 6.4), layout="constrained")
    figure.get_layout_engine().set(w_pad=0.1, h_pad=0.1)
    for panel in panels:
        view.frame(panel)
    view.draw_mesh(panels[0])
    for panel in panels[1:]:
        view.draw_mesh(panel, darkest=0.86, brightest=0.95)

    radii = skeleton.radii[skeleton.edges].mean(axis=1)
    colors = ScalarMappable(Normalize(0, float(radii.max())), ORANGES)
    view.draw_skeleton(panels[1], skeleton, colors=colors.to_rgba(radii), linewidths=2.2)
    bar = panels[1].inset_axes((0.02, 0.02, 0.025, 0.3))
    figure.colorbar(colors, cax=bar).outline.set_visible(False)
    bar.set_title("Radius", fontsize=10, color=MUTED)

    draw_graph(panels[2], skeleton, view)
    panels[2].legend(
        loc="upper center", bbox_to_anchor=(0.5, 0), ncols=3, frameon=False, handlelength=1.2
    )
    panels[0].set_title(f"Input mesh ({len(mesh.faces):,} faces)")
    panels[1].set_title(f"Skeleton ({len(skeleton.points):,} nodes)")
    panels[2].set_title("Skeleton graph")
    return figure


def draw_graph(panel: Axes, skeleton: Skeleton, view: FrontView) -> None:
    """The skeleton with its main path, endpoints and junctions."""
    view.draw_skeleton(panel, skeleton, colors=DARK_BLUE, linewidths=1.4)
    points = view.project(skeleton.points)
    panel.plot(*points[skeleton.main_path].T, color=ORANGE, linewidth=2.6, label="main path")
    for nodes, color, name in (
        (skeleton.endpoints, BLUE, "endpoints"),
        (skeleton.junctions, INK, "junctions"),
    ):
        label = f"{len(nodes)} {name}"
        panel.scatter(*points[nodes].T, s=16, color=color, linewidths=0, zorder=3, label=label)


@dataclass(frozen=True)
class KnownShapeCut:
    """A plane through a shape around a known curve, and the skeleton nodes near it.

    ``distance`` holds the distance to the curve on a regular grid that spans ``half_size`` on either
    side of the origin.
    """

    name: str
    radius: float
    half_size: np.ndarray
    distance: np.ndarray
    nodes: np.ndarray


def plot_known_shapes(cuts: Sequence[KnownShapeCut]) -> Figure:
    """Cuts through shapes whose skeleton is known, with the extracted nodes."""
    widths = [max(cut.half_size[0] / cut.half_size[1], 0.78) for cut in cuts]
    figure, panels = plt.subplots(
        1,
        len(cuts),
        figsize=(3.4 * sum(widths), 4.1),
        layout="constrained",
        gridspec_kw={"width_ratios": widths},
    )
    figure.get_layout_engine().set(w_pad=0.1, h_pad=0.1)
    for panel, cut in zip(panels, cuts):
        x, y = (np.linspace(-s, s, n) for s, n in zip(cut.half_size, cut.distance.shape[::-1]))
        band = 0.02 * cut.half_size.max()
        panel.contourf(x, y, cut.distance, levels=[-1, cut.radius], colors=PALE_BLUE)
        panel.contourf(x, y, cut.distance, levels=[-1, band], colors=DARK_BLUE)
        panel.contour(x, y, cut.distance, levels=[cut.radius], colors=INK, linewidths=1.4)
        panel.scatter(*cut.nodes.T, s=11, color=ORANGE, linewidths=0, zorder=3)
        panel.set(aspect="equal")
        panel.set_axis_off()
        panel.set_title(cut.name.capitalize())
    panels[0].plot([], [], color=DARK_BLUE, linewidth=3, label="known skeleton")
    panels[0].scatter([], [], s=20, color=ORANGE, label="extracted nodes")
    figure.legend(loc="outside lower center", ncols=2, frameon=False)
    return figure
