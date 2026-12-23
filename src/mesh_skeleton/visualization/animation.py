"""Animates an extraction in four stages: mesh, voxel solid, thinning, skeleton graph."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import trimesh

from ..config import PipelineConfig, VoxelConfig
from ..core.skeleton import Skeleton
from ..pipeline import SkeletonPipeline
from .figures import draw_graph
from .film import Film
from .grid_lines import GridLineAnimation
from .style import BLUE, FAINT, INK, ORANGE
from .view import FrontView

_STAGES = ("1  Input mesh", "2  Voxel solid", "3  Thinning", "4  Skeleton graph")


def save_animations(mesh: trimesh.Trimesh, skeleton: Skeleton, up: str, folder: str | Path) -> None:
    """Write ``extraction.gif`` and ``grid_lines.gif``."""
    view = FrontView(mesh, up)
    ExtractionAnimation(view, mesh).save(skeleton, Path(folder) / "extraction.gif")
    GridLineAnimation(view, mesh).save(Path(folder) / "grid_lines.gif")


class ExtractionAnimation:
    """Shows the pipeline on a grid that is coarse enough for single voxels to be visible."""

    def __init__(self, view: FrontView, mesh: trimesh.Trimesh, resolution: int = 110) -> None:
        self._view = view
        pipeline = SkeletonPipeline(PipelineConfig(VoxelConfig(resolution=resolution)))
        self._solid = pipeline.fill(mesh)
        self._layers: list[np.ndarray] = []
        pipeline.thin(self._solid, self._layers.append)

    def save(self, skeleton: Skeleton, path: str | Path) -> None:
        """Render all frames, ending with the given skeleton, and write the GIF."""
        film = _Stages()
        for panel in film.panels:
            self._view.frame(panel)
        film.start_stage(0)
        self._view.draw_mesh(film.panels[0])
        film.capture("The input is a triangle mesh.", 1800)
        film.start_stage(1)
        self._show_filling(film)
        film.start_stage(2)
        self._show_thinning(film)
        film.start_stage(3)
        self._view.draw_mesh(film.panels[3], darkest=0.88, brightest=0.96)
        draw_graph(film.panels[3], skeleton, self._view)
        film.capture(
            "The curves become a graph: main path (orange), endpoints (blue), junctions (black).",
            4500,
        )
        film.write(path)

    def _show_filling(self, film: _Stages, n_frames: int = 26) -> None:
        """The solid appears from the bottom up, behind the grid lines that find it."""
        panel, grid, up = film.panels[1], self._solid.grid, self._view.up
        line = panel.axhline(0, color=ORANGE, linewidth=1.8)
        for layer in np.linspace(1, grid.shape[up], n_frames).round().astype(int):
            found = self._solid.inside.copy()
            np.moveaxis(found, up, 0)[layer:] = False
            image = self._view.draw_voxels(panel, grid, found, BLUE)
            line.set_ydata([grid.origin[up] + layer * grid.size] * 2)
            film.capture("Grid lines through the mesh find the voxels inside it.", 80)
            image.remove()
        line.remove()
        self._view.draw_voxels(panel, grid, self._solid.inside, BLUE)
        film.capture("Grid lines through the mesh find the voxels inside it.", 1500)

    def _show_thinning(self, film: _Stages) -> None:
        """Layer after layer is removed."""
        panel, grid = film.panels[2], self._solid.grid
        caption = "Layer by layer, voxels are removed until only curves remain."
        for removed in [self._solid.inside, *self._layers]:
            image = self._view.draw_voxels(panel, grid, removed, BLUE)
            film.capture(caption, 260)
            image.remove()
        self._view.draw_voxels(panel, grid, self._layers[-1], BLUE)
        film.capture(caption, 2200)


class _Stages(Film):
    """Four panels side by side whose titles light up one after the other."""

    def __init__(self) -> None:
        figure, panels = plt.subplots(1, 4, figsize=(12, 4.6), dpi=100)
        figure.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.12, wspace=0.04)
        super().__init__(figure)
        self.panels = list(panels)
        self._titles = [
            figure.text(0.012 + 0.248 * i, 0.94, title, color=FAINT, fontsize=15)
            for i, title in enumerate(_STAGES)
        ]

    def start_stage(self, index: int) -> None:
        """Highlight the title of a stage."""
        self._titles[index].set_color(INK)
