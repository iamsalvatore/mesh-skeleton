"""Animates how grid lines find the inside of a mesh, with and without a hole."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import trimesh
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgba
from matplotlib.gridspec import GridSpec

from ..core.crossings import LineCrossings
from ..core.grid import VoxelGrid
from ..core.solid import Voxelizer
from .film import Film
from .style import BLUE, DARK_BLUE, FAINT, INK, MUTED, ORANGE, PALE_BLUE
from .view import FrontView

HOLE_RADIUS = 2  # voxels


@dataclass(frozen=True)
class _Slice:
    """One horizontal layer of a voxelized mesh, in fractional indices of its grid.

    ``across`` is the axis of the grid lines and ``other`` the second axis of the layer.
    """

    across: int
    other: int
    inside: np.ndarray
    outline: np.ndarray
    crossings: LineCrossings

    @classmethod
    def cut(
        cls, mesh: trimesh.Trimesh, grid: VoxelGrid, up: int, across: int, layer: int
    ) -> _Slice:
        inside, other = Voxelizer().fill(mesh, grid).inside, 3 - up - across
        height = grid.to_world(np.full(3, layer))
        segments = trimesh.intersections.mesh_plane(mesh, np.eye(3)[up], height)
        crossings = LineCrossings.find(grid.to_indices(mesh.vertices), mesh.faces, across)
        here = crossings.points[:, up] == layer
        return cls(
            across,
            other,
            np.moveaxis(inside, (other, across, up), (0, 1, 2))[:, :, layer],
            grid.to_indices(segments)[:, :, [across, other]],
            LineCrossings(across, crossings.points[here], crossings.directions[here]),
        )

    def row(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        """Positions and directions of the crossings of one line, in order."""
        here = self.crossings.points[:, self.other] == index
        positions = self.crossings.points[here, self.across]
        order = positions.argsort()
        return positions[order], self.crossings.directions[here][order]


class GridLineAnimation:
    """Follows one line through a layer of the mesh, then repeats it with a hole in its way."""

    def __init__(self, view: FrontView, mesh: trimesh.Trimesh, resolution: int = 110) -> None:
        self._view, self._mesh = view, mesh
        self._grid = VoxelGrid.around(mesh, resolution)
        solid = Voxelizer().fill(mesh, self._grid)
        across, other = view.right, view.depth
        layers = np.moveaxis(solid.inside, (view.up, other, across), (0, 1, 2))
        layer, self._row = _line_with_several_parts(layers)
        self._height = self._grid.to_world(np.full(3, layer))[view.up]
        self._closed = _Slice.cut(mesh, self._grid, view.up, across, layer)
        positions, _ = self._closed.row(self._row)
        self._hole = np.zeros(3)
        self._hole[[across, other, view.up]] = positions[:4][-1], self._row, layer
        self._open = _Slice.cut(self._pierced(), self._grid, view.up, across, layer)

    def _pierced(self) -> trimesh.Trimesh:
        """The mesh without the faces where the line leaves its second part."""
        offsets = self._grid.to_indices(self._mesh.triangles_center) - self._hole
        distance = np.linalg.norm(offsets, axis=1)
        mesh = self._mesh.copy()
        mesh.update_faces(distance > max(HOLE_RADIUS, distance.min()))
        return mesh

    def save(self, path: str | Path) -> None:
        """Render all frames and write the GIF."""
        film = _LineFilm(self._view, self._height, self._closed)
        film.show(self._closed)
        film.capture("We cut the mesh at the marked height and look at it from above.", 2500)
        film.follow(
            self._closed,
            self._row,
            "The count rises where the line enters the mesh and falls where it leaves",
        )
        film.capture("Voxels with a count above 0 lie inside.", 2500)
        film.fill_rows(self._closed)
        film.capture("All lines together find the whole layer.", 2200)

        film.show(self._open)
        film.mark(self._hole[[self._view.right, self._view.depth]])
        film.capture("Now a part of the surface is missing.", 2200)
        film.follow(
            self._open,
            self._row,
            "The same line enters again, but there is no surface where it leaves",
        )
        film.capture("The count does not return to 0, so we ignore this line.", 3500)
        film.fill_rows(self._open)
        film.capture("Lines along the other two axes decide there instead.", 4000)
        film.write(path)


class _LineFilm(Film):
    """The mesh on the left, the layer on the right, and the count of the line below it."""

    def __init__(self, view: FrontView, height: float, layer: _Slice) -> None:
        figure = plt.figure(figsize=(11, 6.2), dpi=100)
        super().__init__(figure)
        spec = GridSpec(2, 2, figure, 0.02, 0.17, 0.98, 0.95, 0.06, 0.12, [1, 1.9], [3.6, 1])
        overview = figure.add_subplot(spec[:, 0])
        view.frame(overview)
        view.draw_mesh(overview)
        overview.axhline(height, color=ORANGE, linewidth=2)

        rows, columns = np.nonzero(layer.inside)
        self._rows = range(rows.min(), rows.max() + 1)
        self._layer = figure.add_subplot(spec[0, 1])
        self._layer.set_axis_off()
        box = self._layer.get_window_extent()
        half_width = max(np.ptp(columns) / 2 + 4, (np.ptp(rows) / 2 + 3) * box.width / box.height)
        half_height = half_width * box.height / box.width
        x, y = (columns.min() + columns.max()) / 2, (rows.min() + rows.max()) / 2
        self._left, self._right = x - half_width, x + half_width
        self._limits = {
            "xlim": (self._left, self._right),
            "ylim": (y - half_height, y + half_height),
        }
        self._count = figure.add_subplot(spec[1, 1], sharex=self._layer)
        self._count.set(ylim=(-0.25, 2.3), yticks=[0, 1, 2])
        self._count.set_title("Count along the line", fontsize=12)
        self._count.spines[["top", "right"]].set_visible(False)
        self._count.tick_params(bottom=False, labelbottom=False)
        self._artists: list = []

    def show(self, layer: _Slice) -> None:
        """Start again with the outline of a layer."""
        for artist in self._artists:
            artist.remove()
        self._filled = np.zeros((*layer.inside.shape, 4))
        extent = (-0.5, layer.inside.shape[1] - 0.5, -0.5, layer.inside.shape[0] - 0.5)
        self._image = self._layer.imshow(
            self._filled, extent=extent, origin="lower", interpolation="nearest", aspect="auto"
        )
        outline = LineCollection(layer.outline, colors=INK, linewidths=1.5, zorder=3)
        self._artists = [self._image, self._layer.add_collection(outline)]
        self._layer.set(**self._limits)

    def mark(self, center: np.ndarray) -> None:
        """Circle a place in the layer."""
        circle = plt.Circle(center, 4, fill=False, edgecolor=ORANGE, linewidth=2, zorder=5)
        self._artists.append(self._layer.add_patch(circle))

    def follow(self, layer: _Slice, row: int, caption: str) -> None:
        """Move along one line, and count where it enters and leaves."""
        positions, directions = layer.row(row)
        (line,) = self._layer.plot([], [], color=MUTED, linewidth=1.5, zorder=4)
        enter = self._layer.scatter([], [], s=42, color=BLUE, zorder=5)
        leave = self._layer.scatter([], [], s=42, color=ORANGE, zorder=5)
        (count,) = self._count.plot([], [], color=DARK_BLUE, linewidth=2.2)
        self._artists += [line, enter, leave, count]
        columns = np.arange(layer.inside.shape[1])
        for tip in np.append(np.arange(self._left, self._right, 1.25), self._right):
            passed = positions <= tip
            line.set_data([self._left, tip], [row, row])
            for dots, direction in ((enter, 1), (leave, -1)):
                x = positions[passed & (directions == direction)]
                dots.set_offsets(np.column_stack([x, np.full(len(x), row)]))
            steps = np.concatenate([[0], np.cumsum(directions[passed])])
            x = np.concatenate([[self._left], np.repeat(positions[passed], 2), [tip]])
            count.set_data(x, np.repeat(steps, 2))
            level = steps[np.searchsorted(positions[passed], columns)]
            self._fill(row, (level > 0) & (columns <= tip), PALE_BLUE)
            self.capture(f"{caption}.", 70)
        if steps[-1] != 0:
            self._fill(row, level > 0, FAINT)

    def fill_rows(self, layer: _Slice) -> None:
        """Fill the layer from one side to the other."""
        for i, row in enumerate(self._rows):
            self._fill(row, layer.inside[row], PALE_BLUE)
            if i % 2 == 0:
                self.capture("The other lines are counted in the same way.", 60)

    def _fill(self, row: int, inside: np.ndarray, color: str) -> None:
        self._filled[row] = np.where(inside[:, None], to_rgba(color), 0)
        self._image.set_data(self._filled)


def _line_with_several_parts(layers: np.ndarray) -> tuple[int, int]:
    """Layer and row of a line that passes through three or more parts of a wide layer."""
    parts = (np.diff(layers.astype(np.int8), axis=2) == 1).sum(axis=2)
    width = _extent(layers.any(axis=1))[:, None]
    is_wide = (width > 0) & (_extent(layers.any(axis=2))[:, None] <= 0.7 * width)
    covered = layers.sum(axis=2) / width.clip(1)
    score = covered + parts.clip(max=3) + 3 * is_wide
    layer, row = np.unravel_index(score.argmax(), score.shape)
    return int(layer), int(row)


def _extent(occupied: np.ndarray) -> np.ndarray:
    """Distance from the first to the last occupied cell of every row."""
    n = occupied.shape[1]
    first, last = occupied.argmax(axis=1), n - occupied[:, ::-1].argmax(axis=1)
    return np.where(occupied.any(axis=1), last - first, 0)
