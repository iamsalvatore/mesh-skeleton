"""Front view of a mesh and its voxels in two dimensions."""

from __future__ import annotations

import numpy as np
import trimesh
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import to_rgb
from matplotlib.image import AxesImage
from scipy.ndimage import gaussian_filter

from ..core.grid import VoxelGrid
from ..core.skeleton import Skeleton

_LIGHT = np.array([0.4, 0.6, 0.7]) / np.linalg.norm([0.4, 0.6, 0.7])


class FrontView:
    """Parallel projection of a mesh along a horizontal axis, with the axis ``up`` upright."""

    def __init__(self, mesh: trimesh.Trimesh, up: str) -> None:
        self._mesh = mesh
        self.up = "xyz".index(up)
        self.right = 0 if self.up != 0 else 1
        self._towards_viewer = np.cross(np.eye(3)[self.right], np.eye(3)[self.up])
        corners = self.project(mesh.vertices)
        margin = 0.03 * np.ptp(corners, axis=0).max()
        self._lower, self._upper = corners.min(axis=0) - margin, corners.max(axis=0) + margin

    @property
    def depth(self) -> int:
        """The axis along which we look."""
        return 3 - self.up - self.right

    def project(self, points: np.ndarray) -> np.ndarray:
        """Image coordinates of points ``(..., 3)``."""
        return points[..., [self.right, self.up]]

    def frame(self, panel: Axes) -> None:
        """Fit a panel to the view and hide its axes."""
        panel.set(
            aspect="equal",
            xlim=(self._lower[0], self._upper[0]),
            ylim=(self._lower[1], self._upper[1]),
        )
        panel.set_axis_off()

    def draw_mesh(self, panel: Axes, darkest: float = 0.35, brightest: float = 0.95) -> None:
        """Shade the faces towards the viewer in grey, far ones first."""
        facing = self._mesh.face_normals @ self._towards_viewer
        depth = self._mesh.triangles_center @ self._towards_viewer
        visible = np.flatnonzero(facing > 0)
        order = visible[np.argsort(depth[visible])]
        light = self._light(self._mesh.face_normals[order])
        colors = np.repeat((darkest + (brightest - darkest) * light)[:, None], 3, axis=1)
        triangles = self.project(self._mesh.triangles[order])
        panel.add_collection(
            PolyCollection(triangles, facecolors=colors, edgecolors=colors, linewidths=0.3)
        )

    def draw_voxels(self, panel: Axes, grid: VoxelGrid, solid: np.ndarray, color: str) -> AxesImage:
        """Draw the front voxel of every column, shaded by the slope of the solid around it."""
        axes = (self.up, self.right, self.depth)
        columns = solid.transpose(axes)
        if self._towards_viewer[self.depth] > 0:
            columns = columns[:, :, ::-1]
        front = columns.argmax(axis=2)[:, :, None]
        slopes = np.gradient(-gaussian_filter(columns.astype(np.float32), 1.2))
        up, right, away = (np.take_along_axis(slope, front, axis=2)[:, :, 0] for slope in slopes)
        normals = np.stack([right, up, -away], axis=2)
        normals /= np.linalg.norm(normals, axis=2, keepdims=True).clip(1e-9)
        brightness = 0.55 + 0.45 * (normals @ _LIGHT).clip(0, 1)
        image = np.ones((*brightness.shape, 4))
        image[:, :, :3] = brightness[:, :, None] * to_rgb(color)
        image[:, :, 3] = columns.any(axis=2)
        left, bottom = self.project(grid.origin)
        height, width = np.array(brightness.shape) * grid.size
        extent = (left, left + width, bottom, bottom + height)
        return panel.imshow(image, extent=extent, origin="lower", interpolation="nearest")

    def draw_skeleton(self, panel: Axes, skeleton: Skeleton, **style) -> LineCollection:
        """Draw the edges of a skeleton."""
        segments = self.project(skeleton.points)[skeleton.edges]
        return panel.add_collection(LineCollection(segments, capstyle="round", **style))

    def _light(self, normals: np.ndarray) -> np.ndarray:
        axes = np.stack([np.eye(3)[self.right], np.eye(3)[self.up], self._towards_viewer], axis=1)
        return np.clip(normals @ axes @ _LIGHT, 0, 1)
