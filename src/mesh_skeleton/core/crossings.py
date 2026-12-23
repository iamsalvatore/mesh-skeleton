"""Where grid lines cross the triangles of a mesh."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Upper limit on how many (triangle, grid line) pairs are tested at once, which bounds the memory.
PAIRS_PER_CHUNK = 500_000


@dataclass(frozen=True)
class LineCrossings:
    """The crossings of all grid lines along one axis, in fractional indices.

    ``points`` are the crossings and ``directions`` is +1 where the line enters the mesh and -1
    where it leaves.
    """

    axis: int
    points: np.ndarray
    directions: np.ndarray

    @classmethod
    def find(cls, vertices: np.ndarray, faces: np.ndarray, axis: int) -> LineCrossings:
        """Intersect the grid lines along ``axis`` with triangles given in fractional indices."""
        order = [(axis + 1) % 3, (axis + 2) % 3, axis]
        corners = vertices[faces][:, :, order]
        first = np.ceil(corners[:, :, :2].min(axis=1)).astype(np.int64)
        last = np.floor(corners[:, :, :2].max(axis=1)).astype(np.int64)
        size = (last - first + 1).clip(0)
        area = _cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        n_lines = size.prod(axis=1) * (area != 0)

        points, directions = [np.empty((0, 3))], [np.empty(0, dtype=np.int16)]
        chunk = np.cumsum(n_lines) // PAIRS_PER_CHUNK
        for members in np.split(np.arange(len(faces)), np.flatnonzero(np.diff(chunk)) + 1):
            triangle = np.repeat(members, n_lines[members])
            if len(triangle) == 0:
                continue
            start = np.cumsum(n_lines[members]) - n_lines[members]
            k = np.arange(len(triangle)) - np.repeat(start, n_lines[members])
            line = first[triangle] + np.stack(np.divmod(k, size[triangle, 1]), axis=1)
            hit, height = _intersect(corners[triangle], line, area[triangle])
            points.append(np.column_stack([line[hit], height])[:, np.argsort(order)])
            directions.append(np.where(area[triangle[hit]] > 0, -1, 1).astype(np.int16))
        return cls(axis, np.concatenate(points), np.concatenate(directions))

    @property
    def _voxels_behind(self) -> tuple[np.ndarray, ...]:
        """Index of the first voxel centre behind each crossing."""
        return tuple(np.ceil(self.points).astype(np.int64).T)

    def vote(self, shape: tuple[int, int, int], oriented: bool) -> np.ndarray:
        """+1 for voxels inside, -1 for voxels outside, 0 on lines that pass through a hole."""
        depth = np.zeros(shape, dtype=np.int16)
        np.add.at(depth, self._voxels_behind, self.directions if oriented else np.int16(1))
        np.cumsum(depth, axis=self.axis, dtype=np.int16, out=depth)
        if not oriented:
            depth %= 2
        reliable = np.take(depth, [-1], axis=self.axis) == 0
        return np.where(depth != 0, np.int8(1), np.int8(-1)) * reliable

    def on_boundary(self, inside: np.ndarray) -> np.ndarray:
        """The crossings between an inner and an empty voxel, without those inside overlaps."""
        behind = self._voxels_behind
        before = tuple(index - (i == self.axis) for i, index in enumerate(behind))
        return self.points[inside[behind] != inside[before]]


def _intersect(
    corners: np.ndarray, lines: np.ndarray, area: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Which lines hit their triangle, and the height at which they do.

    Two triangles that share an edge evaluate it from the same end, and a line exactly through it
    counts as left of it in that direction. Each line therefore hits exactly one of the two.
    """
    hit = np.ones(len(lines), dtype=bool)
    height = np.zeros(len(lines))
    for k in range(3):
        start, end = corners[:, (k + 1) % 3, :2], corners[:, (k + 2) % 3, :2]
        swap = (start[:, 0] > end[:, 0]) | ((start[:, 0] == end[:, 0]) & (start[:, 1] > end[:, 1]))
        low = np.where(swap[:, None], end, start)
        high = np.where(swap[:, None], start, end)
        value = _cross(high - low, lines - low)
        on_left = (value >= 0) != swap
        hit &= on_left == (area > 0)
        height += np.where(swap, -value, value) / area * corners[:, k, 2]
    # Rounding can push the height out of a very thin triangle.
    height = height.clip(corners[:, :, 2].min(axis=1), corners[:, :, 2].max(axis=1))
    return hit, height[hit]


def _cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
