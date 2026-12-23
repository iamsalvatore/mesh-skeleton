"""Exact distance of the voxels of a solid to the nearest empty voxel."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import distance_transform_edt

# With more steps than this per voxel of the grid, the transform is faster (measured).
_MAX_STEPS_PER_VOXEL = 5


def depth_of(inside: np.ndarray) -> np.ndarray:
    """Distance in voxels, zero outside. The outermost layer of the grid must be empty.

    The transform in SciPy visits the whole grid. Thin shapes fill little of it, so for them we
    search from the solid voxels only. Both give the same result.
    """
    solid = np.flatnonzero(inside)
    along_rows = _distance_along_rows(solid)
    if along_rows.sum() > _MAX_STEPS_PER_VOXEL * inside.size:
        return distance_transform_edt(inside).astype(np.float32)
    return _search(inside.shape, solid, along_rows)


def _distance_along_rows(solid: np.ndarray) -> np.ndarray:
    """Distance of solid voxels, given by flat index, to the nearest empty voxel in their row."""
    if len(solid) == 0:
        return solid
    is_start = np.diff(solid, prepend=-1) != 1
    run = np.cumsum(is_start) - 1
    first = solid[is_start]
    last = np.append(solid[np.flatnonzero(is_start)[1:] - 1], solid[-1])
    return np.minimum(solid - first[run], last[run] - solid) + 1


def _search(shape: tuple[int, ...], solid: np.ndarray, along_rows: np.ndarray) -> np.ndarray:
    """Extend distances along the rows to the other two axes (Felzenszwalb, Huttenlocher, 2012)."""
    squared = np.zeros(int(np.prod(shape)), dtype=np.int32)
    squared[solid] = along_rows**2
    for stride in (shape[2], shape[1] * shape[2]):
        best = squared[solid]
        # A voxel k steps away cannot improve a squared distance of k^2 or less.
        open_, step = np.flatnonzero(best > 1), 1
        while len(open_):
            here = solid[open_]
            beside = np.minimum(squared[here - step * stride], squared[here + step * stride])
            best[open_] = np.minimum(best[open_], beside + step**2)
            step += 1
            open_ = open_[best[open_] > step**2]
        squared[solid] = best
    return np.sqrt(squared, dtype=np.float32).reshape(shape)
