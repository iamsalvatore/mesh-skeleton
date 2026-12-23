"""Topological thinning of a voxel solid to curves one voxel wide."""

from __future__ import annotations

from collections.abc import Callable
from itertools import product

import numpy as np

# The 26 neighbours of a voxel. A set of neighbours is stored as the bits of one integer.
NEIGHBOURS = np.array([offset for offset in product((-1, 0, 1), repeat=3) if any(offset)])
DEPTH_STEP = 0.5

LayerObserver = Callable[[np.ndarray], None]


def _bits(selected: np.ndarray) -> np.ndarray:
    """Pack ``(..., 26)`` booleans into integers."""
    return (selected * (np.uint32(1) << np.arange(26, dtype=np.uint32))).sum(-1, dtype=np.uint32)


_STEPS = np.abs(NEIGHBOURS[:, None] - NEIGHBOURS[None])
_FACES = _bits(np.abs(NEIGHBOURS).sum(axis=1) == 1)
_FACES_AND_EDGES = _bits(np.abs(NEIGHBOURS).sum(axis=1) <= 2)
_TOUCHING = _bits(_STEPS.max(axis=2) == 1)
_SHARING_FACE = _bits(_STEPS.sum(axis=2) == 1)


def thin(solid: np.ndarray, depth: np.ndarray, observer: LayerObserver | None = None) -> np.ndarray:
    """Remove voxels from the outside inwards until only curves remain.

    A voxel is removed only if that changes neither the number of pieces nor the number of holes,
    and if it is not the tip of a curve. The outermost layer of the grid must be empty.

    ``depth`` is the distance of every voxel from the outside, in voxels. ``observer`` is called with
    the remaining voxels after every layer. Returns the indices ``(N, 3)`` of the voxels that are left.
    """
    solid = np.ascontiguousarray(solid)  # neighbours are found by their position in memory
    present = solid.ravel().copy()
    steps = NEIGHBOURS @ (np.array(solid.strides) // solid.itemsize)
    voxels = np.flatnonzero(present)
    # Voxels of the same parity class never touch, so they can be removed at the same time.
    parity = sum((axis % 2) << i for i, axis in enumerate(np.unravel_index(voxels, solid.shape)))
    layer = np.ceil(depth.ravel()[voxels] / DEPTH_STEP).astype(np.int64)
    order = np.argsort(layer, kind="stable")
    voxels, parity, layer = voxels[order], parity[order], layer[order]

    known = np.zeros(2 ** len(NEIGHBOURS), dtype=np.uint8)
    exposed, exposed_parity = voxels[:0], parity[:0]
    for new in np.split(np.arange(len(voxels)), np.flatnonzero(np.diff(layer)) + 1):
        exposed = np.concatenate([exposed, voxels[new]])
        exposed_parity = np.concatenate([exposed_parity, parity[new]])
        removed = True
        while removed:
            for value in range(8):
                group = exposed[exposed_parity == value]
                group = group[_look_up(known, _bits(present[group[:, None] + steps]))]
                present[group] = False
            left = present[exposed]
            removed = not left.all()
            exposed, exposed_parity = exposed[left], exposed_parity[left]
        if observer:
            observer(present.reshape(solid.shape).copy())
    return np.stack(np.unravel_index(np.sort(exposed), solid.shape), axis=1)


def _look_up(known: np.ndarray, neighbours: np.ndarray) -> np.ndarray:
    """``_is_removable``, computed once per arrangement of neighbours.

    ``known`` holds 0 for an arrangement not met before, 1 if the voxel must stay and 2 if not.
    """
    new = np.unique(neighbours[known[neighbours] == 0])
    if len(new):
        known[new] = 1 + _is_removable(new)
    return known[neighbours] == 2


def _is_removable(solid: np.ndarray) -> np.ndarray:
    """Whether voxels with these solid neighbours can go without changing the topology."""
    several = (solid & (solid - np.uint32(1))) != 0  # at least two, so the voxel is not a tip
    one_piece = _flood(_lowest(solid), solid, _TOUCHING) == solid
    empty = ~solid & _FACES_AND_EDGES
    open_faces = empty & _FACES
    one_outside = _flood(_lowest(open_faces), empty, _SHARING_FACE) & _FACES == open_faces
    return several & one_piece & (open_faces != 0) & one_outside


def _lowest(bits: np.ndarray) -> np.ndarray:
    return bits & (~bits + np.uint32(1))


def _flood(reached: np.ndarray, allowed: np.ndarray, adjacent: np.ndarray) -> np.ndarray:
    """Grow each set of neighbours through adjacent ones, within the allowed set."""
    while True:
        grown = reached.copy()
        for i, near in enumerate(adjacent):
            grown |= np.where(reached >> np.uint32(i) & np.uint32(1), near, np.uint32(0))
        grown &= allowed
        if np.array_equal(grown, reached):
            return reached
        reached = grown
