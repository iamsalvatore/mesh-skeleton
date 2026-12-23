"""The graph must have exactly as many loops as the thinned voxels have holes."""

from __future__ import annotations

import networkx as nx
import numpy as np
import pytest
from scipy.ndimage import distance_transform_edt, gaussian_filter, label
from skimage.measure import euler_number

from mesh_skeleton.core.graph import SkeletonGraph
from mesh_skeleton.core.grid import VoxelGrid
from mesh_skeleton.core.solid import Solid
from mesh_skeleton.core.thinning import thin


def _loops_and_pieces(solid):
    voxels = thin(solid, distance_transform_edt(solid))
    grid = VoxelGrid(np.zeros(3), 1.0, solid.shape)
    graph = SkeletonGraph(Solid(grid, solid, np.argwhere(solid) + 0.5), voxels).graph
    pieces = nx.number_connected_components(graph)
    return graph.number_of_edges() - graph.number_of_nodes() + pieces, pieces


def _holes_and_pieces(solid):
    pieces = label(solid, np.ones((3, 3, 3)))[1]
    cavities = label(~solid)[1] - 1
    return pieces + cavities - euler_number(solid, 3), pieces


def test_filled_square_with_four_tips_has_no_loop():
    solid = np.zeros((8, 8, 5), dtype=bool)
    solid[3:5, 3:5, 2] = True
    solid[[2, 2, 5, 5], [2, 5, 2, 5], 2] = True
    assert _loops_and_pieces(solid) == (0, 1)


def test_ring_keeps_its_loop():
    solid = np.zeros((9, 9, 5), dtype=bool)
    solid[2:7, 2:7, 2] = True
    solid[3:6, 3:6, 2] = False
    assert _loops_and_pieces(solid) == (1, 1)


@pytest.mark.parametrize("seed", range(12))
def test_random_solid_has_one_loop_per_hole(seed):
    noise = np.random.default_rng(seed).normal(size=(38, 39, 40))
    solid = np.pad(gaussian_filter(noise, 1.5 + (seed % 6) / 3) > 0.02, 1)
    assert _loops_and_pieces(solid) == _holes_and_pieces(solid)
