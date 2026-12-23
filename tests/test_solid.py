"""Filling a mesh with voxels, compared with solids whose inside is known."""

from __future__ import annotations

import numpy as np
import pytest
import trimesh

from mesh_skeleton import Voxelizer
from mesh_skeleton.core.crossings import LineCrossings
from mesh_skeleton.core.grid import VoxelGrid
from shapes import TILT, capsule, tilted, torus, with_holes


def _fill(mesh, grid):
    return Voxelizer().fill(mesh, grid)


def _voxel_centres(grid):
    return grid.to_world(np.argwhere(np.ones(grid.shape, dtype=bool)))


@pytest.mark.parametrize(
    "mesh",
    [
        trimesh.creation.box([1, 1, 1]),
        trimesh.creation.icosphere(4, 1.0),
        torus(),
        tilted(trimesh.creation.box([1, 0.6, 0.3])),
    ],
    ids=["box", "sphere", "torus", "tilted box"],
)
def test_filled_volume_matches_the_mesh(mesh):
    grid = VoxelGrid.around(mesh, 40)
    volume = _fill(mesh, grid).inside.sum() * grid.size**3
    assert volume == pytest.approx(mesh.volume, rel=0.03)


def test_every_voxel_of_a_box_is_classified_correctly():
    mesh = trimesh.creation.box([1, 1, 1])
    grid = VoxelGrid.around(mesh, 40)
    expected = (np.abs(_voxel_centres(grid)) < 0.5).all(axis=1)
    np.testing.assert_array_equal(_fill(mesh, grid).inside.ravel(), expected)


def test_every_voxel_of_a_tilted_box_is_classified_correctly():
    size = np.array([1, 0.6, 0.3])
    mesh = tilted(trimesh.creation.box(size))
    grid = VoxelGrid.around(mesh, 40)
    expected = (np.abs(_voxel_centres(grid) @ TILT) < size / 2).all(axis=1)
    np.testing.assert_array_equal(_fill(mesh, grid).inside.ravel(), expected)


def test_grid_lines_may_run_through_vertices_and_edges():
    """Each side of the box may count its boundary layer or not, but never half of it."""
    grid = VoxelGrid(np.full(3, -3.5), 1.0, (7, 7, 7))
    inside = _fill(trimesh.creation.box([4, 4, 4]), grid).inside
    assert inside.sum() in (27, 36, 48, 64)


def test_the_three_axes_agree_on_a_closed_mesh():
    mesh = tilted(capsule())
    grid = VoxelGrid.around(mesh, 48)
    vertices = grid.to_indices(mesh.vertices)
    votes = [
        LineCrossings.find(vertices, mesh.faces, axis).vote(grid.shape, True) for axis in range(3)
    ]
    assert (votes[0] != 0).all()
    np.testing.assert_array_equal(votes[0], votes[1])
    np.testing.assert_array_equal(votes[0], votes[2])


def test_inverted_mesh_gives_the_same_solid():
    mesh, inverted = capsule(), capsule()
    inverted.invert()
    grid = VoxelGrid.around(mesh, 40)
    np.testing.assert_array_equal(_fill(mesh, grid).inside, _fill(inverted, grid).inside)


def test_overlapping_parts_form_their_union():
    first, second = trimesh.creation.box([2, 0.4, 0.4]), trimesh.creation.box([0.4, 2, 0.4])
    both = trimesh.util.concatenate([first, second])
    grid = VoxelGrid.around(both, 40)
    expected = _fill(first, grid).inside | _fill(second, grid).inside
    np.testing.assert_array_equal(_fill(both, grid).inside, expected)


@pytest.mark.parametrize("every", [97, 40])
def test_holes_change_few_voxels(every):
    mesh = capsule()
    grid = VoxelGrid.around(mesh, 64)
    closed, open_ = _fill(mesh, grid).inside, _fill(with_holes(mesh, every), grid).inside
    assert (closed != open_).sum() < 0.02 * closed.sum()


def test_radius_is_the_distance_to_the_surface():
    mesh = tilted(trimesh.creation.icosphere(5, 1.0))
    grid = VoxelGrid.around(mesh, 64)
    generator = np.random.default_rng(0)
    points = generator.normal(size=(500, 3))
    from_centre = 0.9 * generator.random(500)
    points *= (from_centre / np.linalg.norm(points, axis=1))[:, None]
    error = _fill(mesh, grid).radius(points) - (1 - from_centre)
    assert np.abs(error).max() < 0.15 * grid.size
