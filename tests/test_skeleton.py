"""Skeletons of shapes whose centre lines are known."""

from __future__ import annotations

import networkx as nx
import numpy as np
import pytest
import trimesh

from shapes import (
    CAPSULE_RADIUS,
    TILT,
    capsule,
    cross,
    cylinder,
    extract,
    moved,
    tilted,
    torus,
    with_holes,
)


def _distance_to_capsule_axis(points):
    nearest = np.zeros_like(points)
    nearest[:, 2] = points[:, 2].clip(-1, 1)
    return np.linalg.norm(points - nearest, axis=1)


@pytest.mark.parametrize("resolution", [64, 128])
@pytest.mark.parametrize("mesh", [capsule(), with_holes(capsule(), 97)], ids=["closed", "holes"])
def test_capsule_gives_its_axis_and_radius(mesh, resolution):
    skeleton = extract(mesh, resolution)
    voxel = mesh.extents.max() / resolution
    assert nx.is_connected(skeleton.graph)
    assert len(skeleton.endpoints) == 2 and not skeleton.junctions
    assert _distance_to_capsule_axis(skeleton.points).max() < 1.5 * voxel
    middle = np.abs(skeleton.points[:, 2]) < 0.8
    assert np.abs(skeleton.radii[middle] - CAPSULE_RADIUS).max() < 0.6 * voxel


def test_tilted_rod_is_smooth():
    mesh = tilted(cylinder(0.1, 3, 32))
    skeleton = extract(mesh, 96)
    direction, points = TILT[:, 2], skeleton.points
    off_axis = np.linalg.norm(points - np.outer(points @ direction, direction), axis=1)
    assert off_axis.mean() < 0.6 * mesh.extents.max() / 96
    length = sum(weight for *_, weight in skeleton.graph.edges(data="weight"))
    first, last = points[list(skeleton.endpoints)]
    assert length < 1.03 * np.linalg.norm(first - last)


@pytest.mark.parametrize("resolution", [64, 128, 256])
def test_thin_rod_keeps_its_length(resolution):
    assert np.ptp(extract(cylinder(0.03, 3), resolution).points[:, 2]) > 2.8


def test_sphere_shrinks_to_its_centre():
    points = extract(trimesh.creation.icosphere(3, 1.0)).points
    assert 1 <= len(points) < 8
    assert np.linalg.norm(points, axis=1).max() < 0.15


def test_open_cylinder_keeps_its_axis():
    mesh = cylinder(0.2, 2, 32)
    mesh.update_faces(mesh.triangles_center[:, 2] > -0.999)
    assert not mesh.is_watertight
    points = extract(mesh).points
    assert np.hypot(points[:, 0], points[:, 1]).max() < 0.06
    assert np.ptp(points[:, 2]) > 1.5


def test_torus_is_opened_by_default():
    assert nx.is_forest(extract(torus()).graph)


def test_torus_keeps_its_loop_on_request():
    skeleton = extract(torus(), keep_loops=True)
    x, y, z = skeleton.points.T
    assert np.hypot(np.hypot(x, y) - 1, z).max() < 1.5 * 2.5 / 64
    assert len(nx.cycle_basis(skeleton.graph)) == 1 and not skeleton.endpoints
    (loop,) = skeleton.branches
    assert len(loop) == len(skeleton.points) + 1


def test_cross_has_four_tips_and_its_branches_cover_every_edge_once():
    skeleton = extract(cross(), 128)
    assert nx.is_connected(skeleton.graph) and len(skeleton.endpoints) == 4
    assert np.ptp(skeleton.points[skeleton.main_path][:, 2]) > 2.7
    edges = [tuple(sorted(edge)) for path in skeleton.branches for edge in zip(path, path[1:])]
    assert len(edges) == len(set(edges)) == skeleton.graph.number_of_edges()


def test_radius_ignores_faces_inside_the_solid():
    skeleton = extract(cross(), 128)
    centre = np.linalg.norm(skeleton.points, axis=1).argmin()
    assert skeleton.radii[centre] > 0.09


@pytest.mark.parametrize("resolution", [48, 96, 160])
def test_side_branch_is_kept_and_bump_is_dropped(resolution):
    side, bump = cylinder(0.05, 1), trimesh.creation.icosphere(3, 0.08)
    side.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0]))
    parts = [cylinder(0.2, 3, 48), moved(side, [0.5, 0, 0.3]), moved(bump, [-0.2, 0, -0.5])]
    skeleton = extract(trimesh.util.concatenate(parts), resolution)
    assert (len(skeleton.endpoints), len(skeleton.junctions)) == (3, 1)
    assert skeleton.points[:, 0].max() > 0.85


def test_small_gap_is_bridged_and_distant_piece_is_kept():
    rod = cylinder(0.1, 1)
    parts = [rod, moved(rod, [0, 0, 1.05]), moved(rod, [0, 2, 0])]
    skeleton = extract(trimesh.util.concatenate(parts), 96)
    assert nx.number_connected_components(skeleton.graph) == 2


def test_clipping_removes_the_base():
    mesh = cylinder(0.1, 3)
    assert extract(mesh, clip_base=0.3).points[:, 2].min() > -0.7
    assert extract(mesh, clip_base=0.5, up="x").points[:, 0].min() > -0.01


def test_path_joins_the_nodes_nearest_to_two_points():
    skeleton = extract(cross(), 96)
    path = skeleton.points[skeleton.path_between([0, 1, 0], [0, 0, 1.5])]
    assert path[0][1] > 0.7 and path[-1][2] > 1.2


def test_closing_does_not_change_a_shape_without_gaps():
    mesh = capsule()
    expected = extract(mesh)
    skeleton = extract(mesh, closing_iterations=1)
    np.testing.assert_allclose(skeleton.points, expected.points)


def test_cleaning_can_be_switched_off():
    assert len(extract(capsule(), simplify=False).points)


def test_empty_mesh_is_rejected():
    with pytest.raises(ValueError):
        extract(trimesh.Trimesh())


def test_invalid_setting_is_rejected():
    with pytest.raises(ValueError):
        extract(capsule(), clip_base=1.5)


def test_library_prints_nothing(capsys):
    extract(capsule())
    assert capsys.readouterr().out == ""
