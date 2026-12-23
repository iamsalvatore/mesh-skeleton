"""Files, the command line and the interface of version 1."""

from __future__ import annotations

import json
import subprocess
import sys

import pytest
import trimesh

from mesh_skeleton import SkeletonExtractor
from mesh_skeleton.evaluation.verification import Verification
from mesh_skeleton.visualization.animation import save_animations
from shapes import capsule, cross, extract


def test_saved_files_hold_the_whole_graph(tmp_path):
    skeleton = extract(cross(), 96)
    # The folder is new and has a dot in its name.
    skeleton.save(tmp_path / "a.b" / "skeleton.ply")
    graph = json.loads((tmp_path / "a.b" / "skeleton_graph.json").read_text())
    assert len(graph["vertices"]) == len(graph["radii"]) == len(skeleton.points)
    assert (tmp_path / "a.b" / "skeleton.ply").read_text().startswith("ply")


def test_command_writes_the_skeleton(tmp_path):
    capsule().export(tmp_path / "capsule.stl")
    command = [sys.executable, "-m", "mesh_skeleton", str(tmp_path / "capsule.stl")]
    options = ["-r", "48", "--no_viz", "-o", str(tmp_path / "out.ply")]
    result = subprocess.run(command + options, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "out.ply").exists() and (tmp_path / "out_graph.json").exists()


def test_code_written_for_version_1_still_works(tmp_path):
    extractor = SkeletonExtractor(capsule(), voxel_resolution=64)
    points = extractor.extract_skeleton()
    assert len(extractor.skeleton_graph) == len(points) == len(extractor.main_path)
    assert len(extractor.endpoints) == 2 and not extractor.junctions and extractor.branch_paths
    line = extractor.get_ordered_centerline(start_point=[0, 0, 0], end_point=[1, 1, 1])
    assert len(line) > 10

    extractor.save_skeleton(points, str(tmp_path / "skeleton.ply"))
    assert (tmp_path / "skeleton_graph.json").exists()
    extractor.visualize(points, show=False, save_path=str(tmp_path / "preview.png"))
    assert (tmp_path / "preview.png").stat().st_size > 5000


def test_options_of_version_1_still_work():
    extractor = SkeletonExtractor(capsule(), voxel_resolution=48, closing_iterations=3)
    assert len(extractor.extract_skeleton(simplify=False, clip_base=0.1))


@pytest.fixture(scope="module")
def report_folder(tmp_path_factory):
    folder = tmp_path_factory.mktemp("report")
    verification = Verification(48, folder)
    verification.check_mesh(cross(), "cross", "z")
    verification.check_known_shapes()
    save_animations(cross(), extract(cross()), "z", folder)
    return folder


def test_verification_measures_the_known_shapes(report_folder):
    metrics = json.loads((report_folder / "metrics.json").read_text())
    for name in ("capsule", "capsule with holes", "torus"):
        assert metrics[name]["axis_error_mean"] < 6
        assert metrics[name]["pieces"] == [1] * 5
    assert metrics["torus"]["endpoints"] == [0] * 5
    assert metrics["cross"]["inside_rate"] == 1


@pytest.mark.parametrize(
    "name", ["overview.png", "known_shapes.png", "extraction.gif", "grid_lines.gif"]
)
def test_figures_are_written(report_folder, name):
    assert (report_folder / name).stat().st_size > 10_000
