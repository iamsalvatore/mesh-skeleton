"""Command line: ``mesh-skeleton`` extracts, ``mesh-skeleton-verify`` measures the accuracy."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import trimesh

from .config import CleaningConfig, PipelineConfig, VoxelConfig
from .pipeline import SkeletonPipeline


def main() -> None:
    """Extract the skeleton of a mesh and write it next to its graph."""
    parser = _parser("Extract a connected curve skeleton from a triangle mesh.")
    parser.add_argument(
        "-o", "--output", type=Path, default=Path("skeleton.ply"), help="PLY file to write"
    )
    parser.add_argument(
        "--closing_iterations", type=int, default=0, help="raise this to close gaps in the solid"
    )
    parser.add_argument(
        "--clip_base", type=float, default=0.0, help="fraction of the height to cut off below"
    )
    parser.add_argument("--keep_loops", action="store_true", help="do not break loops")
    parser.add_argument(
        "--no_simplify", action="store_true", help="keep loops, spurs and voxel steps"
    )
    parser.add_argument(
        "--animation", action="store_true", help="also write two GIFs that explain the extraction"
    )
    parser.add_argument("--no_viz", action="store_true", help="do not open a preview")
    arguments = parser.parse_args()

    mesh = trimesh.load(arguments.mesh, force="mesh")
    config = PipelineConfig(
        VoxelConfig(
            arguments.resolution, arguments.closing_iterations, arguments.clip_base, arguments.up
        ),
        CleaningConfig(simplify=not arguments.no_simplify, keep_loops=arguments.keep_loops),
    )
    skeleton = SkeletonPipeline(config).extract(mesh)
    if len(skeleton.points) == 0:
        parser.exit(1, "No skeleton found.\n")
    skeleton.save(arguments.output)
    print(f"Wrote {arguments.output}")
    if arguments.animation:
        from .visualization.animation import save_animations

        save_animations(mesh, skeleton, arguments.up or "z", arguments.output.parent)
    if not arguments.no_viz:
        from .visualization.preview import preview

        preview(skeleton)


def verify() -> None:
    """Measure the accuracy on known shapes and on a mesh."""
    parser = _parser("Measure the accuracy on known shapes and describe the skeleton of a mesh.")
    parser.add_argument("--out", type=Path, default=Path("results"), help="output folder")
    arguments = parser.parse_args()
    from .evaluation.verification import Verification

    verification = Verification(arguments.resolution, arguments.out)
    mesh = trimesh.load(arguments.mesh, force="mesh")
    verification.check_mesh(mesh, arguments.mesh.stem, arguments.up or "z")
    verification.check_known_shapes()


def _parser(description: str) -> argparse.ArgumentParser:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("mesh", type=Path, help="triangle mesh, in any format trimesh reads")
    parser.add_argument(
        "-r", "--resolution", type=int, default=256, help="voxels along the longest side"
    )
    parser.add_argument(
        "--up", choices=("x", "y", "z"), help="vertical axis (default: z, the longest to clip)"
    )
    return parser
