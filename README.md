# Curve Skeletons by Voxel Thinning

[![Tests](https://github.com/iamsalvatore/curve-skeleton-thinning/actions/workflows/tests.yml/badge.svg)](https://github.com/iamsalvatore/curve-skeleton-thinning/actions/workflows/tests.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25584369.svg)](https://doi.org/10.5281/zenodo.25584369)

![A tree mesh, its voxel solid, the solid being thinned, and the resulting skeleton graph](https://raw.githubusercontent.com/iamsalvatore/curve-skeleton-thinning/main/docs/images/extraction.gif)

The curve skeleton of a solid is a set of curves that run through the middle of its parts, such as the
centre line of a branch or a blood vessel. We fill a triangle mesh with voxels, thin this solid until only
curves remain, and return them as a connected graph. The graph gives you the endpoints, junctions,
branches and distances along the shape. The method needs no training and no GPU, and it accepts meshes
with holes.

## When to use it

Use it to measure or follow a branching shape: the length and thickness of vessels, airways, roots or
branches, the points where they split, or a path through them. It suits researchers who have such
shapes as triangle meshes, for example from a medical scan or a 3D scanner.

If you need the whole medial axis, which also contains sheets in the middle of flat parts, use
[neural-medial-axis](https://github.com/iamsalvatore/medial-axis-tracing). It trains a network for each
mesh, which takes minutes on a GPU, whereas this package takes seconds on a processor.

## How it works

![A grid line is followed through a cut of the tree, first with a closed surface and then with a hole](https://raw.githubusercontent.com/iamsalvatore/curve-skeleton-thinning/main/docs/images/grid_lines.gif)

*One grid line through a cut of the tree. The count below it shows whether the line is inside the mesh.*

**1. Voxel solid.** We follow grid lines through the mesh. A count rises by 1 where a line enters the
mesh and falls by 1 where it leaves, and voxels with a count other than 0 lie inside. If the mesh has a
hole, the count of a line through the hole does not return to 0. We ignore such lines and let the lines
along the three axes vote.

**2. Thinning.** We remove voxels layer by layer, from the outside inwards. A voxel is removed only if the
number of pieces, holes and cavities stays the same and the voxel is not the tip of a curve. The solid
therefore shrinks to curves in its middle without breaking apart.

**3. Skeleton graph.** Neighbouring voxels become the nodes and edges of a graph, which we clean in five
steps:

- bridge small gaps between pieces,
- open every loop where the solid is thinnest, unless loops should be kept,
- cut back curves that only run into a corner or bump,
- remove side branches that barely stick out of the part they grow from,
- smooth the steps left by the voxels.

Every node also stores its distance to the surface, which is the radius of the part at that point.

## Installation

Python 3.9 or newer is required.

```bash
pip install mesh-skeleton
```

## Usage

```bash
mesh-skeleton examples/tree.ply -o results/tree.ply --animation
```

This writes the files below and opens a preview, which `--no_viz` turns off. The PLY file opens in
Blender and MeshLab.

| File | Content |
|---|---|
| `tree.ply` | nodes with their radius, and edges |
| `tree_graph.json` | nodes, radii, edges, endpoints, junctions, main path and branches |
| `extraction.gif`, `grid_lines.gif` | the animations above (with `--animation`) |

| Option | Default | Meaning |
|---|---|---|
| `-r`, `--resolution` | `256` | voxels along the longest side |
| `--keep_loops` | off | keep loops, for shapes that have real ones, such as vessels |
| `--closing_iterations` | `0` | raise this to close gaps in the solid |
| `--clip_base` | `0` | fraction of the height to cut off at the bottom, such as a ground slab |
| `--up` | see `--help` | vertical axis, `x`, `y` or `z` |
| `--no_simplify` | off | only bridge gaps, and skip the other cleaning steps |

The same extraction from Python:

```python
import trimesh
from mesh_skeleton import SkeletonPipeline

mesh = trimesh.load("examples/tree.ply", force="mesh")
skeleton = SkeletonPipeline().extract(mesh)

skeleton.points      # node positions
skeleton.radii       # distance of each node to the surface
skeleton.graph       # NetworkX graph, with edge lengths as "weight"
skeleton.endpoints   # nodes with one neighbour
skeleton.junctions   # nodes with three or more neighbours
skeleton.main_path   # nodes along the longest path
skeleton.branches    # paths between endpoints and junctions

path = skeleton.path_between([0, 0, 0], [0, 0, 3])
skeleton.save("results/tree.ply")
```

Each stage can also run on its own, for example to clean the graph with other settings without thinning
again:

```python
from mesh_skeleton import CleaningConfig, PipelineConfig

pipeline = SkeletonPipeline()
solid = pipeline.fill(mesh)
voxels = pipeline.thin(solid)

keep_loops = PipelineConfig(cleaning=CleaningConfig(keep_loops=True))
with_loops = SkeletonPipeline(keep_loops).build_skeleton(solid, voxels)
```

## Results

![Input mesh, skeleton coloured by radius, and skeleton graph of the tree](https://raw.githubusercontent.com/iamsalvatore/curve-skeleton-thinning/main/docs/images/overview.png)

The skeleton of the tree is one connected piece with 76 endpoints and lies entirely inside the mesh. On
four processor cores the extraction takes 1.2 seconds and 0.3 GB of memory. At a resolution of 512 it
takes 4 seconds and 1 GB.

![Extracted nodes on a sphere, a capsule, a capsule with holes and a torus](https://raw.githubusercontent.com/iamsalvatore/curve-skeleton-thinning/main/docs/images/known_shapes.png)

For four shapes with a known skeleton, we measure how far the extracted nodes lie from it, in five random
orientations each. All values are percentages of the radius of the shape.

| Shape | Mean error (%) | 95th percentile (%) | Coverage gap (%) | Mean radius error (%) |
|---|---|---|---|---|
| Sphere | 0.68 | 0.69 | 0.68 | 0.02 |
| Capsule | 0.28 | 0.56 | 1.98 | 0.15 |
| Capsule with holes | 0.28 | 0.56 | 3.45 | 0.15 |
| Torus | 0.53 | 1.12 | 2.86 | 0.11 |

The coverage gap is the largest distance from the known skeleton to the nearest node. The capsule with
holes lacks 2% of its faces. The torus is extracted with `--keep_loops`. `mesh-skeleton-verify
examples/tree.ply` repeats all measurements, and [`docs/metrics.json`](https://github.com/iamsalvatore/curve-skeleton-thinning/blob/main/docs/metrics.json) holds the
full results.

## Limitations

The solid can lose voxels next to a hole that is about as wide as the part around it. Parts thinner than
one voxel can break up, which a higher resolution avoids. A flat part such as a slab has a sheet in its
middle, which curves can only approximate. For the full medial axis, including sheets, see
[neural-medial-axis](https://github.com/iamsalvatore/medial-axis-tracing).

## Code structure

```
src/mesh_skeleton/
├── cli.py            command line
├── config.py         validated settings with their defaults
├── pipeline.py       the three stages from mesh to skeleton
├── extractor.py      interface of version 1
├── export.py         PLY and JSON files
├── core/             grid lines, voxel solid, thinning, graph, cleaning steps, skeleton
├── evaluation/       known shapes, accuracy measurements
└── visualization/    figures, animations and preview
```

## Tests and contributions

The unit tests compare the results with shapes whose skeleton is known. To run them, clone the repository and
enter:

```bash
pip install -e ".[dev]"
pytest
```

Please [open an issue](https://github.com/iamsalvatore/curve-skeleton-thinning/issues) for questions and problems.
[CONTRIBUTING.md](https://github.com/iamsalvatore/curve-skeleton-thinning/blob/main/CONTRIBUTING.md) explains how to change the code, and [CHANGELOG.md](https://github.com/iamsalvatore/curve-skeleton-thinning/blob/main/CHANGELOG.md)
lists the changes in each version.

## Changes in version 2

Code written for version 1 continues to work through `SkeletonExtractor`. The skeletons differ, because
version 1

- shifted all points by half a voxel,
- could lose whole branches while thinning, and removed those less than about three voxels thick at
  resolutions of 256 and above,
- gave wrong skeletons for many meshes with holes,
- needed several gigabytes of memory even for simple closed meshes.

## Citation

If you use this code, or build on it, please cite this repository:

```bibtex
@software{esposito2026meshskeleton,
  author    = {Esposito, Salvatore},
  title     = {Curve Skeletons by Voxel Thinning},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25584369},
  url       = {https://github.com/iamsalvatore/curve-skeleton-thinning}
}
```

## License

The code is released under the [Apache License 2.0](https://github.com/iamsalvatore/curve-skeleton-thinning/blob/main/LICENSE). If you redistribute it, changed or
unchanged, keep the copyright notices and the [NOTICE](https://github.com/iamsalvatore/curve-skeleton-thinning/blob/main/NOTICE) file, which names this repository as
the original source. Version 1 was released under the MIT License.

We generated the example tree with
[`make_tree.py`](https://github.com/iamsalvatore/medial-axis-tracing/blob/main/data/make_tree.py).
