# Changelog

## Unreleased

- Correct the thinning after `--closing_iterations`, which gave wrong skeletons or stopped with an error.
- Correct `--keep_loops`, which could return loops that do not go around a hole.

## 2.1.0 (23 December 2026)

- Extract thin shapes about four times faster at a resolution of 512, with the same result.
- Explain in the README when to use this package.
- Add the unit tests, run them on GitHub for Linux and Windows, and add a contributing guide.

## 2.0.0 (23 December 2026)

- Rewrite the package in separate modules. `SkeletonExtractor` keeps the interface of version 1.
- Fill meshes with holes by following grid lines along three axes.
- Thin the solid without losing branches, and correct a shift of half a voxel in all points.
- Store the inscribed radius at every node.
- Add `mesh-skeleton-verify`, which measures the error on shapes with a known skeleton.
- Change the license from MIT to Apache 2.0.

## 1.0.3 (16 July 2026)

- Remove loops and short side branches from the graph (`--no_simplify` keeps them).
- Add `--clip_base` and `--closing_iterations`.
- Join separate pieces at their closest points. Earlier versions compared a random sample of points.

## 1.0.2 (23 April 2026)

- Add an example image to the README.

## 1.0.1 (23 April 2026)

- Export the version number and complete the package metadata.

## 1.0.0 (9 April 2026)

- First release: voxel filling, thinning, connected graph, command line and Python interface.
