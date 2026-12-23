"""The graph between thinned voxels, while it is being cleaned."""

from __future__ import annotations

import networkx as nx
import numpy as np
from scipy.spatial import cKDTree

from .loops import without_false_loops
from .skeleton import Skeleton
from .solid import Solid


class SkeletonGraph:
    """A graph whose node ``i`` lies at ``points[i]``. Edges store their length as ``weight``.

    Cleaning steps change the graph in place, and :meth:`finish` returns the result.
    """

    def __init__(self, solid: Solid, voxels: np.ndarray) -> None:
        self.solid = solid
        self.points = solid.grid.to_world(voxels)
        self.radii = solid.radius(self.points) if len(voxels) else np.empty(0)
        self.graph = nx.Graph()
        self.graph.add_nodes_from(range(len(voxels)))
        if len(voxels):
            self._connect_neighbours(voxels)

    def _connect_neighbours(self, voxels: np.ndarray) -> None:
        """Join touching voxels, without the longest edge of every triangle.

        Three voxels that all touch each other would otherwise look like a junction. Edges around a
        filled patch of voxels can remain, and we drop those that close a loop without a hole.
        """
        pairs = cKDTree(voxels).query_pairs(1.8, output_type="ndarray")
        squared = ((voxels[pairs[:, 0]] - voxels[pairs[:, 1]]) ** 2).sum(axis=1)
        rank = {(int(a), int(b)): (int(d), int(a), int(b)) for (a, b), d in zip(pairs, squared)}
        touching = nx.Graph(rank.keys())
        kept, dropped = [], []
        for (a, b), own in sorted(rank.items(), key=lambda item: item[1]):
            shared = nx.common_neighbors(touching, a, b)
            is_longest = any(
                max(rank[_ordered(a, c)], rank[_ordered(b, c)]) < own for c in shared
            )
            (dropped if is_longest else kept).append((a, b))
        real = set(without_false_loops(kept, dropped))
        for a, b in filter(real.__contains__, rank):
            self.add_edge(a, b)

    def add_edge(self, a: int, b: int) -> None:
        self.graph.add_edge(a, b, weight=float(np.linalg.norm(self.points[a] - self.points[b])))

    def add_path(self, start: int, between: np.ndarray, end: int) -> None:
        """Join two nodes through new nodes at the given points."""
        n = len(self.points)
        if len(between):
            self.points = np.concatenate([self.points, between])
            self.radii = np.concatenate([self.radii, self.solid.radius(between)])
        chain = [start, *range(n, n + len(between)), end]
        for a, b in zip(chain, chain[1:]):
            self.add_edge(a, b)

    def move(self, nodes: np.ndarray, points: np.ndarray) -> None:
        """Place nodes at new points."""
        self.points[nodes] = points
        self.radii[nodes] = self.solid.radius(points)
        for a, b in self.graph.edges(nodes.tolist()):
            self.add_edge(a, b)

    def tips(self) -> list[int]:
        return [node for node, degree in self.graph.degree if degree == 1]

    def finish(self) -> Skeleton:
        """The skeleton, with the remaining nodes numbered from zero."""
        kept = sorted(self.graph)
        number = {node: i for i, node in enumerate(kept)}
        graph = nx.Graph()
        graph.add_nodes_from(range(len(kept)))
        graph.add_edges_from((number[a], number[b], d) for a, b, d in self.graph.edges(data=True))
        return Skeleton(self.points[kept], self.radii[kept], graph)


def _ordered(a: int, b: int) -> tuple[int, int]:
    return (a, b) if a < b else (b, a)
