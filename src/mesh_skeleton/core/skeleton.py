"""The result of an extraction."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import networkx as nx
import numpy as np
from scipy.spatial import cKDTree

from ..export import write_json, write_ply


@dataclass(frozen=True)
class Skeleton:
    """Centre curves of a solid as a graph.

    Node ``i`` of ``graph`` lies at ``points[i]``, at a distance of ``radii[i]`` from the surface. Edges
    store their length as ``weight``.
    """

    points: np.ndarray
    radii: np.ndarray
    graph: nx.Graph

    @classmethod
    def empty(cls) -> Skeleton:
        return cls(np.empty((0, 3)), np.empty(0), nx.Graph())

    @property
    def edges(self) -> np.ndarray:
        """Node pairs ``(E, 2)``."""
        return np.array(self.graph.edges, dtype=int).reshape(-1, 2)

    @property
    def n_pieces(self) -> int:
        return nx.number_connected_components(self.graph)

    @cached_property
    def endpoints(self) -> list[int]:
        """Nodes with one neighbour."""
        return [node for node, degree in self.graph.degree if degree == 1]

    @cached_property
    def junctions(self) -> list[int]:
        """Nodes with three or more neighbours."""
        return [node for node, degree in self.graph.degree if degree > 2]

    @cached_property
    def main_path(self) -> list[int]:
        """The longest path in the largest piece, measured by length. Exact without loops."""
        if len(self.graph) == 0:
            return []
        piece = self.graph.subgraph(max(nx.connected_components(self.graph), key=len))
        return self._farthest_path(piece, self._farthest_path(piece, next(iter(piece)))[-1])

    @staticmethod
    def _farthest_path(graph: nx.Graph, source: int) -> list[int]:
        """Path from ``source`` to the node farthest from it."""
        distances, paths = nx.single_source_dijkstra(graph, source)
        return paths[max(distances, key=distances.get)]

    @cached_property
    def branches(self) -> list[list[int]]:
        """Paths between endpoints and junctions. Together they use every edge once."""
        paths = []
        used = set()
        # A ring without junctions has no natural start, so nodes inside a curve come last.
        for start in sorted(self.graph, key=lambda node: self.graph.degree(node) == 2):
            for neighbour in self.graph[start]:
                if frozenset((start, neighbour)) not in used:
                    path = self._follow(start, neighbour)
                    used.update(map(frozenset, zip(path, path[1:])))
                    paths.append(path)
        return paths

    def _follow(self, start: int, node: int) -> list[int]:
        """The curve from ``start`` through ``node`` up to the next endpoint or junction."""
        path = [start, node]
        while self.graph.degree(node) == 2 and node != start:
            node = next(n for n in self.graph[node] if n != path[-2])
            path.append(node)
        return path

    def path_between(self, start=None, end=None) -> list[int]:
        """Nodes on the shortest path between the nodes nearest to two points.

        A point that is not given is replaced by that end of the main path.
        """
        if not self.main_path:
            return []
        tree = cKDTree(self.points)
        ends = [
            default if point is None else int(tree.query(point)[1])
            for point, default in ((start, self.main_path[0]), (end, self.main_path[-1]))
        ]
        return nx.shortest_path(self.graph, *ends, weight="weight")

    def save(self, path: str | Path) -> None:
        """Write a PLY file, and the full graph to ``<name>_graph.json`` next to it."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        write_ply(path, self.points, self.radii, self.edges)
        content = {
            "vertices": self.points.tolist(),
            "radii": self.radii.tolist(),
            "edges": self.edges.tolist(),
            "endpoints": self.endpoints,
            "junctions": self.junctions,
            "main_path": self.main_path,
            "branch_paths": self.branches,
        }
        write_json(path.with_name(f"{path.stem}_graph.json"), content)
