"""Steps that turn the graph of thinned voxels into a clean skeleton."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from heapq import heapify, heappop, heappush

import networkx as nx
import numpy as np
from scipy.spatial import cKDTree

from ..config import CleaningConfig
from .graph import SkeletonGraph


def cleaning_steps(config: CleaningConfig) -> list[CleaningStep]:
    """The steps to run, in order."""
    steps: list[CleaningStep] = [JoinPieces(config.max_gap, config.min_fragment_nodes)]
    if config.simplify:
        if not config.keep_loops:
            steps.append(BreakLoops())
        steps += [
            TrimCorners(config.corner_slope),
            DropStubs(config.min_protrusion),
            Smooth(config.smoothing_steps),
        ]
    return steps


class CleaningStep(ABC):
    """One change to a skeleton graph."""

    @abstractmethod
    def apply(self, skeleton: SkeletonGraph) -> None:
        """Change the graph in place."""


@dataclass(frozen=True)
class JoinPieces(CleaningStep):
    """Drops fragments of a few nodes and bridges small gaps, nearest pieces first.

    ``max_gap`` is a fraction of the bounding box diagonal.
    """

    max_gap: float
    min_nodes: int

    def apply(self, skeleton: SkeletonGraph) -> None:
        pieces = sorted(nx.connected_components(skeleton.graph), key=len, reverse=True)
        waiting = []
        for piece in pieces[1:]:
            if len(piece) < self.min_nodes:
                skeleton.graph.remove_nodes_from(piece)
            else:
                waiting.append(np.array(sorted(piece)))
        joined = np.array(sorted(pieces[0]))
        links = [(np.inf, -1, -1)] * len(waiting)
        while waiting:
            tree = cKDTree(skeleton.points[joined])
            for i, piece in enumerate(waiting):
                gaps, nearest = tree.query(skeleton.points[piece])
                k = int(gaps.argmin())
                links[i] = min(links[i], (float(gaps[k]), int(joined[nearest[k]]), int(piece[k])))
            i = min(range(len(links)), key=links.__getitem__)
            gap, start, end = links.pop(i)
            joined = waiting.pop(i)
            if gap <= self.max_gap * skeleton.solid.grid.diagonal:
                _bridge(skeleton, start, end, gap)
            else:  # nothing is left within reach, so the next group starts here
                links = [(np.inf, -1, -1)] * len(waiting)


def _bridge(skeleton: SkeletonGraph, start: int, end: int, gap: float) -> None:
    """Join two nodes by a straight chain with one node per voxel."""
    n_steps = max(1, round(gap / skeleton.solid.grid.size))
    t = np.linspace(0, 1, n_steps + 1)[1:-1, None]
    between = (1 - t) * skeleton.points[start] + t * skeleton.points[end]
    skeleton.add_path(start, between, end)


class BreakLoops(CleaningStep):
    """Opens every loop where the solid is thinnest."""

    def apply(self, skeleton: SkeletonGraph) -> None:
        for a, b, edge in skeleton.graph.edges(data=True):
            edge["thickness"] = min(skeleton.radii[a], skeleton.radii[b])
        skeleton.graph = nx.maximum_spanning_tree(skeleton.graph, weight="thickness")
        for _, _, edge in skeleton.graph.edges(data=True):
            del edge["thickness"]


@dataclass(frozen=True)
class TrimCorners(CleaningStep):
    """Shortens curves that only run from the middle of a thick part into a corner or bump.

    A tip is removed while some node is thicker than it by at least ``slope`` times the distance
    along the graph. A real branch is long compared with the part it grows from.
    """

    slope: float

    def apply(self, skeleton: SkeletonGraph) -> None:
        reach = self._reach(skeleton)
        tips = skeleton.tips()
        while tips:
            tip = tips.pop()
            if skeleton.graph.degree(tip) == 1 and reach[tip] > skeleton.radii[tip]:
                (inner,) = skeleton.graph[tip]
                skeleton.graph.remove_node(tip)
                tips.append(inner)

    def _reach(self, skeleton: SkeletonGraph) -> dict[int, float]:
        """For each node, the largest radius around it minus ``slope`` times the distance."""
        reach: dict[int, float] = {}
        queue = [(-float(skeleton.radii[node]), node) for node in skeleton.graph]
        heapify(queue)
        while queue:
            value, node = heappop(queue)
            if node in reach:
                continue
            reach[node] = -value
            for neighbour, edge in skeleton.graph[node].items():
                if neighbour not in reach:
                    heappush(queue, (value + self.slope * edge["weight"], neighbour))
        return reach


@dataclass(frozen=True)
class DropStubs(CleaningStep):
    """Removes side branches that barely stick out of the part they grow from, shortest first."""

    min_protrusion: float

    def apply(self, skeleton: SkeletonGraph) -> None:
        margin = self.min_protrusion * skeleton.solid.grid.size
        found = True
        while found:
            found = False
            branches = [_side_branch(skeleton.graph, tip) for tip in skeleton.tips()]
            for length, junction, nodes in sorted(filter(None, branches)):
                is_short = length < skeleton.radii[junction] + margin
                if is_short and skeleton.graph.degree(junction) > 2:
                    skeleton.graph.remove_nodes_from(nodes)
                    found = True


def _side_branch(graph: nx.Graph, tip: int) -> tuple[float, int, list[int]] | None:
    """Length, junction and nodes of the branch from a tip, or None without a junction."""
    nodes, length = [tip], 0.0
    (node,) = graph[tip]
    while True:
        length += graph.edges[nodes[-1], node]["weight"]
        if graph.degree(node) > 2:
            return length, node, nodes
        onward = [n for n in graph[node] if n != nodes[-1]]
        if not onward:
            return None
        nodes.append(node)
        node = onward[0]


@dataclass(frozen=True)
class Smooth(CleaningStep):
    """Removes the voxel steps from the curves. Tips and junctions stay in place."""

    steps: int

    def apply(self, skeleton: SkeletonGraph) -> None:
        inner = np.array([n for n, degree in skeleton.graph.degree if degree == 2], dtype=int)
        if len(inner) == 0:
            return
        sides = np.array([list(skeleton.graph[n]) for n in inner])
        points = skeleton.points.copy()
        for _ in range(self.steps):
            points[inner] = (points[inner] + points[sides].mean(axis=1)) / 2
        skeleton.move(inner, points[inner])
