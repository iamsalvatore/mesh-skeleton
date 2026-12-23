"""Tells loops around a real hole from loops around a filled patch of voxels."""

from __future__ import annotations

from collections import defaultdict

import networkx as nx

Edge = tuple[int, int]


def without_false_loops(preferred: list[Edge], others: list[Edge]) -> list[Edge]:
    """The preferred edges, without those that only close a loop around touching voxels.

    ``preferred`` and ``others`` are together all pairs of touching voxels. Three voxels that touch
    each other enclose no hole. A loop is therefore false if it is a sum of such triangles, where an
    edge used twice cancels. We keep an edge if its loop is not a sum of triangles and of the loops
    kept before it. The result has as many separate loops as the voxels have holes.
    """
    pieces = nx.utils.UnionFind()
    codes: dict[Edge, int] = {}
    neighbours: dict[int, set[int]] = defaultdict(set)
    forest, closing = [], []
    for a, b in [*preferred, *others]:
        # Every edge that closes a loop gets a bit of its own. A loop is the set of these bits.
        if pieces[a] == pieces[b]:
            codes[a, b] = codes[b, a] = 1 << len(closing)
            closing.append((a, b))
        else:
            pieces.union(a, b)
            codes[a, b] = codes[b, a] = 0
            forest.append((a, b))
        neighbours[a].add(b)
        neighbours[b].add(a)

    sums = _Sums()
    for a, b in [*preferred, *others]:
        for c in neighbours[a] & neighbours[b]:
            if c > max(a, b):
                sums.add(codes[a, b] ^ codes[a, c] ^ codes[b, c])
    return forest + [edge for edge in closing if sums.add(codes[edge])]


class _Sums:
    """All sums of the bit sets added so far, where equal bits cancel."""

    def __init__(self) -> None:
        self._by_highest_bit: dict[int, int] = {}

    def add(self, bits: int) -> bool:
        """Add a set, and tell whether it was not yet a sum of the others."""
        while bits:
            highest = bits.bit_length()
            if highest not in self._by_highest_bit:
                self._by_highest_bit[highest] = bits
                return True
            bits ^= self._by_highest_bit[highest]
        return False
