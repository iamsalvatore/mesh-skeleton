"""PLY and JSON files."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def write_ply(path: Path, points: np.ndarray, radii: np.ndarray, edges: np.ndarray) -> None:
    """Write nodes with their radius, and edges."""
    header = [
        "ply",
        "format ascii 1.0",
        f"element vertex {len(points)}",
        *(f"property float {name}" for name in ("x", "y", "z", "radius")),
        f"element edge {len(edges)}",
        "property int vertex1",
        "property int vertex2",
        "end_header",
    ]
    nodes = (f"{x:.8g} {y:.8g} {z:.8g} {r:.8g}" for (x, y, z), r in zip(points, radii))
    lines = [*header, *nodes, *(f"{a} {b}" for a, b in edges)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_json(path: Path, content: dict[str, list]) -> None:
    path.write_text(json.dumps(content), encoding="utf-8")
