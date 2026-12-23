"""Rules that keep the package modular."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import pytest

import mesh_skeleton

PACKAGE = Path(mesh_skeleton.__file__).parent
# Each layer may only import from itself and from the layers named here.
ALLOWED = {
    "config": set(),
    "export": set(),
    "core": {"config", "export"},
    "pipeline": {"config", "core"},
    "visualization": {"config", "core", "pipeline"},
    "extractor": {"config", "core", "pipeline", "visualization"},
    "evaluation": {"config", "core", "pipeline", "visualization"},
}


def _layers_imported_by(path: Path) -> set[str]:
    package = path.relative_to(PACKAGE).parent.parts
    layers = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom) and node.level:
            base = package[: len(package) - node.level + 1]
            layers.add((*base, *(node.module or "").split("."))[0])
    return layers


@pytest.mark.parametrize("layer", ALLOWED)
def test_layers_only_depend_on_lower_ones(layer):
    module = PACKAGE / f"{layer}.py"
    files = [module] if module.exists() else list((PACKAGE / layer).glob("*.py"))
    assert files
    for path in files:
        assert _layers_imported_by(path) <= ALLOWED[layer] | {layer}, path.name


def test_extraction_needs_no_plotting_library():
    code = (
        f"import sys; sys.path.insert(0, {str(PACKAGE.parent)!r});"
        "sys.modules['matplotlib'] = None; import mesh_skeleton, mesh_skeleton.cli"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
