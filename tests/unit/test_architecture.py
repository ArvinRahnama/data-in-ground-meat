"""The import graph of the package must follow 06-software-architecture.md, section 4."""

from __future__ import annotations

import ast
from pathlib import Path

import data_in_beef

SRC = Path(data_in_beef.__file__).parent
PACKAGE = "data_in_beef"

# Shared leaves: every package may import them, and they import only what is listed here.
LEAVES: dict[str, set[str]] = {
    "__init__": set(),
    "errors": set(),
    "domain": {"errors"},
    "config": {"errors", "domain"},
    "utils": {"errors", "__init__"},
}

# Importer -> imported, for non-leaf packages (leaf imports are always allowed for them).
EDGES: dict[str, set[str]] = {
    "__main__": {"cli"},
    "cli": {"experiments", "menu"},
    "menu": {"experiments"},
    "experiments": {
        "data",
        "splits",
        "models",
        "training",
        "inference",
        "evaluation",
        "interpretation",
    },
    "interpretation": {"inference", "data"},
    "training": {"models", "spectra", "data", "splits"},
    "inference": {"models", "spectra"},
    "models": {"spectra", "data", "splits"},
    "data": set(),
    "splits": {"data"},
    "evaluation": set(),
    "spectra": set(),
}

# Module prefixes that may import torch.
TORCH_ALLOWED = (
    "spectra.preprocess_torch",
    "spectra.augment",
    "models.psnet",
    "training",
    "inference",
    "interpretation",
    "utils.seeding",
    "utils.runtime",
)


def _modules() -> list[tuple[str, Path]]:
    """Return (dotted name relative to the package, path) for every module."""
    found = []
    for path in sorted(SRC.rglob("*.py")):
        parts = path.relative_to(SRC).with_suffix("").parts
        if parts[-1] == "__init__" and len(parts) > 1:
            parts = parts[:-1]
        found.append((".".join(parts), path))
    return found


def _top(dotted: str) -> str:
    return dotted.split(".", maxsplit=1)[0]


def _project_targets(node: ast.Import | ast.ImportFrom) -> list[str]:
    """Return the top-level project packages an import statement refers to."""
    known = set(LEAVES) | set(EDGES)
    targets = []
    if isinstance(node, ast.Import):
        for alias in node.names:
            if alias.name == PACKAGE:
                targets.append("__init__")
            elif alias.name.startswith(PACKAGE + "."):
                targets.append(alias.name.split(".")[1])
    elif node.module == PACKAGE:
        targets.extend(a.name if a.name in known else "__init__" for a in node.names)
    elif node.module is not None and node.module.startswith(PACKAGE + "."):
        targets.append(node.module.split(".")[1])
    return targets


def _imports(path: Path) -> list[ast.Import | ast.ImportFrom]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    return [n for n in ast.walk(tree) if isinstance(n, ast.Import | ast.ImportFrom)]


def test_every_package_is_in_the_specified_graph() -> None:
    unknown = {_top(name) for name, _ in _modules()} - set(LEAVES) - set(EDGES)
    assert not unknown, f"add {sorted(unknown)} to 06 section 4 and to this test first"


def test_no_relative_imports() -> None:
    relative = [
        f"{name}: line {node.lineno}"
        for name, path in _modules()
        for node in _imports(path)
        if isinstance(node, ast.ImportFrom) and node.level > 0
    ]
    assert not relative, f"use absolute imports (07 section 3): {relative}"


def test_imports_follow_the_dependency_graph() -> None:
    violations = []
    for name, path in _modules():
        own = _top(name)
        for node in _imports(path):
            for target in _project_targets(node):
                if target == own:
                    continue
                if own in LEAVES:
                    allowed = target in LEAVES[own]
                else:
                    allowed = target in LEAVES or target in EDGES[own]
                if not allowed:
                    violations.append(f"{name} -> {target} (line {node.lineno})")
    assert not violations, f"imports not allowed by 06 section 4: {violations}"


def test_specified_graph_is_acyclic() -> None:
    graph = {**{k: set(v) for k, v in EDGES.items()}, **{k: set(v) for k, v in LEAVES.items()}}
    state: dict[str, str] = {}

    def visit(node: str, trail: list[str]) -> None:
        if state.get(node) == "done":
            return
        assert state.get(node) != "active", f"cycle: {' -> '.join([*trail, node])}"
        state[node] = "active"
        for nxt in graph.get(node, set()):
            visit(nxt, [*trail, node])
        state[node] = "done"

    for start in graph:
        visit(start, [])


def test_torch_is_imported_only_where_allowed() -> None:
    offenders = []
    for name, path in _modules():
        for node in _imports(path):
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            else:
                modules = [node.module or ""]
            imports_torch = any(m == "torch" or m.startswith("torch.") for m in modules)
            if imports_torch and not name.startswith(TORCH_ALLOWED):
                offenders.append(f"{name} (line {node.lineno})")
    assert not offenders, f"torch imported outside the allowed modules: {offenders}"
