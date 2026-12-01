"""Every tool and script still resolves what it imports from PrismaQuant (#1328).

Step 2 of #1304 removed the retired codebook lane's modules, parameters,
helpers and branches. A tool that imported a removed name would fail only when
an operator next ran it, so this sweep checks every surviving file under
``tools/`` and ``scripts/``.

Several tools are flat scripts that parse arguments or read files at import
time, so the sweep never executes a tool. It parses each file, imports every
``prismaquant`` and ``tools`` module the file names, and checks that each
imported name, and each ``module.attribute`` the file reads through a module
alias, exists.
"""
from __future__ import annotations

import ast
import importlib
from pathlib import Path
import sys
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[1]
FILES = {path.relative_to(ROOT).as_posix(): path
         for path in [*(ROOT / "tools").rglob("*.py"), *(ROOT / "scripts").rglob("*.py")]
         if "archive" not in path.relative_to(ROOT).parts}
OWNED = ("prismaquant", "tools")


def _owned(module: str | None) -> bool:
    return bool(module) and module.split(".")[0] in OWNED


def _missing(path: str) -> list[str]:
    tree = ast.parse(FILES[path].read_text(), path)
    aliases: dict[str, ModuleType] = {}
    missing: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and not node.level:
            if not _owned(node.module) or all(alias.name == "*" for alias in node.names):
                continue
            module = importlib.import_module(node.module)
            for alias in node.names:
                if alias.name == "*":
                    continue
                found = hasattr(module, alias.name)
                full_name = f"{node.module}.{alias.name}"
                if hasattr(module, "__path__") or full_name in sys.modules:
                    try:
                        aliases[alias.asname or alias.name] = importlib.import_module(full_name)
                    except ModuleNotFoundError:
                        pass
                    else:
                        continue
                if not found:
                    missing.append(f"{node.lineno}: {node.module}.{alias.name}")
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if not _owned(alias.name):
                    continue
                module = importlib.import_module(alias.name)
                if alias.asname:
                    aliases[alias.asname] = module
    for node in ast.walk(tree):
        if (isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id in aliases):
            module = aliases[node.value.id]
            if not hasattr(module, node.attr):
                missing.append(
                    f"{node.lineno}: {module.__name__}.{node.attr}")
    return missing


@pytest.mark.parametrize("path", sorted(FILES))
def test_tool_resolves_its_prismaquant_imports(path):
    assert _missing(path) == []
