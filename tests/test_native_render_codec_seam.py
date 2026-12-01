"""The native codec's cross-module seam is its public names.

Cache fill, export, batched GPTQ, the GGUF lane and the fused kernel all
render through ``native_render_codec``.  Every name they call is public, so a
leading underscore keeps meaning "codec-internal": a live module that needs a
private helper publishes it instead of reaching in.  Tests may still exercise
private helpers directly.
"""
from __future__ import annotations

import ast
from itertools import chain
from pathlib import Path
from unicodedata import normalize

ROOT = Path(__file__).resolve().parents[1]
CODEC = "native_render_codec"


def _private_reaches(path: Path) -> list[str]:
    source = path.read_text(encoding="utf-8")
    # Python normalizes identifiers with NFKC.
    if CODEC not in source and CODEC not in normalize("NFKC", source):
        return []
    tree = ast.parse(source)
    aliases: set[str] = set()
    reaches: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if (node.module or "").endswith(CODEC):
                reaches.extend(
                    f"{node.lineno} from-import {alias.name}"
                    for alias in node.names
                    if alias.name.startswith("_") and not alias.name.startswith("__")
                )
            aliases.update(alias.asname or alias.name for alias in node.names
                           if alias.name == CODEC)
        elif isinstance(node, ast.Import):
            aliases.update(alias.asname or alias.name.rsplit(".", 1)[-1]
                           for alias in node.names if alias.name.endswith(CODEC))
    for node in ast.walk(tree):
        if (isinstance(node, ast.Attribute) and node.attr.startswith("_")
                and not node.attr.startswith("__")
                and isinstance(node.value, ast.Name) and node.value.id in aliases):
            reaches.append(f"{node.lineno} attribute {node.attr}")
    return reaches


def test_no_live_module_reaches_a_private_codec_name():
    offenders = []
    paths = chain((ROOT / "prismaquant").rglob("*.py"), (ROOT / "tools").rglob("*.py"),
                  (ROOT / "experiments").rglob("*.py"))
    for path in sorted(paths):
        if "archive" in path.parts or path.name == f"{CODEC}.py":
            continue
        offenders.extend(f"{path.relative_to(ROOT)}:{reach}" for reach in _private_reaches(path))
    assert not offenders, (
        "publish the codec name instead of reaching a private one:\n"
        + "\n".join(offenders)
    )
