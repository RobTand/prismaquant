"""Native numerical inputs are explicit: no codec function chooses its recipe.

E1 binds every native render to one immutable ``NativeRenderLevers``.  A codec
function that falls back to the environment, a static default or exporter
globals when a caller omits the value silently renders a different recipe --
which is how the streamed cache fill priced fused NVFP4 siblings on a joint
global export never used.  These checks keep that fallback unrepresentable:
every native numerical function takes its recipe as a required keyword, no
codec module resolves one, and every production call site names it, including
paths only a GPU or a large model reaches.
"""
from __future__ import annotations

import ast
from itertools import chain
from pathlib import Path
from unicodedata import normalize

ROOT = Path(__file__).resolve().parents[1]
CODEC_MODULES = (
    ROOT / "prismaquant/native_render_codec.py",
    ROOT / "prismaquant/export_batched_gptq.py",
    ROOT / "prismaquant/gguf_gptq.py",
    ROOT / "prismaquant/kernels/nvfp4_fused.py",
)
#: Recipe-taking helpers outside the codec modules whose callers include the
#: cache fills (the fused-sibling joint global and the render-score records).
RECIPE_HELPERS = {
    ROOT / "prismaquant/export_native_compressed.py": {
        "_compute_layer_joint_nvfp4",
    },
    ROOT / "prismaquant/production_weight_cache.py": {
        "_render_score_record", "_packed_expert_render_score_record",
    },
}
#: Diagnostic switches that change logging only, never a rendered byte.
DIAGNOSTIC_ENVIRONMENT = {
    "PRISMAQUANT_DAMP_SWEEP_LOG", "PRISMAQUANT_DO_NO_HARM_VERBOSE",
}


def _tree(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"))


def _levers_functions(path: Path, only=None):
    for node in ast.walk(_tree(path)):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if only is not None and node.name not in only:
            continue
        arguments = node.args
        if any(a.arg == "levers" for a in arguments.posonlyargs + arguments.args):
            yield node, "positional"
            continue
        for argument, default in zip(arguments.kwonlyargs, arguments.kw_defaults):
            if argument.arg == "levers":
                yield node, "required" if default is None else "defaulted"


def test_native_numerical_functions_require_their_recipe():
    offenders = []
    for path in CODEC_MODULES:
        for node, kind in _levers_functions(path):
            if kind != "required":
                offenders.append(f"{path.relative_to(ROOT)}:{node.lineno} {node.name} ({kind})")
    for path, names in RECIPE_HELPERS.items():
        relative = path.relative_to(ROOT)
        seen = set()
        for node, kind in _levers_functions(path, only=names):
            seen.add(node.name)
            if kind != "required":
                offenders.append(f"{relative}:{node.lineno} {node.name} ({kind})")
        assert seen == names, f"{relative}: recipe helpers moved: {names - seen}"
    assert not offenders, "levers must be a required keyword:\n" + "\n".join(offenders)


def test_codec_modules_resolve_no_recipe_and_read_no_numerical_environment():
    offenders = []
    for path in CODEC_MODULES:
        relative = path.relative_to(ROOT)
        for node in ast.walk(_tree(path)):
            if (isinstance(node, ast.Attribute) and node.attr in {"resolve", "from_record"}
                    and isinstance(node.value, ast.Name)
                    and node.value.id == "NativeRenderLevers"):
                offenders.append(f"{relative}:{node.lineno} NativeRenderLevers.{node.attr}")
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr in {"get", "__getitem__"}
                    and isinstance(node.func.value, ast.Attribute)
                    and node.func.value.attr == "environ"):
                name = node.args[0].value if node.args and isinstance(node.args[0], ast.Constant) else None
                if name not in DIAGNOSTIC_ENVIRONMENT:
                    offenders.append(f"{relative}:{node.lineno} os.environ read {name!r}")
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "getenv"):
                offenders.append(f"{relative}:{node.lineno} os.getenv")
    assert not offenders, (
        "codec modules must receive their recipe, never resolve it:\n"
        + "\n".join(offenders)
    )


def test_every_live_call_site_names_the_recipe():
    required = {node.name for path in CODEC_MODULES + tuple(RECIPE_HELPERS)
                for node, _ in _levers_functions(path, RECIPE_HELPERS.get(path))}
    defined_elsewhere = set()
    owners = set(CODEC_MODULES) | set(RECIPE_HELPERS)
    trees = {}
    for paths in ((ROOT / "prismaquant").rglob("*.py"), (ROOT / "tools").rglob("*.py"),
                  (ROOT / "experiments").rglob("*.py")):
        for path in sorted(paths):
            relative = str(path.relative_to(ROOT))
            find_definitions = not relative.startswith("experiments/") and path not in owners
            live = "archive" not in path.parts
            if not (find_definitions or live):
                continue
            source = path.read_text(encoding="utf-8")
            tree = ast.parse(source)
            if find_definitions:
                defined_elsewhere.update(
                    node.name for node in ast.walk(tree)
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and node.name in required
                )
            # Python normalizes identifiers before placing them in the AST.
            if live:
                source = normalize("NFKC", source)
                if any(name in source for name in required):
                    trees[relative] = tree
    names = required - defined_elsewhere
    assert {"quantize_2d", "quantize_dequantize_nvfp4", "gptq_fields",
            "compute_nvfp4_joint_global"} <= names

    offenders = []
    for relative, tree in trees.items():
        aliases = {}
        calls = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                calls.append(node)
            elif (isinstance(node, ast.Assign) and len(node.targets) == 1
                    and isinstance(node.targets[0], ast.Name)):
                value = node.value
                target = (value.attr if isinstance(value, ast.Attribute)
                          else value.id if isinstance(value, ast.Name) else None)
                if target in names:
                    aliases[node.targets[0].id] = target
        for node in calls:
            func = node.func
            name = (func.attr if isinstance(func, ast.Attribute)
                    else func.id if isinstance(func, ast.Name) else None)
            name = aliases.get(name, name) if isinstance(func, ast.Name) else name
            if name not in names:
                continue
            keywords = {keyword.arg for keyword in node.keywords}
            if "levers" not in keywords and None not in keywords:
                offenders.append(f"{relative}:{node.lineno} {name}")
    assert not offenders, "call sites must pass levers=:\n" + "\n".join(offenders)


# The native codec's cross-module seam is its public names. Cache fill, export,
# batched GPTQ, the GGUF lane and the fused kernel all render through
# ``native_render_codec``. Every name they call is public, so a leading
# underscore keeps meaning "codec-internal": a live module that needs a private
# helper publishes it instead of reaching in. Tests may still exercise private
# helpers directly.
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
