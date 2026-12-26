"""Keep the low-level capture and serving readers independent of the commands."""
import ast
from pathlib import Path

import prismaquant
from tools.ci.gate_select import dependencies

ROOT = Path(__file__).resolve().parents[1]
CUTS = {
    "prismaquant/calibration_forward.py": {"calibration_capture", "calibration_cli"},
    "prismaquant/calibration_census.py": {"calibration_capture", "calibration_cli"},
    "prismaquant/calibration_capture_cache.py": {"calibration_capture", "calibration_cli"},
    "prismaquant/hessian_capture.py": {"calibration_capture_cache", "calibration_capture"},
    "prismaquant/expert_projection.py": {"calibration_capture", "calibration_cli", "lane_spec"},
    "prismaquant/serving_scope.py": {"calibration_capture", "format_registry"},
    "prismaquant/serving_scope_metadata.py": {"serving_scope", "calibration_capture"},
    "prismaquant/bounded_publication.py": {"calibration_capture_cache", "calibration_capture"},
}


def test_readers_do_not_load_plugins():
    for path in CUTS:
        for node in ast.walk(ast.parse((ROOT / path).read_text())):
            if isinstance(node, ast.Call):
                assert ast.unparse(node.func).split(".")[-1] not in {"import_module", "__import__"}, path


def test_each_source_has_one_library():
    owners = {src: [] for src in CUTS}
    for node in ast.parse((ROOT / "BUILD.bazel").read_text()).body:
        if (isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
                and ast.unparse(node.value.func) == "pq_py_library"):
            rule = {arg.arg: ast.literal_eval(arg.value) for arg in node.value.keywords
                    if arg.arg in {"name", "srcs"}}
            for src in owners.keys() & set(rule["srcs"]):
                owners[src].append((rule["name"], rule["srcs"]))
    for src, rules in owners.items():
        assert rules == [(src.removesuffix(".py"), [src])], (src, rules)


def test_lane_import_boundaries():
    for path, forbidden in CUTS.items():
        imports, _ = dependencies((ROOT / path).read_text(), path, production=True)
        assert imports.isdisjoint(f"prismaquant.{name}" for name in forbidden), path


def test_local_imports_resolve_to_surviving_sources():
    package = ROOT / "prismaquant"
    for path in (*CUTS, "prismaquant/calibration_capture.py", "prismaquant/calibration_requests.py"):
        imports, _ = dependencies((ROOT / path).read_text(), path, production=True)
        for module in imports:
            if module.startswith("prismaquant.") and module.split(".")[1] not in prismaquant.__all__:
                source = package / module.split(".")[1]
                assert source.with_suffix(".py").is_file() or (source / "__init__.py").is_file(), (path, module)
