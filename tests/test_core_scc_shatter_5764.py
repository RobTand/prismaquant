"""Keep serving metadata and scalar pricing contracts outside the core cycles."""
import ast
from pathlib import Path

from tools.ci.gate_select import dependencies

ROOT = Path(__file__).resolve().parents[1]


def test_core_library_owners():
    rules = {}
    for node in ast.parse((ROOT / "BUILD.bazel").read_text()).body:
        if isinstance(node, ast.Expr) and ast.unparse(node.value.func) == "pq_py_library":
            fields = {arg.arg: ast.literal_eval(arg.value) for arg in node.value.keywords
                      if arg.arg in {"name", "srcs"}}
            rules[fields["name"]] = fields["srcs"]
    cycles = {src: name for name, srcs in rules.items() if name.endswith("_cycle") for src in srcs}
    for path in (
        "prismaquant/activation_fair_pricing.py", "prismaquant/joint_aura.py",
        "prismaquant/allocator_contracts.py", "prismaquant/serving_profile_data.py",
        "prismaquant/allocator_solver.py", "prismaquant/footprint.py", "prismaquant/priced_cell.py",
    ):
        assert path not in cycles, f"{path} belongs to {cycles[path]}"
        assert rules[path.removesuffix(".py")] == [path]
    if "prismaquant/serving_profiles.py" in cycles:
        assert cycles["prismaquant/serving_profiles.py"] != cycles.get("prismaquant/tessera_lane.py")


def test_core_imports():
    for source, forbidden in (
        (ROOT / "prismaquant/joint_served_activation.py", ("perturbed_x_cache",)),
        (ROOT / "prismaquant/tessera_lane.py", ("allocator_candidates", "allocator_solver", "serving_profiles")),
        (ROOT / "prismaquant/tessera_menu.py", ("serving_profiles",)),
        (ROOT / "prismaquant/shipcard.py", ("serving_profiles",)),
        (ROOT / "prismaquant/allocator_candidates.py", ("joint_aura",)),
    ):
        imports, _ = dependencies(source.read_text(), source.relative_to(ROOT).as_posix(), production=True)
        assert imports.isdisjoint(f"prismaquant.{name}" for name in forbidden), source


def test_leaf_imports():
    path = ROOT / "prismaquant/allocator_contracts.py"
    imports, _ = dependencies(path.read_text(), path.relative_to(ROOT).as_posix(), production=True)
    assert all(name.split(".")[0] != "prismaquant" for name in imports)
    for path in (path, ROOT / "prismaquant/serving_profile_data.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Call):
                assert ast.unparse(node.func).split(".")[-1] not in {"import_module", "__import__"}


def test_metadata_matches_full_profiles():
    from prismaquant.serving_profile_data import load_serving_profile_metadata
    from prismaquant.serving_profiles import load_serving_profile, serving_profile_names

    for name in serving_profile_names():
        metadata = load_serving_profile_metadata(name)
        profile = load_serving_profile(name)
        for field in ("id", "extends", "emulation_only", "tensor_parallel"):
            assert getattr(metadata, field) == getattr(profile, field), (name, field)
