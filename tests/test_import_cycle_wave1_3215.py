"""Keep lower modules independent of higher modules (PQ #3215, wave 1).

The static graph includes imports in function bodies, literal dynamic imports,
lazy exports, and parent package initializers. It excludes TYPE_CHECKING branches.
"""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "prismaquant"

# (lower module, higher module it must not reach through any chain of imports)
SEPARATED = [
    ("prismaquant.schemas", "prismaquant.format_registry"),
    ("prismaquant.joint_layer_quanta", "prismaquant.joint_stage_b_head"),
    ("prismaquant.joint_adjoint_band", "prismaquant.joint_cost_stage_a"),
    ("prismaquant.tessera_shipcard", "prismaquant.shipcard_cli"),
    ("prismaquant.tessera_joint_allocation", "prismaquant.joint_quanta_join"),
    ("prismaquant.joint_head_walk_quanta", "prismaquant.tessera_joint_aura"),
    ("prismaquant.tessera_cell_measurement", "prismaquant.joint_cost_quantum"),
    ("prismaquant.staged_whole_file", "prismaquant.stage_inputs"),
    ("prismaquant.tessera_lane", "prismaquant.tessera_materialization"),
    ("prismaquant.cost_stage_checkpoint", "prismaquant.production_weight_cache"),
    ("prismaquant.visual_linears", "prismaquant.allocator"),
    ("prismaquant.tied_embeddings", "prismaquant.model_profiles"),
    ("prismaquant.aura_provenance", "prismaquant.production_weight_cache"),
]


def _modules() -> dict[str, Path]:
    found = {}
    for path in PACKAGE.rglob("*.py"):
        parts = path.relative_to(ROOT).with_suffix("").parts
        found[".".join(parts[:-1] if parts[-1] == "__init__" else parts)] = path
    return found


def _lazy_exports(modules: dict[str, Path]) -> dict[str, str]:
    for node in ast.parse(modules["prismaquant"].read_text()).body:
        if isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == "_LAZY_EXPORTS" for target in node.targets):
            return {name: "prismaquant" + relative for name, relative in ast.literal_eval(node.value).items()}
    return {}


def _statements(tree: ast.AST):
    """Import statements and literal dynamic-import calls outside ``if TYPE_CHECKING:``."""
    pending = list(ast.iter_child_nodes(tree))
    while pending:
        node = pending.pop()
        if isinstance(node, ast.If) and "TYPE_CHECKING" in ast.unparse(node.test):
            pending.extend(node.orelse)
            continue
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.Call)):
            yield node
        pending.extend(ast.iter_child_nodes(node))


def _targets(module: str, path: Path, modules: dict[str, Path], lazy: dict[str, str]) -> set[str]:
    package = module if path.name == "__init__.py" else module.rpartition(".")[0]
    names: set[str] = set()
    for node in _statements(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            names |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                anchor = package.split(".")[:len(package.split(".")) - node.level + 1]
                base = ".".join(anchor + ([node.module] if node.module else []))
            names.add(base)
            for alias in node.names:
                names.add(f"{base}.{alias.name}")
                if base == "prismaquant" and alias.name in lazy:
                    names.add(lazy[alias.name])
        elif (isinstance(node.func, (ast.Name, ast.Attribute))
              and (node.func.id if isinstance(node.func, ast.Name) else node.func.attr)
              in {"import_module", "__import__"}
              and node.args and isinstance(node.args[0], ast.Constant)
              and isinstance(node.args[0].value, str)):
            names.add(node.args[0].value)
    found = set()
    for name in names | {package}:
        parts = name.split(".")
        found |= {".".join(parts[:end]) for end in range(1, len(parts) + 1)} & modules.keys()
    return found - {module}


@pytest.fixture(scope="module")
def graph() -> dict[str, set[str]]:
    modules = _modules()
    lazy = _lazy_exports(modules)
    return {module: _targets(module, path, modules, lazy) for module, path in modules.items()}


def _reach(graph: dict[str, set[str]], start: str) -> set[str]:
    seen, stack = {start}, [start]
    while stack:
        for target in graph[stack.pop()]:
            if target not in seen:
                seen.add(target)
                stack.append(target)
    return seen


@pytest.mark.parametrize("lower,higher", SEPARATED)
def test_the_lower_module_never_loads_the_higher_one(graph, lower, higher):
    assert lower in graph and higher in graph
    assert higher not in _reach(graph, lower)


def test_the_graph_counts_function_local_and_package_imports(graph):
    """Positive controls: imports this wave keeps, of each kind the oracle must see."""
    # ``detect_profile`` imports ``..staged_whole_file`` inside the function.
    assert "prismaquant.staged_whole_file" in graph["prismaquant.model_profiles.registry"]
    # A submodule runs its package's ``__init__`` first.
    assert "prismaquant.model_profiles" in graph["prismaquant.model_profiles.registry"]


def test_the_visual_roster_is_a_leaf_the_profiles_read_directly(graph):
    assert "prismaquant.visual_linears" in graph
    assert _reach(graph, "prismaquant.visual_linears") == {"prismaquant", "prismaquant.visual_linears"}
    assert "prismaquant.visual_linears" in graph["prismaquant.model_profiles.base"]
    assert "prismaquant.allocator" not in graph["prismaquant.model_profiles.base"]


def test_glm_mtp_scope_does_not_import_runtime_or_loaders(graph):
    forbidden = {
        "prismaquant.glm_mtp", "prismaquant.model_runtime", "prismaquant.streaming_initialization",
    }
    profile_imports = graph["prismaquant.model_profiles.glm5_next"]
    assert not forbidden & profile_imports
    for lower in ("glm_mtp_skeleton", "hf_model_bootstrap", "source_initialization_metadata"):
        assert not forbidden & _reach(graph, f"prismaquant.{lower}")
