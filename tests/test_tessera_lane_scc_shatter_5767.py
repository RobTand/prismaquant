"""Keep JSON lane lookups and policy readers outside the Tessera import cycles."""
import ast
from pathlib import Path

from tools.ci.gate_select import dependencies

ROOT = Path(__file__).resolve().parents[1]


def test_tessera_library_owners():
    rules = {}
    for node in ast.parse((ROOT / "BUILD.bazel").read_text()).body:
        if isinstance(node, ast.Expr) and ast.unparse(node.value.func) == "pq_py_library":
            fields = {arg.arg: ast.literal_eval(arg.value) for arg in node.value.keywords
                      if arg.arg in {"name", "srcs"}}
            rules[fields["name"]] = fields["srcs"]
    cycles = {src: name for name, srcs in rules.items() if name.endswith("_cycle") for src in srcs}
    for name in ("joint_served_activation", "measured_runtime_prices", "rung_allowability",
                 "shape_runtime_prices", "tessera_expert_projection", "tessera_route_receipt",
                 "tessera_route_trace_gate", "tessera_serving_scope"):
        target = f"prismaquant/{name}"
        src = target + ".py"
        assert src not in cycles, f"{src} belongs to {cycles[src]}"
        assert rules[target] == [src]


def test_tessera_import_edges():
    for path, forbidden in (
        ("prismaquant/shipcard.py", {"lane_spec"}),
        ("prismaquant/tessera_expert_projection.py", {"lane_spec"}),
        ("prismaquant/tessera_render.py", {"lane_spec", "format_registry", "tessera_lane"}),
        ("prismaquant/tessera_lane.py", {"lane_spec"}),
        ("prismaquant/tessera_formats.py", {"format_registry"}),
        ("prismaquant/tessera_menu.py", {"format_registry", "joint_served_activation"}),
        ("prismaquant/shape_runtime_prices.py", {"tessera_lane"}),
        ("prismaquant/tessera_route_receipt.py", {"shipcard"}),
        ("prismaquant/joint_served_activation.py", {"format_registry"}),
    ):
        imports, _ = dependencies((ROOT / path).read_text(), path, production=True)
        assert imports.isdisjoint(f"prismaquant.{name}" for name in forbidden), path


def test_lane_declarations_do_not_load_plugins():
    source = (ROOT / "prismaquant/lane_declarations.py").read_text()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Call):
            assert ast.unparse(node.func).split(".")[-1] not in {"import_module", "__import__"}


# --- moved from test_lane_eligibility_scc_collapse_5773.py -------------------------
# Check the import boundaries and Bazel owners of Tessera lane eligibility.

CUTS = {
    "prismaquant/lane_eligibility.py": {"tessera_runtime_contract", "tessera_render"},
    "prismaquant/tessera_serving_runtime_pin.py": {"tessera_runtime_contract"},
    "prismaquant/tessera_formats.py": {"tessera_menu", "lane_eligibility", "tessera_runtime_contract",
                                      "tessera_render", "tessera_footprint", "tessera_wire_plan"},
    "prismaquant/tessera_footprint.py": {"tessera_menu"},
    "prismaquant/tessera_menu.py": {"tessera_render"},
    "prismaquant/tessera_render.py": set(),
    "prismaquant/tessera_runtime_contract.py": set(),
    "prismaquant/tessera_wire_plan.py": {"lane_eligibility", "tessera_runtime_contract",
                                        "tessera_menu", "tessera_footprint", "tessera_render"},
}

def test_each_source_has_one_library():
    owners = {src: [] for src in CUTS}
    for node in ast.parse((ROOT / "BUILD.bazel").read_text()).body:
        if isinstance(node, ast.Expr) and ast.unparse(node.value.func) == "pq_py_library":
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
