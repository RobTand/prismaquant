"""Keep JSON lane lookups and policy readers outside the Tessera import cycles."""
import ast
import json
from collections import Counter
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


def test_lane_cycle_sizes():
    members = json.loads((ROOT / "tools/ci/cycle_members.json").read_text())["members"]
    sizes = Counter(member["target"] for member in members.values())
    assert max(sizes.values(), default=0) <= 7
    assert sum(sizes.values()) <= 21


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
