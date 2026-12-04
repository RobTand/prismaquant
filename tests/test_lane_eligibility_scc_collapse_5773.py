"""Check the import boundaries and Bazel owners of Tessera lane eligibility."""
import ast
import json
from collections import Counter
from pathlib import Path

from tools.ci.gate_select import dependencies

ROOT = Path(__file__).resolve().parents[1]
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


def test_remaining_cycle_sizes():
    members = json.loads((ROOT / "tools/ci/cycle_members.json").read_text())["members"]
    sizes = Counter(row["target"] for row in members.values())
    assert max(sizes.values(), default=0) <= 6
    assert sum(sizes.values()) <= 14


def test_lane_import_boundaries():
    for path, forbidden in CUTS.items():
        imports, _ = dependencies((ROOT / path).read_text(), path, production=True)
        assert imports.isdisjoint(f"prismaquant.{name}" for name in forbidden), path
