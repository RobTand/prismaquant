"""Check cache library ownership and the compressed-tensors lane declaration."""
import ast
import json
from collections import Counter
from pathlib import Path

import pytest

from prismaquant import export_native_compressed, native_render_codec
from tools.ci.gate_select import dependencies

ROOT = Path(__file__).resolve().parents[1]
CACHES = ("prismaquant/perturbed_x_cache.py", "prismaquant/production_weight_cache.py")


@pytest.mark.parametrize("src", CACHES)
def test_single_source_library(src):
    owners = []
    for node in ast.parse((ROOT / "BUILD.bazel").read_text()).body:
        if isinstance(node, ast.Expr) and ast.unparse(node.value.func) == "pq_py_library":
            fields = {arg.arg: ast.literal_eval(arg.value) for arg in node.value.keywords
                      if arg.arg in {"srcs", "name"}}
            if src in fields["srcs"]:
                owners.append((fields["name"], fields["srcs"]))
    assert owners == [(src.removesuffix(".py"), [src])]


def test_cycle_sizes():
    members = json.loads((ROOT / "tools/ci/cycle_members.json").read_text())["members"]
    sizes = Counter(row["target"] for row in members.values())
    assert max(sizes.values(), default=0) <= 6
    assert sum(sizes.values()) <= 12


def test_caches_outside_cycles():
    members = json.loads((ROOT / "tools/ci/cycle_members.json").read_text())["members"]
    assert members.keys().isdisjoint(CACHES)


@pytest.mark.parametrize(("src", "forbidden"), zip(CACHES, (
    "prismaquant.production_weight_cache", "prismaquant.export_native_compressed",
)))
def test_cache_import_boundary(src, forbidden):
    imports, _ = dependencies((ROOT / src).read_text(), src, production=True)
    assert forbidden not in imports


def test_compressed_lane_declaration():
    spec = json.loads((ROOT / "prismaquant/serving_profile_specs/vllm_packed_moe.json").read_text())
    assert spec["export_lane"]["codec_formats_from"] == ["prismaquant.native_render_codec:EXPORTABLE_FORMATS"]


def test_exporter_uses_codec_formats():
    assert export_native_compressed.EXPORTABLE_FORMATS is native_render_codec.EXPORTABLE_FORMATS
