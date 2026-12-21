"""A mixed PQX menu (ATGQ1, BF16, FP8_E4M3, NVFP4) plans, renders and scores with Tessera blocked (R1 P1-02)."""
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = r"""
import sys
sys.modules["tessera"] = None  # any Tessera import fails
import torch
from dataclasses import asdict
from prismaquant import atgq_spec, pact_campaign_hessian, pact_campaign_probe  # noqa: F401  import without Tessera
from prismaquant.exl3_cache import Exl3Cache
from prismaquant.exl3_pool import CacheKey
from prismaquant.pact_campaign_plan import _exl3_format_entry, format_entry
from prismaquant.pact_campaign_probe import measure_b2, stage1_quantizers
from prismaquant.pact_campaign_wire import render_groups, scored_wires

menu = ["ATGQ1_KA4_M0000", "BF16", "FP8_E4M3", "NVFP4"]
assert [_exl3_format_entry(f)["q256"] for f in menu] == [1024, 4096, 2048, 1024]  # The PQX plan's entries.
for native in menu[1:]:  # Outside the PQX plan a native name is no trellis or Tessera format.
    try:
        format_entry(native)
    except ValueError:
        pass
    else:
        raise AssertionError(native)
weight = torch.randn(32, 64, generator=torch.Generator().manual_seed(3)).bfloat16()
key = CacheKey("p", 4, "atgq1_cubic", "src", "cal", "enc", 0.025, 19021, "refit_p2", "ieee_fp32", quant_format="atgq1")
tensors = {"ext.trellis": torch.randint(-2**15, 2**15, (4, 2, 64), dtype=torch.int16),
           "atgq1": torch.tensor(atgq_spec.MARKER, dtype=torch.int32),
           "su": torch.full((64,), 0.01, dtype=torch.float16), "sv": torch.ones(32, dtype=torch.float16)}
root = sys.argv[1]
cache = Exl3Cache(root)
cache.put_tensors(key, tensors)
catalog = {"ATGQ1_KA4_M0000": {"p": dict(cache_key=asdict(key), file=key.path, size=cache.get(key)["size"])}}
assert [g[0][0] for g in render_groups(catalog, menu, "p", root)] == menu
renders, cells = scored_wires({"p": weight}, menu, root, catalog, {}, {})
assert set(cells["p"]) == set(menu) and renders["p", "ATGQ1_KA4_M0000"].dtype == torch.float32
assert renders["p", "BF16"].dtype == torch.bfloat16 and torch.equal(renders["p", "BF16"], weight)
static, _ = stage1_quantizers({"p": set(menu)}, {"p": "dense"})
x = torch.randn(4, 64).bfloat16()
g = torch.randn(2, 4, 32)
scores, seen = measure_b2(torch.zeros(1, 4, dtype=torch.long), {}, renders, menu, {}, 2,
                          windows=[[(("p",), x, (weight,), g)]])
assert set(scores) == {("p", f) for f in menu} and scores["p", "BF16"] == 0.0 and scores["p", "NVFP4"] > 0
absent = {}  # An absent expert: trellis headers are verified, native leaves have no producer role.
for group in render_groups(catalog, menu, "p", root):
    for name, row in pact_campaign_probe._unrouted_cells({"p": weight}, [f for f, _ in group], root, catalog, {}).items():
        absent.setdefault(name, {}).update(row)
assert absent["p"].keys() == set(menu) and absent["p"]["NVFP4"] == {"shape": [32, 64], "render": "stock_quantizer"}
assert not any(name == "tessera" or name.startswith("tessera.") for name, mod in sys.modules.items() if mod)
print("OK")
"""


def test_mixed_pqx_menu_runs_with_tessera_blocked(tmp_path):
    result = subprocess.run([sys.executable, "-c", SCRIPT, str(tmp_path)], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0 and result.stdout.strip() == "OK", result.stderr[-2000:]

