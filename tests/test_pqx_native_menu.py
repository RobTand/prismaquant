"""A mixed PQX menu (URTQ1, BF16, FP8_E4M3, FP8_E4M3_BLOCK) plans, renders and scores with Tessera blocked (R1 P1-02)."""
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = r"""
import sys
sys.modules["tessera"] = None  # any Tessera import fails
import torch
from dataclasses import asdict
from prismaquant import urtq_spec, pact_campaign_hessian, pact_campaign_probe  # noqa: F401  import without Tessera
from prismaquant.pqx_cache import PqxCache
from prismaquant.pqx_pool import CacheKey
from prismaquant.pact_campaign_plan import _pqx_format_entry, format_entry
from prismaquant.pact_campaign_probe import measure_b2, stage1_quantizers
from prismaquant.pact_campaign_wire import render_groups, scored_wires

menu = ["URTQ1_KA4_M0000", "BF16", "FP8_E4M3", "FP8_E4M3_BLOCK"]
assert [_pqx_format_entry(f)["q256"] for f in menu] == [1024, 4096, 2048, 2048]  # The PQX plan's entries.
for native in menu[1:]:  # Outside the PQX plan a native name is no trellis or Tessera format.
    try:
        format_entry(native)
    except ValueError:
        pass
    else:
        raise AssertionError(native)
torch.manual_seed(3)
key = CacheKey("p", 4, "urtq1_cubic", "src", "cal", "enc", 0.025, 19021, "refit_p2", "ieee_fp32", quant_format="urtq1")
tensors = {"ext.trellis": torch.randint(-2**15, 2**15, (4, 2, 64), dtype=torch.int16),
           "urtq1": torch.tensor(urtq_spec.URTQ1_MARKER, dtype=torch.int32),
           "su": torch.full((64,), 0.01, dtype=torch.float16), "sv": torch.ones(32, dtype=torch.float16)}
weight = (1.1 * urtq_spec.render_urtq1(tensors["ext.trellis"], tensors["su"], tensors["sv"], 4)).bfloat16()
root = sys.argv[1]
cache = PqxCache(root)
cache.put_tensors(key, tensors)
catalog = {"URTQ1_KA4_M0000": {"p": dict(cache_key=asdict(key), file=key.path, size=cache.get(key)["size"])}}
assert [g[0][0] for g in render_groups(catalog, menu, "p", root)] == menu
renders, cells = scored_wires({"p": weight}, menu, root, catalog, {}, {})
assert set(cells["p"]) == set(menu) and renders["p", "URTQ1_KA4_M0000"].dtype == torch.float32
assert renders["p", "BF16"].dtype == torch.bfloat16 and torch.equal(renders["p", "BF16"], weight)
static, _ = stage1_quantizers({"p": set(menu)}, {"p": "dense"})
x = torch.randn(4, 64).bfloat16()
g = torch.randn(2, 4, 32)
scores, seen = measure_b2(torch.zeros(1, 4, dtype=torch.long), {}, renders, menu, {}, 2,
                          windows=[[(("p",), x, (weight,), g)]])
assert set(scores) == {("p", f) for f in menu} and scores["p", "BF16"] == 0.0 and scores["p", "FP8_E4M3_BLOCK"] > 0
absent = {}  # An absent expert: trellis headers are verified, native leaves have no producer role.
for group in render_groups(catalog, menu, "p", root):
    for name, row in pact_campaign_probe._unrouted_cells({"p": weight}, [f for f, _ in group], root, catalog, {}).items():
        absent.setdefault(name, {}).update(row)
assert absent["p"].keys() == set(menu) and absent["p"]["FP8_E4M3_BLOCK"] == {"shape": [32, 64], "render": "stock_quantizer"}
assert not any(name == "tessera" or name.startswith("tessera.") for name, mod in sys.modules.items() if mod)
print("OK")
"""


def test_mixed_pqx_menu_runs_with_tessera_blocked(tmp_path):
    result = subprocess.run([sys.executable, "-c", SCRIPT, str(tmp_path)], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0 and result.stdout.strip() == "OK", result.stderr[-2000:]


def test_a_mixed_menu_passes_the_stage1_roster_catalog_and_reservation(tmp_path):
    """R2 #4: the PQX lane validates only the physical trellis records against the pool; native leaves come from the
    plan and reserve their stock-quantizer render without a producer file."""
    from dataclasses import asdict
    import pytest
    import torch
    from prismaquant import urtq_spec
    from prismaquant.digests import DIRECT_ASCII_STRICT as codec
    from prismaquant.pqx_cache import PqxCache
    from prismaquant.pqx_pool import CacheKey
    from prismaquant.pact_campaign_io import write
    from prismaquant.pact_campaign_probe import stage1_wires
    from prismaquant.pact_campaign_wire import render_groups
    from prismaquant.pact_campaign_workspace import NATIVE_RENDER_FP32_COPIES, stage1_space

    menu = ["URTQ1_KA4_M0000", "BF16", "FP8_E4M3", "FP8_E4M3_BLOCK"]
    weight = torch.randn(32, 64, generator=torch.Generator().manual_seed(3)).bfloat16()
    key = CacheKey("p", 4, "urtq1_cubic", "src", "cal", "enc", 0.025, 19021, "refit_p2", "ieee_fp32", quant_format="urtq1")
    tensors = {"ext.trellis": torch.zeros(4, 2, 64, dtype=torch.int16),
               "urtq1": torch.tensor(urtq_spec.URTQ1_MARKER, dtype=torch.int32),
               "su": torch.full((64,), 0.01, dtype=torch.float16), "sv": torch.ones(32, dtype=torch.float16)}
    cache = PqxCache(tmp_path / "pool")
    cache.put_tensors(key, tensors)
    record = dict(cache_key=asdict(key), file=key.path, size=cache.get(key)["size"])
    plan = dict(lane="pqx", stacks={})

    def roster(catalog, name):
        shard = write(tmp_path, f"{name}.json", codec.encoded(dict(inputs={}, catalog=catalog, pools=["pool"])))
        return [(dict(wire_shard=shard), dict(module="m"), ["p"], menu)]

    (root, catalog), = stage1_wires(roster({menu[0]: {"p": record}}, "ok"), tmp_path, plan)
    assert catalog.keys() == {menu[0]}
    for group in render_groups(catalog, menu, "p", root):
        fmt = group[0][0]
        charge = stage1_space({"p": weight}, catalog.get(fmt, {}), cuda=True, sigma_bytes=0, graph_bytes=0)
        native = fmt != menu[0]
        assert charge.renders == (weight.nbytes if native else 4 * weight.numel())
        assert not native or charge.decode == NATIVE_RENDER_FP32_COPIES * 4 * weight.numel()
    with pytest.raises(ValueError, match="no producer record"):  # A producer file for a native leaf is refused.
        stage1_wires(roster({menu[0]: {"p": record}, "BF16": {"p": record}}, "native"), tmp_path, plan)
    with pytest.raises(ValueError, match="format roster differs"):  # The trellis record must be there.
        stage1_wires(roster({}, "missing"), tmp_path, plan)
