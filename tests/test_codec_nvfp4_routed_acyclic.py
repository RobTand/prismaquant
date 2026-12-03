"""Keep the NVFP4 codec independent of export orchestration (#5665)."""
import json
from pathlib import Path

import torch

from prismaquant import format_registry, mxfp4_widen, native_render_codec, nvfp4_activation_contract
from tools.ci.gate_select import dependencies

ROOT = Path(__file__).resolve().parents[1]
CUT_IMPORTS = {
    "prismaquant/format_registry.py": {"native_render_codec", "native_render_levers"},
    "prismaquant/stock_formats.py": {"native_render_codec", "native_render_levers"},
    "prismaquant/nvfp4_activation_contract.py": {"format_registry", "measure_quant_cost"},
    "prismaquant/native_render_levers.py": {"native_render_codec", "nvfp4_activation_contract"},
    "prismaquant/native_render_codec.py": {"export_batched_gptq"},
    "prismaquant/routed_experts.py": {"export_native_compressed"},
    "prismaquant/mxfp4_widen.py": {"nvfp4_activation_contract"},
    "prismaquant/production_weight_cache.py": {"emu_forward_kl"},
    "prismaquant/export_native_compressed.py": {"read_traffic"},
}


def test_cut_direct_imports():
    for path, forbidden in CUT_IMPORTS.items():
        imports, _ = dependencies((ROOT / path).read_text(), path, production=True)
        found = sorted(name for name in forbidden if f"prismaquant.{name}" in imports)
        assert not found, f"{path} imports {found}"


def test_freed_modules_have_singleton_components():
    members = json.loads((ROOT / "tools/ci/cycle_members.json").read_text())["members"]
    for path in (
        "prismaquant/checkpoint_read_traffic.py", "prismaquant/emu_forward_kl.py",
        "prismaquant/export_batched_gptq.py", "prismaquant/format_grids.py",
        "prismaquant/mxfp4_widen.py", "prismaquant/native_render_codec.py",
        "prismaquant/native_render_levers.py", "prismaquant/native_render_policies.py",
        "prismaquant/packed_expert_split.py", "prismaquant/read_traffic.py",
        "prismaquant/registry_nvfp4.py", "prismaquant/routed_experts.py",
        "prismaquant/torch_types.py",
    ):
        assert (ROOT / path).is_file()
        assert path not in members, f"{path} belongs to {members[path]['target']}"


def test_e2m1_wire_bytes_and_registry_render(monkeypatch):
    levels = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
    assert mxfp4_widen._E2M1_POSITIVE is nvfp4_activation_contract._E2M1_POSITIVE
    assert nvfp4_activation_contract._E2M1_POSITIVE == levels
    monkeypatch.setenv("PRISMAQUANT_NVFP4_SCALE_RULE", "static_6")
    weight = torch.tensor([(*levels, *(-v for v in levels))])
    packed, scales, divisor = native_render_codec.quantize_dequantize_nvfp4(
        weight, levers=format_registry.registry_rtn_levers())
    assert packed.tolist() == [[0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE]]
    assert scales.view(torch.uint8).tolist() == [[0x7E]]
    # The divisor is the reciprocal of the rounded FP32 global scale.
    assert divisor.view(torch.int32).tolist() == [0x43DFFFFF]
    rendered = format_registry.get_format("NVFP4").quantize_dequantize(weight)
    assert torch.equal(rendered.view(torch.uint8), weight.view(torch.uint8))
