"""WS-17 universal mixed-format pqx-1.0 producer, contract, binder, and hardware-profile tests."""
from __future__ import annotations

import json
from dataclasses import asdict

import pytest
import torch
from safetensors.torch import save_file

from prismaquant.exl3_cache import Exl3Cache
from prismaquant.exl3_compile import compile_pqx_checkpoint, read_checkpoint_headers
from prismaquant.exl3_pool import CacheKey
from prismaquant.exl3_spec import NATIVE_LEAF_FORMATS, native_linear_bytes, read_exl3_sidecar
from prismaquant.pact_campaign_mixed import pqx_codec
from prismaquant.pact_campaign_plan import _exl3_format_entry
from prismaquant.pact_campaign_wire import native_renders
from prismaquant.pact_platform_tiers import (
    PQX_HARDWARE_PROFILES,
    estimate_pqx_linear_ms,
    pqx_candidate_menu,
    pqx_dispatch_regime,
    resolve_pqx_hardware_profile,
)
from prismaquant.pact_v2_binder import PQX_RUNTIME, pqx_cohorts, validate_pqx_assignment
from prismaquant.pqx_native_encode import (
    dequant_native_pqx_leaf,
    encode_native_pqx_leaf,
    render_native_pqx_weight,
)
from prismaquant.utq_spec import validate_pqx_1_0
from tests.pqx_release_fixtures import CONFIG, PRIVATE, utq


@pytest.mark.parametrize("fmt", ["BF16", "FP8_E4M3", "FP8_E4M3_BLOCK", "MXFP8_E4M3", "NVFP4", "MXFP4"])
def test_native_encoder_wire_exact_and_vllm_pqx_zero_ulp_parity(fmt):
    """Every native PQX encoder produces valid wire planes matching vllm_pqx.delegate.dequant_native_reference to 0 ULP."""
    from vllm_pqx.delegate import DelegateKey, dequant_native_reference

    g = torch.Generator().manual_seed(42)
    w = (torch.randn((160, 160), generator=g) * 0.25).bfloat16()
    b = torch.randn((160,), generator=g).bfloat16()
    desc, tensors, pins = encode_native_pqx_leaf(fmt, w, bias=b)
    assert set(pins) == set(tensors) and "bias" in tensors
    ref_pq = dequant_native_pqx_leaf(fmt, tensors)
    assert ref_pq.shape == (160, 160) and ref_pq.dtype == torch.float64

    # Check quantization accuracy against original weights
    rel_err = (ref_pq - w.double()).norm() / w.double().norm()
    if fmt == "BF16":
        assert rel_err == 0.0
    elif fmt in ("FP8_E4M3", "FP8_E4M3_BLOCK", "MXFP8_E4M3"):
        assert rel_err < 0.05
    else:
        assert rel_err < 0.16

    # Check exact 0-ULP parity with vllm_pqx.delegate.dequant_native_reference
    if fmt != "BF16":
        if fmt == "FP8_E4M3":
            dkey = DelegateKey("fp8_e4m3", "channel")
            vllm_ref = dequant_native_reference(dkey, tensors["weight"], tensors["weight_scale"])
        elif fmt == "FP8_E4M3_BLOCK":
            dkey = DelegateKey("fp8_e4m3", "block", None, (128, 128), "weight_scale_inv")
            vllm_ref = dequant_native_reference(dkey, tensors["weight"], tensors["weight_scale_inv"])
        elif fmt == "MXFP8_E4M3":
            assert bool((tensors["weight_scale"] != 0xFF).all().item())
            dkey = DelegateKey("mxfp8_e4m3", "group", 32)
            vllm_ref = dequant_native_reference(dkey, tensors["weight"], tensors["weight_scale"])
        elif fmt == "NVFP4":
            dkey = DelegateKey("nvfp4", "tensor_group", 16)
            vllm_ref = dequant_native_reference(
                dkey, tensors["weight_packed"], tensors["weight_scale"], tensors["weight_global_scale"]
            )
        else:
            assert bool((tensors["weight_scale"] != 0xFF).all().item())
            dkey = DelegateKey("mxfp4", "group", 32)
            vllm_ref = dequant_native_reference(dkey, tensors["weight_packed"], tensors["weight_scale"])
        assert torch.equal(ref_pq, vllm_ref)

    # Zero-matrix edge case (must stay finite and never emit 0xFF or zero global_scale)
    _, z_tensors, _ = encode_native_pqx_leaf(fmt, torch.zeros((64, 64), dtype=torch.bfloat16))
    z_ref = dequant_native_pqx_leaf(fmt, z_tensors)
    assert torch.equal(z_ref, torch.zeros((64, 64), dtype=torch.float64))
    if "weight_global_scale" in z_tensors:
        assert float(z_tensors["weight_global_scale"].item()) > 0.0
    if fmt in ("MXFP4", "MXFP8_E4M3"):
        assert bool((z_tensors["weight_scale"] != 0xFF).all().item())

    # render_native_pqx_weight matches Stage-3 wire dequantization bit-for-bit
    assert torch.equal(render_native_pqx_weight(fmt, w), ref_pq.to(w.dtype))


def test_native_encoder_fail_closed_checks():
    bad_nan = torch.zeros((32, 32), dtype=torch.bfloat16)
    bad_nan[0, 0] = float("nan")
    with pytest.raises(ValueError, match="NaN or Inf"):
        encode_native_pqx_leaf("NVFP4", bad_nan)
    with pytest.raises(ValueError, match="divisible by 32"):
        encode_native_pqx_leaf("MXFP4", torch.zeros((32, 16), dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="divisible by 16"):
        encode_native_pqx_leaf("NVFP4", torch.zeros((32, 8), dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="unknown native PQX format"):
        encode_native_pqx_leaf("INT3_FAKE", torch.zeros((32, 32), dtype=torch.bfloat16))


def test_universal_mixed_compile_pqx_checkpoint_roundtrips_through_vllm_pqx(tmp_path):
    """Single pqx-1.0 checkpoint combining UTQ1 + NVFP4 + MXFP4 + FP8 (channel & block) + MXFP8 + BF16
    across standalone Linear, stacked QKV/gate_up, and heterogeneous FusedMoE compiles and validates cleanly."""
    from vllm_pqx.spec import load_and_validate_checkpoint

    g = torch.Generator().manual_seed(77)
    src = tmp_path / "src"
    src.mkdir()
    h, inter = 128, 128
    leaf_shapes = {
        # Stacked QKV: UTQ1 + NVFP4 + FP8_E4M3_BLOCK
        "model.layers.0.self_attn.q_proj": (h, h),
        "model.layers.0.self_attn.k_proj": (h, h),
        "model.layers.0.self_attn.v_proj": (h, h),
        # Standalone Linear: MXFP8_E4M3
        "model.layers.0.self_attn.o_proj": (h, h),
        # Stacked gate_up: FP8_E4M3 + MXFP4
        "model.layers.0.mlp.gate_proj": (inter, h),
        "model.layers.0.mlp.up_proj": (inter, h),
        # Standalone Linear: BF16
        "model.layers.0.mlp.down_proj": (h, inter),
        # Heterogeneous FusedMoE experts: E0=UTQ1, E1=NVFP4, E2=MXFP4, E3=FP8_E4M3_BLOCK, E4=MXFP8_E4M3, E5=BF16
        "model.layers.1.mlp.experts.0.gate_proj": (inter, h),
        "model.layers.1.mlp.experts.0.up_proj": (inter, h),
        "model.layers.1.mlp.experts.0.down_proj": (h, inter),
        "model.layers.1.mlp.experts.1.gate_proj": (inter, h),
        "model.layers.1.mlp.experts.1.up_proj": (inter, h),
        "model.layers.1.mlp.experts.1.down_proj": (h, inter),
        "model.layers.1.mlp.experts.2.gate_proj": (inter, h),
        "model.layers.1.mlp.experts.2.up_proj": (inter, h),
        "model.layers.1.mlp.experts.2.down_proj": (h, inter),
        "model.layers.1.mlp.experts.3.gate_proj": (inter, h),
        "model.layers.1.mlp.experts.3.up_proj": (inter, h),
        "model.layers.1.mlp.experts.3.down_proj": (h, inter),
        "model.layers.1.mlp.experts.4.gate_proj": (inter, h),
        "model.layers.1.mlp.experts.4.up_proj": (inter, h),
        "model.layers.1.mlp.experts.4.down_proj": (h, inter),
        "model.layers.1.mlp.experts.5.gate_proj": (inter, h),
        "model.layers.1.mlp.experts.5.up_proj": (inter, h),
        "model.layers.1.mlp.experts.5.down_proj": (h, inter),
    }
    weights = {f"{k}.weight": (torch.randn(shape, generator=g) * 0.2).bfloat16() for k, shape in leaf_shapes.items()}
    weights["model.norm.weight"] = torch.ones((h,), dtype=torch.bfloat16)
    save_file(weights, str(src / "model.safetensors"))
    (src / "config.json").write_text(json.dumps(CONFIG))

    pool = tmp_path / "pool"
    cache = Exl3Cache(pool)

    def put_utq(leaf_name: str, k: int, n: int) -> dict:
        entry = utq(4, k=k, n=n)
        key = CacheKey(
            leaf_name, 4, "utq1_cubic", "src", "cal", "enc", 0.025, 19021, "refit_p2", "ieee_fp32",
            quant_format="utq1", scale_fit="kl_kfac_full",
        )
        cache.put_tensors(key, entry.tensors)
        return dict(
            format="UTQ1_KA4_M0000",
            cache_key=asdict(key),
            size=cache.get(key)["size"],
            sha256=cache.entry_digests(key)[0],
        )

    allocation = {
        "model.layers.0.self_attn.q_proj": put_utq("model.layers.0.self_attn.q_proj", h, h),
        "model.layers.0.self_attn.k_proj": dict(format="NVFP4"),
        "model.layers.0.self_attn.v_proj": dict(format="FP8_E4M3_BLOCK"),
        "model.layers.0.self_attn.o_proj": dict(format="MXFP8_E4M3"),
        "model.layers.0.mlp.gate_proj": dict(format="FP8_E4M3"),
        "model.layers.0.mlp.up_proj": dict(format="MXFP4"),
        "model.layers.0.mlp.down_proj": dict(format="BF16"),
        "model.layers.1.mlp.experts.0.gate_proj": put_utq("model.layers.1.mlp.experts.0.gate_proj", h, inter),
        "model.layers.1.mlp.experts.0.up_proj": put_utq("model.layers.1.mlp.experts.0.up_proj", h, inter),
        "model.layers.1.mlp.experts.0.down_proj": put_utq("model.layers.1.mlp.experts.0.down_proj", inter, h),
        "model.layers.1.mlp.experts.1.gate_proj": dict(format="NVFP4"),
        "model.layers.1.mlp.experts.1.up_proj": dict(format="NVFP4"),
        "model.layers.1.mlp.experts.1.down_proj": dict(format="NVFP4"),
        "model.layers.1.mlp.experts.2.gate_proj": dict(format="MXFP4"),
        "model.layers.1.mlp.experts.2.up_proj": dict(format="MXFP4"),
        "model.layers.1.mlp.experts.2.down_proj": dict(format="MXFP4"),
        "model.layers.1.mlp.experts.3.gate_proj": dict(format="FP8_E4M3_BLOCK"),
        "model.layers.1.mlp.experts.3.up_proj": dict(format="FP8_E4M3_BLOCK"),
        "model.layers.1.mlp.experts.3.down_proj": dict(format="FP8_E4M3_BLOCK"),
        "model.layers.1.mlp.experts.4.gate_proj": dict(format="MXFP8_E4M3"),
        "model.layers.1.mlp.experts.4.up_proj": dict(format="MXFP8_E4M3"),
        "model.layers.1.mlp.experts.4.down_proj": dict(format="MXFP8_E4M3"),
        "model.layers.1.mlp.experts.5.gate_proj": dict(format="BF16"),
        "model.layers.1.mlp.experts.5.up_proj": dict(format="BF16"),
        "model.layers.1.mlp.experts.5.down_proj": dict(format="BF16"),
    }

    out = tmp_path / "release"
    result = compile_pqx_checkpoint(src, pool, allocation, out, private=PRIVATE, sidecar_compression="zstd")
    assert set(result["summary"]["must_understand"]) >= {"custom_rotation", "native_fp8_fp4", "utq1"}

    # Validate via prismaquant validator AND via pinned vllm_pqx reader
    shards, markers, _, _ = read_checkpoint_headers(out)
    cfg = json.loads((out / "config.json").read_text())
    sidecar = read_exl3_sidecar(out)
    validate_pqx_1_0(cfg, sidecar, shards, markers)

    spec = load_and_validate_checkpoint(out)
    formats_found = {leaf.quant_format for leaf in spec.leaves.values()}
    assert formats_found == {"utq1", "nvfp4", "mxfp4", "fp8_e4m3", "mxfp8_e4m3", "bf16"}
    assert spec.leaves["model.layers.0.self_attn.v_proj"].plan.weight_scale_name == "weight_scale_inv"
    assert spec.leaves["model.layers.0.mlp.gate_proj"].plan.weight_scale_name == "weight_scale"


def test_binder_admits_native_and_heterogeneous_moe_experts_and_enforces_tokens():
    """validate_pqx_assignment supports all-native and heterogeneous UTQ1+native+BF16 MoE with exact bytes."""
    units = {}
    for e in range(4):
        for p in ("gate", "up", "down"):
            name = f"L0.experts.{e}.{p}_proj"
            units[name] = dict(
                structure="routed_moe",
                in_features=128 if p != "down" else 256,
                out_features=256 if p != "down" else 128,
                moe_role=["L0", e, p],
                tp_axis="row" if p == "down" else "column",
            )
    _, roles = pqx_cohorts(units, True, compat_profile="extended", must_understand=["per_expert_mixed_k", "native_fp8_fp4"])

    # All-NVFP4 MoE (no per_expert_mixed_k needed, native_fp8_fp4 required)
    all_nvfp4 = dict.fromkeys(units, "NVFP4")
    wire, res = validate_pqx_assignment(
        all_nvfp4, units, roles, True, 2,
        compat_profile="extended", must_understand=["native_fp8_fp4"], runtime=PQX_RUNTIME,
    )
    expected_wire = sum(
        native_linear_bytes("NVFP4", u["in_features"], u["out_features"]).disk_bytes for u in units.values()
    )
    # Each TP rank replicates the 4 B scalar weight_global_scale [1] per NVFP4 leaf.
    assert wire == expected_wire and res[0] == res[1] and res[0] * 2 == wire + len(units) * 4

    # Missing native_fp8_fp4 token fails closed
    with pytest.raises(ValueError, match="native_fp8_fp4"):
        validate_pqx_assignment(
            all_nvfp4, units, roles, True, 2,
            compat_profile="extended", must_understand=[], runtime=PQX_RUNTIME,
        )

    # Heterogeneous MoE: E0=UTQ1, E1=MXFP4, E2=FP8_E4M3_BLOCK, E3=BF16
    per_e = {0: "UTQ1_KA4_M0000", 1: "MXFP4", 2: "FP8_E4M3_BLOCK", 3: "BF16"}
    mixed = {n: per_e[roles[n][1]] for n in units}
    wire_m, res_m = validate_pqx_assignment(
        mixed, units, roles, True, 2,
        compat_profile="extended", must_understand=["per_expert_mixed_k", "native_fp8_fp4"], runtime=PQX_RUNTIME,
    )
    assert wire_m > 0 and res_m[0] == res_m[1]

    # Missing per_expert_mixed_k fails closed for heterogeneous MoE
    with pytest.raises(ValueError, match="per_expert_mixed_k"):
        validate_pqx_assignment(
            mixed, units, roles, True, 2,
            compat_profile="extended", must_understand=["native_fp8_fp4"], runtime=PQX_RUNTIME,
        )


def test_plan_wire_and_mixed_codec_support_all_six_native_formats():
    """All 6 native PQX formats work cleanly through _exl3_format_entry, pqx_codec, and native_renders."""
    expected_q256 = {
        "BF16": 4096,
        "FP8_E4M3": 2048,
        "FP8_E4M3_BLOCK": 2048,
        "MXFP8_E4M3": 2048,
        "NVFP4": 1024,
        "MXFP4": 1024,
    }
    assert set(NATIVE_LEAF_FORMATS) == set(expected_q256)
    for fmt, q256 in expected_q256.items():
        assert _exl3_format_entry(fmt)["q256"] == q256
    assert pqx_codec("FP8_E4M3_BLOCK") == "fp8_e4m3"
    assert pqx_codec("MXFP4") == "mxfp4"
    assert pqx_codec("MXFP8_E4M3") == "mxfp8_e4m3"

    w = torch.randn((128, 128), generator=torch.Generator().manual_seed(9)).bfloat16()
    renders, cells = native_renders({"proj": w}, list(expected_q256))
    assert set(cells["proj"]) == set(expected_q256)
    for fmt in expected_q256:
        assert renders["proj", fmt].shape == (128, 128) and renders["proj", fmt].dtype == torch.bfloat16


def test_six_hardware_aware_pact_v2_profiles():
    """All 6 PQX hardware profiles enforce UMA tiering, HW-maximal dispatch regimes, and roofline ordering."""
    assert set(PQX_HARDWARE_PROFILES) == {
        "gb10", "rtx3080_sm86", "ada_sm89", "rx9070xt_gfx1201", "strix_halo_gfx1151", "apple_m5_metal",
    }

    # UMA vs discrete host spill policy
    for uma_name in ("gb10", "strix_halo_gfx1151", "apple_m5_metal"):
        p = resolve_pqx_hardware_profile(uma_name)
        assert p.is_uma is True and p.host_spill_allowed is False
    for disc_name in ("rtx3080_sm86", "ada_sm89", "rx9070xt_gfx1201"):
        p = resolve_pqx_hardware_profile(disc_name)
        assert p.is_uma is False and p.host_spill_allowed is True

    # Dispatch regimes across decode (M=1, M=8) and prefill (M=64, M=512)
    assert pqx_dispatch_regime("gb10", "NVFP4", 1) == "native_gemv"
    assert pqx_dispatch_regime("gb10", "NVFP4", 64) == "hw_fp4"
    assert pqx_dispatch_regime("gb10", "MXFP8_E4M3", 64) == "hw_fp8"
    assert pqx_dispatch_regime("ada_sm89", "FP8_E4M3_BLOCK", 64) == "hw_fp8"
    assert pqx_dispatch_regime("ada_sm89", "NVFP4", 64) == "dequant_blas"
    assert pqx_dispatch_regime("rx9070xt_gfx1201", "FP8_E4M3", 64) == "hw_fp8"
    assert pqx_dispatch_regime("rx9070xt_gfx1201", "MXFP4", 64) == "dequant_blas"
    assert pqx_dispatch_regime("rtx3080_sm86", "FP8_E4M3", 64) == "dequant_blas"
    assert pqx_dispatch_regime("strix_halo_gfx1151", "NVFP4", 4) == "native_gemv"
    assert pqx_dispatch_regime("strix_halo_gfx1151", "NVFP4", 64) == "dequant_blas"
    assert pqx_dispatch_regime("apple_m5_metal", "MXFP4", 1) == "native_gemv"
    assert pqx_dispatch_regime("apple_m5_metal", "FP8_E4M3", 128) == "dequant_blas"

    # Candidate menus include UTQ1 + all native formats + BF16
    for name in PQX_HARDWARE_PROFILES:
        menu = pqx_candidate_menu(name)
        assert "UTQ1_KA4_M0000" in menu and "NVFP4" in menu and "MXFP4" in menu and "FP8_E4M3" in menu and "BF16" in menu

    # Roofline latency checks: decode M=1 is bandwidth-ordered (4-bit < 8-bit < 16-bit) on every silicon
    for name in PQX_HARDWARE_PROFILES:
        t4 = estimate_pqx_linear_ms(name, "NVFP4", 4096, 4096, 1)
        t8 = estimate_pqx_linear_ms(name, "FP8_E4M3", 4096, 4096, 1)
        t16 = estimate_pqx_linear_ms(name, "BF16", 4096, 4096, 1)
        assert t4 < t8 < t16

    # Prefill M=512 on Blackwell (gb10): HW FP4 < HW FP8 < BF16
    assert (
        estimate_pqx_linear_ms("gb10", "NVFP4", 4096, 4096, 512)
        < estimate_pqx_linear_ms("gb10", "FP8_E4M3", 4096, 4096, 512)
        < estimate_pqx_linear_ms("gb10", "BF16", 4096, 4096, 512)
    )
    # Prefill M=512 on RDNA 4 (rx9070xt_gfx1201): HW FP8 < BF16
    assert (
        estimate_pqx_linear_ms("rx9070xt_gfx1201", "FP8_E4M3", 4096, 4096, 512)
        < estimate_pqx_linear_ms("rx9070xt_gfx1201", "BF16", 4096, 4096, 512)
    )
