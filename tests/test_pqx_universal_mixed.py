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

    # Heterogeneous MoE with ONE UTQ1 rate + native formats does NOT require per_expert_mixed_k (P1-16)
    per_e = {0: "UTQ1_KA4_M0000", 1: "MXFP4", 2: "FP8_E4M3_BLOCK", 3: "BF16"}
    mixed = {n: per_e[roles[n][1]] for n in units}
    wire_m, res_m = validate_pqx_assignment(
        mixed, units, roles, True, 2,
        compat_profile="extended", must_understand=["native_fp8_fp4"], runtime=PQX_RUNTIME,
    )
    assert wire_m > 0 and res_m[0] == res_m[1]

    # TWO distinct UTQ1 rates + native experts DOES require per_expert_mixed_k
    per_e_two_utq = {0: "UTQ1_KA4_M0000", 1: "UTQ1_KA3_M0000", 2: "FP8_E4M3_BLOCK", 3: "BF16"}
    mixed_two = {n: per_e_two_utq[roles[n][1]] for n in units}
    with pytest.raises(ValueError, match="per_expert_mixed_k"):
        validate_pqx_assignment(
            mixed_two, units, roles, True, 2,
            compat_profile="extended", must_understand=["native_fp8_fp4"], runtime=PQX_RUNTIME,
        )
    wire_m2, res_m2 = validate_pqx_assignment(
        mixed_two, units, roles, True, 2,
        compat_profile="extended", must_understand=["per_expert_mixed_k", "native_fp8_fp4"], runtime=PQX_RUNTIME,
    )
    assert wire_m2 > 0 and res_m2[0] == res_m2[1]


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
    # P1-14: block FP8 keeps a distinct codec tag from channel FP8
    assert pqx_codec("FP8_E4M3") == "fp8_e4m3"
    assert pqx_codec("FP8_E4M3_BLOCK") == "fp8_e4m3_block"
    assert pqx_codec("MXFP4") == "mxfp4"
    assert pqx_codec("MXFP8_E4M3") == "mxfp8_e4m3"

    w = torch.randn((128, 128), generator=torch.Generator().manual_seed(9)).bfloat16()
    renders, cells = native_renders({"proj": w}, list(expected_q256))
    assert set(cells["proj"]) == set(expected_q256)
    for fmt in expected_q256:
        assert renders["proj", fmt].shape == (128, 128) and renders["proj", fmt].dtype == torch.bfloat16


def test_seven_hardware_aware_pact_v2_profiles():
    """All 7 PQX hardware profiles enforce UMA vs discrete tiering, HW-maximal dispatch regimes, and roofline ordering."""
    assert set(PQX_HARDWARE_PROFILES) == {
        "gb10", "blackwell_sm120", "rtx3080_sm86", "ada_sm89",
        "rx9070xt_gfx1201", "strix_halo_gfx1151", "apple_m5_metal",
    }

    # P1-20: UMA vs discrete host spill policy (Blackwell UMA gb10 != Blackwell discrete sm_120)
    for uma_name in ("gb10", "strix_halo_gfx1151", "apple_m5_metal"):
        p = resolve_pqx_hardware_profile(uma_name)
        assert p.is_uma is True and p.host_spill_allowed is False
    for disc_name in ("blackwell_sm120", "rtx3080_sm86", "ada_sm89", "rx9070xt_gfx1201"):
        p = resolve_pqx_hardware_profile(disc_name)
        assert p.is_uma is False and p.host_spill_allowed is True
    assert resolve_pqx_hardware_profile("sm_120").name == "blackwell_sm120"
    assert resolve_pqx_hardware_profile("sm_121a").name == "gb10"

    # P1-1: GB10 (sm_121a) tracks has_hw_mxfp4=False separately from has_hw_fp4=True (WS-16 live receipt).
    gb10 = resolve_pqx_hardware_profile("gb10")
    assert gb10.has_hw_fp4 is True and gb10.has_hw_mxfp4 is False and gb10.has_hw_fp8 is True
    sm120 = resolve_pqx_hardware_profile("blackwell_sm120")
    assert sm120.has_hw_fp4 is True and sm120.has_hw_mxfp4 is True and sm120.has_hw_fp8 is True
    for non_bw in ("rtx3080_sm86", "ada_sm89", "rx9070xt_gfx1201", "strix_halo_gfx1151", "apple_m5_metal"):
        p_non_bw = resolve_pqx_hardware_profile(non_bw)
        assert p_non_bw.has_hw_fp4 is False and p_non_bw.has_hw_mxfp4 is False

    # Dispatch regimes across decode (M=1, M=8) and prefill (M=64, M=512); P1-1 block/MXFP8 & GB10 MXFP4 -> dequant_blas
    assert pqx_dispatch_regime("gb10", "NVFP4", 1) == "native_gemv"
    assert pqx_dispatch_regime("gb10", "NVFP4", 64) == "hw_fp4"
    assert pqx_dispatch_regime("gb10", "MXFP4", 64) == "dequant_blas"
    assert pqx_dispatch_regime("blackwell_sm120", "MXFP4", 64) == "hw_fp4"
    assert pqx_dispatch_regime("gb10", "FP8_E4M3", 64) == "hw_fp8"
    assert pqx_dispatch_regime("gb10", "FP8_E4M3_BLOCK", 64) == "dequant_blas"
    assert pqx_dispatch_regime("gb10", "MXFP8_E4M3", 64) == "dequant_blas"
    assert estimate_pqx_linear_ms("gb10", "NVFP4", 4096, 4096, 512) < estimate_pqx_linear_ms("gb10", "MXFP4", 4096, 4096, 512)
    assert pqx_dispatch_regime("ada_sm89", "FP8_E4M3", 64) == "hw_fp8"
    assert pqx_dispatch_regime("ada_sm89", "FP8_E4M3_BLOCK", 64) == "dequant_blas"
    assert pqx_dispatch_regime("ada_sm89", "NVFP4", 64) == "dequant_blas"
    assert pqx_dispatch_regime("rx9070xt_gfx1201", "FP8_E4M3", 64) == "hw_fp8"
    assert pqx_dispatch_regime("rx9070xt_gfx1201", "FP8_E4M3_BLOCK", 64) == "dequant_blas"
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

    # Prefill M=512 on Blackwell (gb10 & sm_120): HW FP4 < HW FP8 < BF16
    for bw_name in ("gb10", "blackwell_sm120"):
        assert (
            estimate_pqx_linear_ms(bw_name, "NVFP4", 4096, 4096, 512)
            < estimate_pqx_linear_ms(bw_name, "FP8_E4M3", 4096, 4096, 512)
            < estimate_pqx_linear_ms(bw_name, "BF16", 4096, 4096, 512)
        )
    # Prefill M=512 on RDNA 4 (rx9070xt_gfx1201): HW FP8 < BF16
    assert (
        estimate_pqx_linear_ms("rx9070xt_gfx1201", "FP8_E4M3", 4096, 4096, 512)
        < estimate_pqx_linear_ms("rx9070xt_gfx1201", "BF16", 4096, 4096, 512)
    )


def test_p1_18_extreme_range_native_encode_and_overflow_rejection():
    """P1-18: extreme small/large weights stay accurate and un-saturated; unrepresentable overflow fails closed."""
    g = torch.Generator().manual_seed(18)
    base = torch.randn((32, 32), generator=g, dtype=torch.float32)

    for scale in (1e-10, 1e12):
        w = base * scale
        _, tensors, _ = encode_native_pqx_leaf("NVFP4", w)
        rec = dequant_native_pqx_leaf("NVFP4", tensors)
        assert bool(torch.isfinite(rec).all().item())
        rel_err = float((rec - w.double()).norm().item() / w.double().norm().item())
        assert rel_err < 0.18, f"NVFP4 scale={scale} rel_err={rel_err}"

    for fmt in ("FP8_E4M3", "FP8_E4M3_BLOCK"):
        w_small = base * 1e-16
        _, tensors, _ = encode_native_pqx_leaf(fmt, w_small)
        rec = dequant_native_pqx_leaf(fmt, tensors)
        rel_err = float((rec - w_small.double()).norm().item() / w_small.double().norm().item())
        assert rel_err < 0.06, f"{fmt} 1e-16 rel_err={rel_err}"

    # Unrepresentable tiny NVFP4 weight (global_scale would overflow FP32 max) must fail closed
    w_tiny = torch.full((32, 32), 1e-36, dtype=torch.float32)
    with pytest.raises(ValueError, match="outside FP32 normal range"):
        encode_native_pqx_leaf("NVFP4", w_tiny)


def test_p1_19_dequant_rejects_nonfinite_scales_and_preserves_zero_groups():
    """P1-19: dequant_native_pqx_leaf fails closed on NaN/Inf/non-positive global scales while allowing zero groups."""
    w = torch.randn((32, 32), generator=torch.Generator().manual_seed(19)).bfloat16()
    w[:16] = 0.0  # explicit all-zero rows
    _, nv, _ = encode_native_pqx_leaf("NVFP4", w)
    rec = dequant_native_pqx_leaf("NVFP4", nv)
    assert torch.equal(rec[:16], torch.zeros((16, 32), dtype=torch.float64))

    bad_gs = dict(nv, weight_global_scale=torch.tensor([0.0], dtype=torch.float32))
    with pytest.raises(ValueError, match="weight_global_scale"):
        dequant_native_pqx_leaf("NVFP4", bad_gs)
    bad_nan_gs = dict(nv, weight_global_scale=torch.tensor([float("nan")], dtype=torch.float32))
    with pytest.raises(ValueError, match="weight_global_scale"):
        dequant_native_pqx_leaf("NVFP4", bad_nan_gs)

    _, fp8, _ = encode_native_pqx_leaf("FP8_E4M3", w)
    bad_s = fp8["weight_scale"].clone()
    bad_s[0] = float("inf")
    with pytest.raises(ValueError, match="non-finite"):
        dequant_native_pqx_leaf("FP8_E4M3", dict(fp8, weight_scale=bad_s))


def test_p1_12_p1_13_stage1_fp8_block_execution_routes_and_input_global_scale(tmp_path):
    """P1-12 & P1-13: FP8_E4M3_BLOCK resolves in Stage 1 without mutating stock REGISTRY; execution_routes bind A16 vs HW-TC."""
    from prismaquant import format_registry, stock_formats
    from prismaquant.joint_served_activation import static_activation_contract_for
    from prismaquant.pact_campaign_probe import stage1_quantizers
    from prismaquant.pqx_native_encode import synthesize_pqx_native_format

    # FP8_E4M3_BLOCK resolves via format_registry & joint_served_activation without mutating stock_formats.REGISTRY
    assert "FP8_E4M3_BLOCK" not in stock_formats.REGISTRY
    spec_blk = format_registry.get_format("FP8_E4M3_BLOCK")
    assert spec_blk.name == "FP8_E4M3_BLOCK" and spec_blk.scale_block_shape == (128, 128)
    assert static_activation_contract_for("FP8_E4M3_BLOCK") is None
    assert "FP8_E4M3_BLOCK" not in stock_formats.REGISTRY

    # Stage 1 quantizers with execution_routes bind NVFP4 W4A16 (no static act contract) vs hw_fp4 (static contract)
    menus = {"l0.proj": ("UTQ1_KA4_M0000", "FP8_E4M3_BLOCK", "NVFP4", "FP8_E4M3", "MXFP4", "MXFP8_E4M3", "BF16")}
    structs = {"l0.proj": "dense"}
    static_a16, _ = stage1_quantizers(
        menus, structs,
        execution_routes={"NVFP4": "native_gemv", "FP8_E4M3": "native_gemv", "MXFP4": "native_gemv", "MXFP8_E4M3": "native_gemv"},
    )
    assert static_a16["l0.proj"] == set()
    static_hw, _ = stage1_quantizers(
        menus, structs,
        execution_routes={"NVFP4": "hw_fp4", "FP8_E4M3": "hw_fp8"},
    )
    # NVFP4 hw_fp4 binds static per-tensor activation contract; FP8_E4M3 hw_fp8 is dynamic W8A8 (act_bits=8, no static max)
    assert static_hw["l0.proj"] == {"NVFP4"}
    assert synthesize_pqx_native_format("FP8_E4M3", execution_route="hw_fp8").act_bits == 8
    assert synthesize_pqx_native_format("FP8_E4M3", execution_route="native_gemv").act_bits is None
    assert synthesize_pqx_native_format("NVFP4", execution_route="hw_fp4").act_bits == 4
    assert synthesize_pqx_native_format("NVFP4", execution_route="native_gemv").act_bits is None

    # Refuses invalid route combinations
    with pytest.raises(ValueError, match="W8A16 only"):
        synthesize_pqx_native_format("FP8_E4M3_BLOCK", execution_route="hw_fp8")
    with pytest.raises(ValueError, match="W8A16 only"):
        synthesize_pqx_native_format("MXFP8_E4M3", execution_route="hw_fp8")

    # P1-13: compile_pqx_checkpoint emits input_global_scale when supplied in allocation entry
    src = tmp_path / "src"
    src.mkdir()
    w = (torch.randn((64, 64), generator=torch.Generator().manual_seed(13)) * 0.2).bfloat16()
    save_file({"l0.proj.weight": w}, str(src / "model.safetensors"))
    (src / "config.json").write_text(json.dumps(CONFIG))
    out = tmp_path / "out"
    compile_pqx_checkpoint(
        src, tmp_path / "pool",
        {"l0.proj": dict(format="NVFP4", input_global_scale=0.125)},
        out, private=PRIVATE, sidecar_compression="zstd",
    )
    sidecar = read_exl3_sidecar(out)
    shards, markers, _, _ = read_checkpoint_headers(out)
    all_tensors = {k for hdr in shards.values() for k in hdr["tensors"]}
    assert "l0.proj.input_global_scale" in all_tensors
    validate_pqx_1_0(json.loads((out / "config.json").read_text()), sidecar, shards, markers)


def test_p1_15_binder_native_tp_alignment_expert_bias_and_max_buckets():
    """P1-15: validate_pqx_assignment enforces TP shard divisibility, forbids routed expert bias, and caps all cohorts."""
    # FP8_E4M3_BLOCK width=192 on TP=2 -> shard width=96 (not divisible by 128) must fail
    units_tp = {"l0.proj": dict(structure="dense", in_features=128, out_features=192, tp_axis="column")}
    with pytest.raises(ValueError, match="divisible by 128"):
        validate_pqx_assignment(
            {"l0.proj": "FP8_E4M3_BLOCK"}, units_tp, {}, True, 2,
            compat_profile="extended", must_understand=["native_fp8_fp4"], runtime=PQX_RUNTIME,
        )

    # Routed native/BF16 expert with bias must fail closed
    units_bias = {
        f"L0.experts.0.{p}": dict(
            structure="routed_moe", in_features=128, out_features=128,
            moe_role=["L0", 0, p], has_bias=(p == "gate"),
        )
        for p in ("gate", "up", "down")
    }
    _, roles_bias = pqx_cohorts(units_bias, True, compat_profile="extended", must_understand=["native_fp8_fp4"])
    with pytest.raises(ValueError, match="does not support bias"):
        validate_pqx_assignment(
            dict.fromkeys(units_bias, "MXFP4"), units_bias, roles_bias, True, 1,
            compat_profile="extended", must_understand=["native_fp8_fp4"], runtime=PQX_RUNTIME,
        )

    # max_buckets_per_layer applies across native/BF16 routed cohorts too
    units_moe = {
        f"L0.experts.{e}.{p}": dict(structure="routed_moe", in_features=128, out_features=128, moe_role=["L0", e, p])
        for e in range(3) for p in ("gate", "up", "down")
    }
    _, roles_moe = pqx_cohorts(units_moe, True, compat_profile="extended", must_understand=["native_fp8_fp4"])
    per_e = {0: "NVFP4", 1: "MXFP4", 2: "BF16"}
    asgn = {n: per_e[roles_moe[n][1]] for n in units_moe}
    with pytest.raises(ValueError, match="max_buckets_per_layer"):
        validate_pqx_assignment(
            asgn, units_moe, roles_moe, True, 1,
            compat_profile="extended", must_understand=["native_fp8_fp4"],
            max_buckets_per_layer=2, runtime=PQX_RUNTIME,
        )


def test_p1_17_utq_spec_native_rotation_and_channel_fp8_validation(tmp_path):
    """P1-17: utq_spec validates full native rotation contract and forbids block_structure on channel FP8."""
    src = tmp_path / "src"
    src.mkdir()
    w = (torch.randn((128, 128), generator=torch.Generator().manual_seed(17)) * 0.2).bfloat16()
    save_file({"l0.proj.weight": w}, str(src / "model.safetensors"))
    (src / "config.json").write_text(json.dumps(CONFIG))
    out = tmp_path / "out"
    compile_pqx_checkpoint(
        src, tmp_path / "pool", {"l0.proj": dict(format="FP8_E4M3")}, out,
        private=PRIVATE, sidecar_compression="zstd",
    )
    shards, markers, _, _ = read_checkpoint_headers(out)
    cfg = json.loads((out / "config.json").read_text())
    sidecar = read_exl3_sidecar(out)

    # Stray block_structure on channel FP8 must fail
    bad_blk = json.loads(json.dumps(sidecar))
    bad_blk.setdefault("leaf_overrides", {}).setdefault("l0.proj", dict(bad_blk["leaf_defaults"]))["block_structure"] = [128, 128]
    with pytest.raises(ValueError, match="block_structure"):
        validate_pqx_1_0(cfg, bad_blk, shards, markers)

    # Invalid Hadamard block_size=64 on native leaf must fail
    bad_rot = json.loads(json.dumps(sidecar))
    bad_rot.setdefault("leaf_overrides", {}).setdefault("l0.proj", dict(bad_rot["leaf_defaults"]))["rotation"] = {
        "kind": "hadamard", "block_size": 64, "sides": ["in"], "scale_dtype": "float16",
    }
    with pytest.raises(ValueError, match="block_size"):
        validate_pqx_1_0(cfg, bad_rot, shards, markers)


def test_p1_7_bf16_canonical_cast_and_p2_render_zero_sha256(monkeypatch, tmp_path):
    """P1-7: BF16 export canonically casts FP16/FP32 weights to bfloat16; P2: render_native_pqx_weight skips SHA256."""
    from prismaquant import pqx_native_encode

    def _boom(*_a, **_kw):
        raise AssertionError("_plane_sha256 must not be called during render_native_pqx_weight")

    monkeypatch.setattr(pqx_native_encode, "_plane_sha256", _boom)
    w_fp32 = torch.randn((64, 64), generator=torch.Generator().manual_seed(7), dtype=torch.float32) * 0.2
    for fmt in ("BF16", "FP8_E4M3", "FP8_E4M3_BLOCK", "MXFP8_E4M3", "NVFP4", "MXFP4"):
        r = render_native_pqx_weight(fmt, w_fp32)
        assert r.shape == (64, 64) and r.dtype == torch.float32

    monkeypatch.undo()
    src = tmp_path / "src"
    src.mkdir()
    save_file({"l0.proj.weight": w_fp32}, str(src / "model.safetensors"))
    (src / "config.json").write_text(json.dumps(CONFIG))
    out = tmp_path / "out"
    compile_pqx_checkpoint(
        src, tmp_path / "pool", {"l0.proj": dict(format="BF16")}, out,
        private=PRIVATE, sidecar_compression="zstd",
    )
    shards, _, _, _ = read_checkpoint_headers(out)
    hdr = next(iter(shards.values()))["tensors"]
    assert hdr["l0.proj.weight"]["dtype"] == "BF16"


def test_p1_3_cross_repo_zero_byte_moe_resident_reconciliation(tmp_path):
    """P1-3: validate_pqx_assignment(include_moe_tables=True) and _bind_exl3 reconcile to 0 B against compiled wire + runtime_contract."""
    from safetensors import safe_open
    from vllm_pqx import runtime_contract as rc
    from vllm_pqx.spec import load_and_validate_checkpoint

    from prismaquant.pact_exact_v2 import CoverageError, price_assignment
    from prismaquant.pact_v2_binder import (
        EXL3_BYTE_SCOPE,
        WorkloadCaps,
        bind_exl3_problem,
        pqx_moe_cohort_overhead,
        pqx_schedule_info,
    )

    def _measure_compiled_resident(case_name, expert_formats):
        h, inter = 128, 128
        E = len(expert_formats)
        src = tmp_path / f"{case_name}_src"
        src.mkdir()
        pool = tmp_path / f"{case_name}_pool"
        cache = Exl3Cache(pool)
        g = torch.Generator().manual_seed(300 + E)
        weights = {}
        allocation = {}
        units = {}
        for e, fmt in enumerate(expert_formats):
            for proj, (r, c) in (("gate", (inter, h)), ("up", (inter, h)), ("down", (h, inter))):
                leaf = f"model.layers.0.mlp.experts.{e}.{proj}_proj"
                weights[f"{leaf}.weight"] = (torch.randn((r, c), generator=g) * 0.2).bfloat16()
                units[leaf] = dict(structure="routed_moe", in_features=c, out_features=r, moe_role=["L0", e, proj])
                if fmt == "UTQ1_KA4_M0000":
                    entry = utq(4, k=c, n=r)
                    key = CacheKey(
                        leaf, 4, "utq1_cubic", "src", "cal", "enc", 0.025, 19021, "refit_p2", "ieee_fp32",
                        quant_format="utq1", scale_fit="kl_kfac_full",
                    )
                    cache.put_tensors(key, entry.tensors)
                    allocation[leaf] = dict(
                        format=fmt, cache_key=asdict(key),
                        size=cache.get(key)["size"], sha256=cache.entry_digests(key)[0],
                    )
                else:
                    allocation[leaf] = dict(format=fmt)
        save_file(weights, str(src / "model.safetensors"))
        (src / "config.json").write_text(json.dumps(CONFIG))
        out = tmp_path / f"{case_name}_out"
        compile_pqx_checkpoint(src, pool, allocation, out, private=PRIVATE, sidecar_compression="zstd")
        spec = load_and_validate_checkpoint(out)

        raw = {}
        for p in sorted(out.glob("*.safetensors")):
            with safe_open(str(p), framework="pt", device="cpu") as f:
                for k in f.keys():
                    raw[k] = f.get_tensor(k)

        # Independently derive exact vllm-pqx GPU resident bytes from the compiled safetensors + runtime_contract:
        # Bucket A (UTQ1): aligned_slab_slot for (ext.trellis, su, sv) + 1 slab SLAB_ALIGNMENT + utq1_moe_table_bytes
        # Bucket B (homogeneous native/BF16): raw plane bytes (with shared 4 B gate/up global scale for NVFP4!) + native_fp_moe_table_bytes
        e_a, e_b = 0, 0
        expected_live = 0
        for e, fmt in enumerate(expert_formats):
            if fmt == "UTQ1_KA4_M0000":
                e_a += 1
                for proj in ("gate_proj", "up_proj", "down_proj"):
                    prefix = f"model.layers.0.mlp.experts.{e}.{proj}"
                    for suffix in ("ext.trellis", "su", "sv"):
                        expected_live += rc.aligned_slab_slot(raw[f"{prefix}.{suffix}"].nbytes)
            else:
                e_b += 1
                for proj in ("gate_proj", "up_proj", "down_proj"):
                    prefix = f"model.layers.0.mlp.experts.{e}.{proj}"
                    expected_live += sum(v.nbytes for k, v in raw.items() if k.startswith(prefix + "."))
                if fmt == "NVFP4":
                    # P1-3: compiled gated NVFP4 expert MUST emit identical gate/up global scale so fused w13 shares one 4 B scalar!
                    gs_g = raw[f"model.layers.0.mlp.experts.{e}.gate_proj.weight_global_scale"]
                    gs_u = raw[f"model.layers.0.mlp.experts.{e}.up_proj.weight_global_scale"]
                    assert torch.equal(gs_g, gs_u), "gated NVFP4 gate_proj and up_proj must share weight_global_scale"
                    expected_live -= 4
        if e_a:
            expected_live += rc.SLAB_ALIGNMENT + rc.utq1_moe_table_bytes(e_a, 3, E)
        if e_b:
            expected_live += rc.native_fp_moe_table_bytes(e_b, E)

        _, roles = pqx_cohorts(units, True, compat_profile="extended", must_understand=["native_fp8_fp4"])
        asgn = {n: allocation[n]["format"] for n in units}
        _, res = validate_pqx_assignment(
            asgn, units, roles, True, 1,
            compat_profile="extended", must_understand=["native_fp8_fp4"],
            runtime=PQX_RUNTIME, include_moe_tables=True,
        )
        return expected_live, res[0], units, roles, asgn

    # Case (a): 1 all-MXFP4 expert (+132 B Bucket B table)
    live_a, priced_a, _, _, _ = _measure_compiled_resident("mxfp4_1e", ["MXFP4"])
    assert live_a == priced_a, f"MXFP4 1-expert resident mismatch: live={live_a} priced={priced_a}"

    # Case (b): 1 gated NVFP4 expert (shared gate_up weight_global_scale: -4 B + 132 B table)
    live_b, priced_b, _, _, _ = _measure_compiled_resident("nvfp4_1e", ["NVFP4"])
    assert live_b == priced_b, f"NVFP4 1-expert resident mismatch: live={live_b} priced={priced_b}"

    # Case (c): 6-expert heterogeneous UTQ1 + NVFP4 + MXFP4 + FP8_E4M3_BLOCK + MXFP8_E4M3 + BF16 MoE
    fmts_6 = ["UTQ1_KA4_M0000", "NVFP4", "MXFP4", "FP8_E4M3_BLOCK", "MXFP8_E4M3", "BF16"]
    live_c, priced_c, units_c, roles_c, asgn_c = _measure_compiled_resident("mixed_6e", fmts_6)
    assert live_c == priced_c, f"6-expert mixed MoE resident mismatch: live={live_c} priced={priced_c}"

    # Verify _bind_exl3 + price_assignment matches live_c to 0 B when each expert is one block
    blocks = []
    for e, fmt in enumerate(fmts_6):
        e_asgn = {f"model.layers.0.mlp.experts.{e}.{p}_proj": fmt for p in ("gate", "up", "down")}
        w_b, r_b = validate_pqx_assignment(
            e_asgn, units_c, roles_c, True, 1,
            compat_profile="extended", must_understand=["native_fp8_fp4"], runtime=PQX_RUNTIME,
        )
        marg, _, _ = pqx_moe_cohort_overhead(
            e_asgn, units_c, roles_c, True, 1, runtime=PQX_RUNTIME,
            include_layer_fixed=False, global_experts_by_layer={"L0": 6},
        )
        blocks.append([dict(
            assignment=e_asgn, loss=1.0, wire_bytes=w_b, resident_bytes=[r_b[0] + marg[0]],
            scratch_peak=[0], activation_peak=[0], phase_ms={"capacity": 0}, time_source="isolated",
            operators=[],
        )])
    sched = dict(
        lane="exl3", byte_scope=EXL3_BYTE_SCOPE, units=units_c, gated=True, blocks=blocks,
        fixed=dict(fixed_wire=0, fixed_resident=[0]), fixed_wire=0, fixed_resident=[0],
        compat_profile="extended", must_understand=["native_fp8_fp4"], runtime=PQX_RUNTIME,
    )
    prob = bind_exl3_problem(sched, WorkloadCaps(None, None, None, None))
    priced_solver = price_assignment(prob.plan, tuple(sorted(asgn_c.items())))
    assert priced_solver.resident_by_rank == (live_c,), f"_bind_exl3 mismatch: {priced_solver.resident_by_rank} vs {live_c}"

    # The promotion gate verifies the options that the binder accepts, and refuses one resident byte of difference.
    assert pqx_schedule_info(sched, verify_options=True).degree == 1
    wrong = dict(sched, blocks=[[dict(blocks[0][0], resident_bytes=[blocks[0][0]["resident_bytes"][0] + 1])], *blocks[1:]])
    with pytest.raises(CoverageError, match="resident bytes differ"):
        pqx_schedule_info(wrong, verify_options=True)

    # Verify _bind_exl3 fails closed when a mixed native/trellis layer splits one expert's roles across blocks
    split_blocks = [
        [dict(
            assignment={n: f}, loss=1.0,
            wire_bytes=validate_pqx_assignment({n: f}, units_c, roles_c, True, 1,
                                               compat_profile="extended",
                                               must_understand=["native_fp8_fp4", "split_gate_up_k"],
                                               runtime=PQX_RUNTIME)[0],
            resident_bytes=list(validate_pqx_assignment({n: f}, units_c, roles_c, True, 1,
                                                        compat_profile="extended",
                                                        must_understand=["native_fp8_fp4", "split_gate_up_k"],
                                                        runtime=PQX_RUNTIME)[1]),
            scratch_peak=[0], activation_peak=[0], phase_ms={"capacity": 0}, time_source="isolated",
            operators=[],
        )]
        for n, f in asgn_c.items()
    ]
    bad_sched = dict(sched, blocks=split_blocks, must_understand=["native_fp8_fp4", "split_gate_up_k"])
    with pytest.raises(CoverageError, match="group all expert roles in one block"):
        bind_exl3_problem(bad_sched, WorkloadCaps(None, None, None, None))
