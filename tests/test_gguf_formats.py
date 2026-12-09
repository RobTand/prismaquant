"""GGUF k-quant format tests: exact bpp accounting, allocator round-trip,
and bit-exact agreement between emulation QDQ and the export byte packers
as decoded by gguf-py (the llama.cpp reference reader)."""
from functools import cache

import numpy as np
import pytest
import torch

from prismaquant.format_registry import get_format
from prismaquant.gguf_formats import (
    GGUF_BLOCK_BYTES,
    gguf_pack,
    gguf_quantize_dequantize,
)
from prismaquant.layer_config import canonicalize_format
from prismaquant.serving_profiles import load_serving_profile
from prismaquant.gguf_formats import compute_fields, gguf_pack_fields, reconstruct_fields
from prismaquant.gguf_gptq import gptq_fields
from prismaquant.native_render_levers import NativeRenderLevers

gguf = pytest.importorskip("gguf")

GGUF_BPW = {
    "Q2_K": 2.625,
    "Q3_K": 3.4375,
    "Q4_K": 4.5,
    "Q5_K": 5.5,
    "Q6_K": 6.5625,
    "Q8_0": 8.5,
}


def _weights(rows=64, cols=1024, seed=0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(rows, cols, generator=g, dtype=torch.float32)
    return w * torch.rand(rows, 1, generator=g).exp()


@pytest.fixture(scope="module")
def unweighted_qdq():
    render = cache(lambda name: gguf_quantize_dequantize(_weights(), name).numpy())
    return lambda name: render(name).copy()


@pytest.mark.parametrize("name,bpw", sorted(GGUF_BPW.items()))
def test_effective_bits_exact(name, bpw):
    spec = get_format(name)
    assert spec.effective_bits_for_shape((64, 1024)) == pytest.approx(bpw, abs=1e-9)
    block, type_size = GGUF_BLOCK_BYTES[name]
    assert type_size * 8 / block == pytest.approx(bpw)
    assert spec.memory_bytes_for_shape((64, 1024)) == 64 * 1024 // block * type_size


@pytest.mark.parametrize("name", sorted(GGUF_BPW))
def test_canonicalize_round_trip(name):
    spec = get_format(name)
    assert canonicalize_format(spec.autoround_config()) == name
    assert canonicalize_format(name) == name
    assert canonicalize_format(name.lower()) == name


def test_canonicalize_rejects_unknown_gguf_type():
    with pytest.raises(ValueError):
        canonicalize_format({"data_type": "gguf", "gguf_type": "IQ9_Z", "bits": 2})


def test_layer_config_gguf_names_stay_in_sync():
    """layer_config keeps its own name list (it must stay importable
    without torch); pin it to the format module's table so adding an IQ
    rung cannot desynchronize export/recache/KL-validation parsing."""
    from prismaquant.layer_config import _GGUF_FORMAT_NAMES

    assert _GGUF_FORMAT_NAMES == frozenset(GGUF_BLOCK_BYTES)


@pytest.mark.parametrize("name", sorted(GGUF_BPW))
def test_pack_matches_emulation_bit_exact(name, unweighted_qdq):
    """gguf-py dequantize(pack(w)) must equal our registry emulation exactly:
    the cost the allocator measures IS the artifact llama.cpp/vLLM serves."""
    w = _weights()
    packed = gguf_pack(w, name)
    block, type_size = GGUF_BLOCK_BYTES[name]
    assert packed.shape == (64, 1024 // block * type_size)
    assert packed.dtype == np.uint8

    qt = getattr(gguf.GGMLQuantizationType, name)
    decoded = gguf.quants.dequantize(packed, qt)
    emulated = unweighted_qdq(name)
    np.testing.assert_array_equal(decoded, emulated)


@pytest.mark.parametrize("name", sorted(GGUF_BPW))
def test_error_ladder_and_edge_cases(name, unweighted_qdq):
    w = _weights()
    out = torch.from_numpy(unweighted_qdq(name))
    rel = (out - w).pow(2).mean().sqrt() / w.pow(2).mean().sqrt()
    # RTN error floors: monotone-ish ladder, sane magnitudes.
    ceiling = {"Q2_K": 0.45, "Q3_K": 0.25, "Q4_K": 0.11, "Q5_K": 0.06,
               "Q6_K": 0.035, "Q8_0": 0.01}[name]
    assert 0 < float(rel) < ceiling

    zeros = torch.zeros(4, 512)
    assert gguf_quantize_dequantize(zeros, name).abs().sum() == 0

    bf16 = w.to(torch.bfloat16)
    assert gguf_quantize_dequantize(bf16, name).dtype == torch.bfloat16


def test_qdq_pads_odd_shapes_but_pack_refuses():
    w = _weights(cols=1000)  # not a multiple of 256
    out = gguf_quantize_dequantize(w, "Q2_K")
    assert out.shape == w.shape
    with pytest.raises(ValueError, match="multiple of 256"):
        gguf_pack(w, "Q2_K")


def test_pack_handles_stacked_expert_tensors():
    w = torch.randn(4, 8, 512)  # (experts, out, in)
    packed = gguf_pack(w, "Q3_K")
    block, type_size = GGUF_BLOCK_BYTES["Q3_K"]
    assert packed.shape == (4, 8, 512 // block * type_size)


@pytest.mark.parametrize("name", sorted(GGUF_BPW))
def test_batched_cost_path_matches_unbatched(name):
    """The batched cost measurement (measure_quant_cost._batched_quantize)
    must produce the same values as the registry qdq — a mismatch would
    make the allocator's cost diverge from the shipped bytes."""
    from prismaquant.measure_quant_cost import _batched_quantize

    spec = get_format(name)
    stacked = torch.randn(3, 8, 512) * torch.rand(3, 1, 1).exp()
    batched = _batched_quantize(spec, stacked)
    per_slice = torch.stack(
        [gguf_quantize_dequantize(stacked[i], name) for i in range(3)]
    )
    torch.testing.assert_close(batched, per_slice, rtol=0, atol=0)

    # Per-item imatrix vectors (the cost path's shape): batched must match
    # per-slice weighted quantization exactly.
    qw = torch.rand(3, 1, 512) + 0.05
    batched_w = _batched_quantize(spec, stacked, col_weights=qw)
    per_slice_w = torch.stack([
        gguf_quantize_dequantize(stacked[i], name, col_weights=qw[i, 0])
        for i in range(3)
    ])
    torch.testing.assert_close(batched_w, per_slice_w, rtol=0, atol=0)


@pytest.mark.parametrize("name", ["Q2_K", "Q3_K", "Q4_K", "Q6_K"])
def test_imatrix_weighting_changes_bytes_and_stays_bit_exact(name, unweighted_qdq):
    """col_weights (imatrix) biases scale selection; pack and emulation
    must agree bit-exactly under the same weights, and weighting must
    actually change the outcome (else the hook is dead)."""
    w = _weights()
    qw = torch.rand(1024) + 0.05
    packed = gguf_pack(w, name, col_weights=qw)
    qt = getattr(gguf.GGMLQuantizationType, name)
    decoded = gguf.quants.dequantize(packed, qt)
    emulated = gguf_quantize_dequantize(w, name, col_weights=qw).numpy()
    np.testing.assert_array_equal(decoded, emulated)
    unweighted = unweighted_qdq(name)
    assert not np.array_equal(emulated, unweighted)


@pytest.mark.parametrize("name", ["Q3_K", "Q6_K", "Q2_K"])
def test_dead_imatrix_columns_do_not_erase_weights(name):
    """Input columns never activated on the calibration slice produce
    zero imatrix weight; the weighted-LS scale must NOT collapse to zero
    and erase real weights for those sub-blocks (held-out prompts can
    still activate them)."""
    w = _weights(rows=4)
    qw = torch.rand(1024) + 0.05
    qw[:256] = 0.0  # a whole superblock of dead columns
    out = gguf_quantize_dequantize(w, name, col_weights=qw)
    dead_region = out[:, :256]
    assert dead_region.abs().sum() > 0
    # pack==emulation must still hold under the guard
    packed = gguf_pack(w, name, col_weights=qw)
    decoded = gguf.quants.dequantize(packed, getattr(gguf.GGMLQuantizationType, name))
    np.testing.assert_array_equal(decoded, out.numpy())


def test_tied_embedding_default_policy():
    """Tied models: token_embd doubles as the output head — default Q6_K
    (llama.cpp convention); explicit flags always win; untied models keep
    skeleton precision by default."""
    from prismaquant.export_gguf import _resolve_token_embedding_format

    assert _resolve_token_embedding_format(None, tied=True) == "Q6_K"
    assert _resolve_token_embedding_format(None, tied=False) is None
    assert _resolve_token_embedding_format("Q2_K", tied=True) == "Q2_K"
    assert _resolve_token_embedding_format("Q4_K", tied=False) == "Q4_K"


def test_gguf_serving_profile_gates_formats_and_shapes():
    profile = load_serving_profile("gguf")

    assert profile.check_format("model.layers.0.mlp.down_proj", "Q2_K").legal
    assert profile.check_format("model.layers.0.mlp.down_proj", "BF16").legal
    assert not profile.check_format("model.layers.0.mlp.down_proj", "NVFP4").legal
    assert not profile.check_format("model.layers.0.mlp.down_proj", "FP8_E4M3").legal

    assert profile.check_shape(
        "Q2_K", qname="model.layers.0.mlp.down_proj",
        in_features=1024, out_features=512,
    ).legal
    assert not profile.check_shape(
        "Q2_K", qname="model.layers.0.mlp.down_proj",
        in_features=1000, out_features=512,
    ).legal
    assert profile.check_shape(
        "Q8_0", qname="model.layers.0.self_attn.q_proj",
        in_features=1024, out_features=512,
    ).legal


# --- moved from test_gguf_gptq.py -----------------------------------------------------
# GPTQ-into-k-quant: frozen scales, OBS error reduction, one math path.

RECIPE = NativeRenderLevers()


def _problem(seed):
    g = torch.Generator().manual_seed(seed)
    base = torch.randn(256, 64, generator=g)
    X = base.repeat_interleave(8, dim=1) + 0.3 * torch.randn(
        256, 512, generator=g)
    W = torch.randn(64, 512, generator=g) * torch.rand(64, 1, generator=g).exp()
    qw = X.float().pow(2).mean(dim=0)
    return W, X, qw


@pytest.fixture(scope="module")
def frozen_grid_problem():
    return _problem(seed=0)


@pytest.mark.parametrize("fmt", ["Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K"])
def test_gptq_reduces_hessian_weighted_error_under_frozen_scales(fmt, frozen_grid_problem):
    W, X, qw = frozen_grid_problem
    f_rtn = compute_fields(W, fmt, col_weights=qw)
    f_gptq = gptq_fields(W, fmt, X, col_weights=qw, levers=RECIPE)

    # Scales are FROZEN: only q may differ.
    for key in f_rtn:
        if key == "q":
            continue
        assert torch.equal(f_rtn[key], f_gptq[key]), (fmt, key)
    assert not torch.equal(f_rtn["q"], f_gptq["q"])

    rtn_w = reconstruct_fields(f_rtn, fmt).reshape(W.shape)
    gptq_w = reconstruct_fields(f_gptq, fmt).reshape(W.shape)
    e_rtn = ((X @ (W - rtn_w).T) ** 2).mean()
    e_gptq = ((X @ (W - gptq_w).T) ** 2).mean()
    assert e_gptq < 0.75 * e_rtn, (fmt, float(e_rtn), float(e_gptq))


@pytest.mark.parametrize("fmt", ["Q2_K", "Q6_K"])
def test_gptq_fields_pack_bit_exact(fmt):
    """GPTQ output lives on the frozen grid: gguf-py's dequantize of the
    packed bytes equals our reconstruction exactly."""
    W, X, qw = _problem(seed=1)
    fields = gptq_fields(W, fmt, X, col_weights=qw, levers=RECIPE)
    packed = gguf_pack_fields(fields, fmt, tuple(W.shape))
    decoded = gguf.quants.dequantize(
        packed, getattr(gguf.GGMLQuantizationType, fmt))
    ours = reconstruct_fields(fields, fmt).reshape(W.shape).numpy()
    np.testing.assert_array_equal(decoded, ours)


def test_gptq_dead_activation_channels_do_not_destroy_weights():
    """Serving-safe dead-channel convention (matches the NVFP4 lane):
    columns with no calibration activation quantize as plain RTN rather
    than being zeroed or corrupted by error propagation."""
    W, X, qw = _problem(seed=2)
    X[:, :64] = 0.0
    qw = X.float().pow(2).mean(dim=0)
    fields = gptq_fields(W, "Q3_K", X, col_weights=qw, levers=RECIPE)
    out = reconstruct_fields(fields, "Q3_K").reshape(W.shape)
    assert out[:, :64].abs().sum() > 0
