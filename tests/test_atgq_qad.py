"""Mixed-codec Stage 4 on ATGQ1 leaves (T-QAD-1): analytic scale gradients, the leaf inventory and the writer."""
import pytest
import torch
from safetensors.torch import save_file

from prismaquant.atgq_spec import MARKER, render_atgq1
from prismaquant.exl3_qad import (Mul1ScaleAdapter, inspect_mul1_header, materialize_scales,
                                  rewrite_mul1_scales_safetensors, scale_gradients)
from prismaquant.pact_v2_promotion import PAYLOAD_BPP_SCOPES, PQX_PAYLOAD_BPP_SCOPE
from prismaquant.pact_v2_binder import EXL3_BYTE_SCOPE

GEN = torch.Generator().manual_seed(29)
K, N = 32, 16


def _leaf():
    return {"p.ext.trellis": torch.randint(-2 ** 15, 2 ** 15, (K // 16, N // 16, 64), generator=GEN, dtype=torch.int16),
            "p.atgq1": torch.tensor(MARKER, dtype=torch.int32),
            "p.su": (torch.rand(K, generator=GEN) + 0.5).half(), "p.sv": (torch.rand(N, generator=GEN) + 0.5).half()}


def test_analytic_scale_gradients_match_fp64_finite_differences():
    """T-QAD-1, gradients: central differences with h = 1e-6 in FP64 have error O(h^2) + O(eps/h) < 1e-8 relative."""
    t = _leaf()
    w = render_atgq1(t["p.ext.trellis"], t["p.su"], t["p.sv"], 4).double()
    x, g = torch.randn(5, K, generator=GEN, dtype=torch.float64), torch.randn(5, N, generator=GEN, dtype=torch.float64)
    rho_u, rho_v = 0.1 * torch.randn(K, generator=GEN, dtype=torch.float64), 0.1 * torch.randn(N, generator=GEN, dtype=torch.float64)

    def loss(ru, rv):
        return float((((x * ru.exp()) @ w.T) * rv.exp() * g).sum())

    du, dv = scale_gradients(x, g, w, rho_u.exp(), rho_v.exp())
    h = 1e-6
    for i in range(K):
        e = torch.zeros(K, dtype=torch.float64)
        e[i] = h
        assert du[i] == pytest.approx((loss(rho_u + e, rho_v) - loss(rho_u - e, rho_v)) / (2 * h), rel=1e-6, abs=1e-8)
    for o in range(N):
        e = torch.zeros(N, dtype=torch.float64)
        e[o] = h
        assert dv[o] == pytest.approx((loss(rho_u, rho_v + e) - loss(rho_u, rho_v - e)) / (2 * h), rel=1e-6, abs=1e-8)
    adapter = Mul1ScaleAdapter(torch.nn.Linear(K, N, bias=False, dtype=torch.float64))
    adapter.weight.copy_(w)
    (adapter(x) * g).sum().backward()
    au, av = scale_gradients(x, g, w, torch.ones(K, dtype=torch.float64), torch.ones(N, dtype=torch.float64))
    assert torch.allclose(adapter.log_r_u.grad.double(), au, rtol=1e-6) and torch.allclose(adapter.log_r_v.grad.double(), av, rtol=1e-6)


def test_writer_keeps_frozen_spans_signs_and_fp16_range(tmp_path):
    """T-QAD-1, writer: both scales of an ATGQ1 leaf are writable; trellis and marker spans stay frozen."""
    t = _leaf()
    src, dst = tmp_path / "in.safetensors", tmp_path / "out.safetensors"
    save_file(t, str(src))
    leaf, = inspect_mul1_header(src).values()
    assert (leaf.codec, leaf.in_pad, leaf.out_pad, leaf.k_bits, leaf.scale_suffixes) == ("atgq1", K, N, 4, ("su", "sv"))
    su, sv, plan = materialize_scales(t["p.su"], t["p.sv"], torch.full((K,), 1.1), torch.full((N,), 0.9))
    receipt = rewrite_mul1_scales_safetensors(src, dst, {"p.su": su, "p.sv": sv}, balances={"p": plan},
                                              logical_shapes={"p": (K, N)})
    assert set(receipt.frozen_trellis_mul1_sha256) == {"p.ext.trellis", "p.atgq1"}
    assert set(receipt.updated_tensors) == {"p.su", "p.sv"}
    flipped = su.clone()
    flipped[0] = -flipped[0]
    with pytest.raises(ValueError, match="sign, zero mask or normal range"):
        rewrite_mul1_scales_safetensors(src, tmp_path / "bad.safetensors", {"p.su": flipped, "p.sv": sv},
                                        balances={"p": plan}, logical_shapes={"p": (K, N)})
    with pytest.raises(ValueError, match="logical size"):
        rewrite_mul1_scales_safetensors(src, tmp_path / "pad.safetensors", {"p.su": su, "p.sv": sv},
                                        balances={"p": plan}, logical_shapes={"p": (K - 1, N)})
    bad = dict(t, **{"p.atgq1": torch.tensor(MARKER + 1, dtype=torch.int32)})
    save_file(bad, str(tmp_path / "marker.safetensors"))
    with pytest.raises(ValueError, match="atgq1 marker"):
        rewrite_mul1_scales_safetensors(tmp_path / "marker.safetensors", tmp_path / "m2.safetensors",
                                        {"p.su": su, "p.sv": sv}, balances={"p": plan}, logical_shapes={"p": (K, N)})


def test_pqx_payload_scope_is_the_binder_byte_scope():
    assert PQX_PAYLOAD_BPP_SCOPE == EXL3_BYTE_SCOPE and set(PAYLOAD_BPP_SCOPES) == {"tessera", "pqx"}
