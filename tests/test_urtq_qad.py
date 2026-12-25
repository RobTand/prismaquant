"""Mixed-codec Stage 4 on URTQ1 leaves (T-QAD-1): analytic scale gradients, the leaf inventory and the writer."""
import pytest
import torch
from safetensors.torch import save_file

from prismaquant.urtq_spec import URTQ1_MARKER, render_urtq1
from prismaquant.pqx_qad import (TrellisScaleAdapter, inspect_trellis_header, materialize_scales,
                                  rewrite_trellis_scales_safetensors, scale_gradients)
from prismaquant.pact_v2_promotion import PAYLOAD_BPP_SCOPES, PQX_PAYLOAD_BPP_SCOPE
from prismaquant.pact_v2_binder import PQX_BYTE_SCOPE

GEN = torch.Generator().manual_seed(29)
K, N = 32, 16


def _leaf():
    return {"p.ext.trellis": torch.randint(-2 ** 15, 2 ** 15, (K // 16, N // 16, 64), generator=GEN, dtype=torch.int16),
            "p.urtq1": torch.tensor(URTQ1_MARKER, dtype=torch.int32),
            "p.su": (torch.rand(K, generator=GEN) + 0.5).half(), "p.sv": (torch.rand(N, generator=GEN) + 0.5).half()}


def test_analytic_scale_gradients_match_fp64_finite_differences():
    """T-QAD-1, gradients: central differences with h = 1e-6 in FP64 have error O(h^2) + O(eps/h) < 1e-8 relative."""
    t = _leaf()
    w = render_urtq1(t["p.ext.trellis"], t["p.su"], t["p.sv"], 4).double()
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
    adapter = TrellisScaleAdapter(torch.nn.Linear(K, N, bias=False, dtype=torch.float64), train_input=True)
    adapter.weight.copy_(w)
    (adapter(x) * g).sum().backward()
    au, av = scale_gradients(x, g, w, torch.ones(K, dtype=torch.float64), torch.ones(N, dtype=torch.float64))
    assert torch.allclose(adapter.log_r_u.grad.double(), au, rtol=1e-6) and torch.allclose(adapter.log_r_v.grad.double(), av, rtol=1e-6)


def test_writer_keeps_frozen_spans_signs_and_fp16_range(tmp_path):
    """T-QAD-1, writer: both scales of an URTQ1 leaf are writable; trellis and marker spans stay frozen."""
    t = _leaf()
    src, dst = tmp_path / "in.safetensors", tmp_path / "out.safetensors"
    save_file(t, str(src))
    leaf, = inspect_trellis_header(src).values()
    assert (leaf.codec, leaf.in_pad, leaf.out_pad, leaf.k_bits, leaf.scale_suffixes) == ("urtq1", K, N, 4, ("su", "sv"))
    su, sv, plan = materialize_scales(t["p.su"], t["p.sv"], torch.full((K,), 1.1), torch.full((N,), 0.9))
    receipt = rewrite_trellis_scales_safetensors(src, dst, {"p.su": su, "p.sv": sv}, balances={"p": plan},
                                              logical_shapes={"p": (K, N)}, joint=True)
    assert set(receipt.frozen_trellis_sha256) == {"p.ext.trellis", "p.urtq1"}
    assert set(receipt.updated_tensors) == {"p.su", "p.sv"}
    flipped = su.clone()
    flipped[0] = -flipped[0]
    with pytest.raises(ValueError, match="sign, zero mask or normal range"):
        rewrite_trellis_scales_safetensors(src, tmp_path / "bad.safetensors", {"p.su": flipped, "p.sv": sv},
                                        balances={"p": plan}, logical_shapes={"p": (K, N)}, joint=True)
    with pytest.raises(ValueError, match="logical size"):
        rewrite_trellis_scales_safetensors(src, tmp_path / "pad.safetensors", {"p.su": su, "p.sv": sv},
                                        balances={"p": plan}, logical_shapes={"p": (K - 1, N)}, joint=True)
    bad = dict(t, **{"p.urtq1": torch.tensor(URTQ1_MARKER + 1, dtype=torch.int32)})
    save_file(bad, str(tmp_path / "marker.safetensors"))
    with pytest.raises(ValueError, match="urtq1 marker"):
        rewrite_trellis_scales_safetensors(tmp_path / "marker.safetensors", tmp_path / "m2.safetensors",
                                        {"p.su": su, "p.sv": sv}, balances={"p": plan}, logical_shapes={"p": (K, N)},
                                        joint=True)


def test_pqx_payload_scope_is_the_binder_byte_scope():
    assert PQX_PAYLOAD_BPP_SCOPE == PQX_BYTE_SCOPE and set(PAYLOAD_BPP_SCOPES) == {"tessera", "pqx"}


def test_default_stage4_fit_is_sv_only_and_keeps_input_scale_bits(tmp_path):
    """P1-13: su streams verbatim as a frozen span; the reloaded file holds exactly the computed sv."""
    from prismaquant.pqx_qad import fit_output_scales, fit_selected_and_uniform_arms
    from safetensors.torch import load_file

    t = _leaf()
    src = tmp_path / "in.safetensors"
    save_file(t, str(src))
    r_v = torch.full((N,), 1.125)
    receipt = fit_output_scales(src, tmp_path / "out.safetensors", {"p": r_v}, {"p": (K, N)})
    assert set(receipt.updated_tensors) == {"p.sv"} and {"p.su", "p.ext.trellis", "p.urtq1"} <= set(
        receipt.frozen_trellis_sha256)
    out = load_file(str(tmp_path / "out.safetensors"))
    assert out["p.su"].numpy().tobytes() == t["p.su"].numpy().tobytes()
    assert torch.equal(out["p.sv"], (t["p.sv"].double() * 1.125).half())
    with pytest.raises(ValueError, match="undeclared update"):
        rewrite_trellis_scales_safetensors(src, tmp_path / "x.safetensors", {"p.su": t["p.su"], "p.sv": t["p.sv"]},
                                        logical_shapes={"p": (K, N)})
    arms = {"selected": (src, tmp_path / "s.safetensors", {"p": r_v}, {"p": (K, N)}),
            "control": (src, tmp_path / "c.safetensors", {"p": torch.full((N,), 0.875)}, {"p": (K, N)})}
    assert set(fit_selected_and_uniform_arms(arms)) == {"selected", "control"}
    with pytest.raises(ValueError, match="uniform control"):
        fit_selected_and_uniform_arms({"selected": arms["selected"]})


def test_output_only_update_that_needs_rebalancing_is_refused_and_bf16_leaves_rewrite(tmp_path):
    from prismaquant.pqx_qad import fit_output_scales, materialize_output_scales

    near_max = torch.full((N,), 60000.0, dtype=torch.float16)
    with pytest.raises(ValueError, match="full repack and rescore"):
        materialize_output_scales(near_max, torch.full((N,), 1.25))
    t = _leaf()
    t["p.su"], t["p.sv"] = t["p.su"].bfloat16(), t["p.sv"].bfloat16()
    src = tmp_path / "bf16.safetensors"
    save_file(t, str(src))
    receipt = fit_output_scales(src, tmp_path / "out.safetensors", {"p": torch.full((N,), 0.9)}, {"p": (K, N)})
    assert set(receipt.updated_tensors) == {"p.sv"}


def test_the_adapter_freezes_the_input_scale_by_default():
    base = torch.nn.Linear(K, N, bias=False)
    assert not TrellisScaleAdapter(base).log_r_u.requires_grad and TrellisScaleAdapter(base).log_r_v.requires_grad
    assert TrellisScaleAdapter(base, train_input=True).log_r_u.requires_grad
