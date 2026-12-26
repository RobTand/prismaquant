"""Check calibration statistics, draw identity and fused scale selection."""
import pytest
import torch


def test_fused_siblings_share_one_static_scale():
    """q/k/v see one module input and the serve applies ONE scale.

    ``unify_fused_sibling_max_abs`` is the owned join (largest calibration
    maximum wins); a per-member scale would price an A side no fused module
    executes.
    """
    from prismaquant.nvfp4_activation_contract import (
        input_global_scale_from_max_abs, resolve_input_global_scale_policy,
    )
    from prismaquant.nvfp4_activation_contract import static_input_scales_from_maxima

    amax = {
        "model.layers.0.self_attn.q_proj": 12.0,
        "model.layers.0.self_attn.k_proj": 37.5,
        "model.layers.0.self_attn.v_proj": 8.0,
        "model.layers.0.mlp.down_proj": 5.0,
    }
    scales, policy = static_input_scales_from_maxima(amax)
    assert policy == resolve_input_global_scale_policy()
    shared = input_global_scale_from_max_abs(37.5, policy=policy)
    for member in ("q_proj", "k_proj", "v_proj"):
        assert scales[f"model.layers.0.self_attn.{member}"] == shared
    assert scales["model.layers.0.mlp.down_proj"] == \
        input_global_scale_from_max_abs(5.0, policy=policy)
    # A unit the calibration never saw keeps NO scale -- a W4A4 anchor on it
    # then refuses instead of pricing dynamically.
    scales, _ = static_input_scales_from_maxima({"m.q_proj": 0.0})
    assert "m.q_proj" not in scales


def test_the_hessian_sees_every_row_not_just_the_scored_ones():
    """H is XtX over ALL calibration rows; the score's cap must not reach it.

    A 256-row cap on a 3072-column Linear would give a rank-256 Hessian. The
    accumulation therefore runs before the keep's early return, and this is
    the test that says so: with ``max_rows`` far below the rows the module
    sees, H must still equal the full Gram.
    """
    from prismaquant.calibration_forward import capture_activation_statistics

    torch.manual_seed(0)
    cols, batches, rows_per_batch = 32, 3, 40

    class _Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(cols, 8, bias=False)

        def forward(self, x):
            return self.lin(x)

    net = _Net().eval()
    tokens = [torch.randn(rows_per_batch, cols) for _ in range(batches)]
    rows, hess, seen, amax = capture_activation_statistics(
        net, ["lin"], tokens, max_rows=5, device="cpu", want_hessian=True)

    every = torch.cat(tokens, dim=0).to(torch.float32)
    assert seen["lin"] == batches * rows_per_batch
    assert rows["lin"].shape[0] == 5           # the score's cap still binds
    torch.testing.assert_close(hess["lin"], every.t() @ every,
                               rtol=1e-4, atol=1e-4)
    # The static-scale calibration maximum is over EVERY row too, for the
    # same reason: a max over the kept prefix is a different calibration
    # than the one the exported input_global_scale carries.
    assert amax["lin"] == pytest.approx(float(every.abs().amax()), rel=1e-3)


def test_the_token_sha_identifies_the_calibration_draw():
    from prismaquant.calibration_data import token_ids_sha256

    a = [torch.arange(0, 16).reshape(1, 16)]
    b = [torch.arange(0, 16).reshape(1, 16)]
    c = [torch.arange(1, 17).reshape(1, 16)]
    assert token_ids_sha256(a) == token_ids_sha256(b)
    assert token_ids_sha256(a) != token_ids_sha256(c)


def test_flat_and_batched_inputs_form_identical_fp32_hessians():
    from prismaquant.calibration_forward import hessian_from_rows

    rows = torch.randn(37, 64, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(74))
    # [batch, seq, in]. One matrix, or they are two draws.
    flat = hessian_from_rows(rows)
    shaped = hessian_from_rows(rows.reshape(1, 37, 64))
    assert torch.equal(flat, shaped)
    assert flat.dtype is torch.float32, "bf16 loses the small eigenvalues LDLQ reads"
    reference = rows.to(torch.float32)
    assert torch.equal(flat, reference.t() @ reference)


def test_one_identity_function_answers_for_both_paths():
    """Same draw -> same triple; a different draw -> a different triple.

    The second half is what stops the guard being vacuous: an identity that
    never changes compares equal to everything, which is exactly how the merge
    guard this project already paid for went 8/13 vacuous.
    """
    from prismaquant.calibration_data import calibration_identity
    from prismaquant.hessian_capture import HESSIAN_IDENTITY_FIELDS

    batches = [torch.arange(0, 16).reshape(1, 16)]
    other = [torch.arange(1, 17).reshape(1, 16)]
    a = calibration_identity("corpus", batches, fit_tokens=16)
    b = calibration_identity("corpus", batches, fit_tokens=16)
    assert all(f in a for f in HESSIAN_IDENTITY_FIELDS), sorted(a)
    assert a == b
    assert calibration_identity("corpus", other, fit_tokens=16) != a
    assert calibration_identity("other", batches, fit_tokens=16) != a
    assert calibration_identity("corpus", batches, fit_tokens=32) != a
