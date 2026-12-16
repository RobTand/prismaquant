"""One CPU and under 512 MiB per worker. All matrices have at most 24 elements."""
import json

import numpy as np
import pytest
from safetensors.torch import load_file, save_file
import torch

from prismaquant.pact_shared_expert_fit import (
    SCHEMA, SharedExpertFitConfig, SharedExpertNormalEquations, evaluate_shared_expert_fit, fit_shared_expert, main,
)

EXACT = SharedExpertFitConfig(relative_ridge=0)
X = torch.tensor([[1., 0.], [0., 1.], [1., -1.], [2., 1.]])
OLD = torch.tensor([[1., 2.], [-4., 3.], [1., -2.]])
DELTA = torch.tensor([[1., -2.], [3., 4.], [-1., 0.]], dtype=torch.float64)
E = torch.tensor([[1., 3., -1.], [-2., 4., 0.], [3., -1., -1.], [0., 10., -2.]])
# The two Gram factors are [[2, 0], [2, 2]] and twice that matrix. Every solve step is exact in binary.
EXACT_X = torch.tensor([[1., 0.], [-1., 0.], [1., 2.], [-1., -2.]])
EXACT_E = torch.tensor([[1., 3., -1.], [-1., -3., 1.], [-3., 11., -1.], [3., -11., 1.]])


@pytest.mark.parametrize("weights", [None, torch.tensor([0., 8., 3., 5.])])
def test_fit_recovers_the_rectangular_linear_update(weights):
    result = fit_shared_expert(OLD, EXACT_X, EXACT_E, weights=weights, config=EXACT)
    assert torch.equal(result.delta_weight, DELTA) and result.delta_weight.dtype == torch.float64
    assert result.d_new.dtype == OLD.dtype and torch.equal(X @ result.d_new.T, X @ OLD.T + E)
    diag = result.diagnostics
    assert diag.solver == "cholesky" and diag.ridge_used == 0
    assert diag.train.baseline_rss == (284 if weights is None else 1136)
    assert diag.train.fitted_rss == 0 and diag.train.relative_mse_reduction == 1
    assert diag.train.weight_sum == (4 if weights is None else 16)
    assert diag.eval is diag.quantized_eval is result.d_quant is None


def test_merge_matches_weighted_full_solve_and_independent_ridge_system():
    w = torch.tensor([1., 0., 2., 3.])
    errors = E.clone()
    errors[-1, 0] += 3
    config = SharedExpertFitConfig(ridge=0.5, relative_ridge=0.1)
    merged = SharedExpertNormalEquations(2, 3)
    merged.update(X[:0], E[:0], weights=w[:0])
    merged.update(X[:1], errors[:1], weights=w[:1])
    merged.update(X[1:3], errors[1:3], weights=w[1:3])
    merged.merge(SharedExpertNormalEquations(2, 3).update(X[3:], errors[3:], weights=w[3:]))
    result = fit_shared_expert(OLD.double(), equations=merged, config=config)
    direct = fit_shared_expert(OLD.double(), X, errors, weights=w, config=config)
    assert result.d_new.dtype == torch.float64
    assert torch.equal(result.delta_weight, direct.delta_weight) and result.diagnostics == direct.diagnostics
    assert torch.equal(merged.gram, torch.tensor([[15., 4.], [4., 5.]], dtype=torch.float64))
    assert merged.rhs.dtype == merged.e_sq_norm.dtype == torch.float64
    assert merged.token_count == 4 and merged.weight_sum == 6
    a = torch.tensor([[16.5, 4.], [4., 6.5]], dtype=torch.float64)
    expected = torch.linalg.solve(a, X.double().T @ (errors.double() * w[:, None])).T
    torch.testing.assert_close(result.delta_weight, expected, rtol=1e-14, atol=1e-14)
    diag = result.diagnostics
    assert diag.mean_gram_diag == 10 and diag.ridge_used == 1.5
    assert diag.min_eig == pytest.approx(10 - 41 ** 0.5) and diag.max_eig == pytest.approx(10 + 41 ** 0.5)
    assert diag.train.fitted_rss == pytest.approx(((errors - X.double() @ expected.T).square() * w[:, None]).sum().item())
    fp32 = fit_shared_expert(OLD, X, errors, weights=w, config=config)
    assert fp32.d_new.dtype == torch.float32
    assert torch.equal(fp32.delta_weight, fp32.d_new.double() - OLD.double())
    assert fp32.diagnostics.train.fitted_rss == pytest.approx(
        ((errors - X.double() @ fp32.delta_weight.T).square() * w[:, None]).sum().item())


def test_subtract_outputs_in_fp64_before_accumulation():
    x = torch.eye(2, dtype=torch.bfloat16)
    teacher = torch.tensor([[512., 1., -1.], [1., 2., 3.]], dtype=torch.bfloat16)
    student = torch.tensor([[1., 2., 1.], [-512., 1., 1.]], dtype=torch.bfloat16)
    residual = torch.tensor([[511., -1., -2.], [513., 1., 2.]], dtype=torch.float64)
    assert not torch.equal((teacher - student).double(), residual)
    fit = fit_shared_expert(OLD.bfloat16(), x, teacher_out=teacher, student_out=student, config=EXACT)
    assert fit.d_new.dtype == torch.float32
    assert torch.equal(fit.delta_weight, residual.T)
    assert torch.equal(x.double() @ fit.d_new.double().T, x.double() @ OLD.bfloat16().double().T + residual)
    assert fit.diagnostics == fit_shared_expert(OLD, x, residual, config=EXACT).diagnostics


def test_bf16_promotes_to_fp32_and_scores_realized_stored_weight(tmp_path):
    old = torch.tensor([[0.01233, 0.00491], [0.025, -0.015]], dtype=torch.bfloat16)
    target = torch.tensor([[2e-5, 4.9e-5], [-1e-5, 3e-5]], dtype=torch.float64)
    assert (old[0, 0].double() + target[0, 0]).bfloat16().item() == old[0, 0].item()
    x = torch.eye(2, dtype=torch.float64)
    e = x @ target.T
    eval_x = torch.tensor([[1.0, -2.0], [0.5, 1.5]], dtype=torch.float64)
    eval_e = eval_x @ target.T + torch.tensor([[1e-4, -2e-4], [0.0, 1e-4]], dtype=torch.float64)
    seen = []
    fit = fit_shared_expert(old, x, e, eval_x=eval_x, eval_residual=eval_e,
                            quantize_fn=lambda d: seen.append(d) or d, config=EXACT)
    assert fit.d_new.dtype == torch.float32 and seen[0].dtype == torch.float32
    assert fit.d_new[0, 0].item() != old[0, 0].item() and seen[0][0, 0].item() == fit.d_new[0, 0].item()
    realized = fit.d_new.double() - old.double()
    assert torch.equal(fit.delta_weight, realized)
    direct_train = (e - x @ realized.T).square().sum().item()
    direct_eval = (eval_e - eval_x @ realized.T).square().sum().item()
    assert fit.diagnostics.train.fitted_rss == pytest.approx(direct_train, abs=1e-18)
    assert fit.diagnostics.eval.fitted_rss == pytest.approx(direct_eval, abs=1e-18)
    paths = {n: tmp_path / f"bf16_{n}" for n in ("weights", "train", "eval", "output", "receipt")}
    save_file({"weight": old}, paths["weights"])
    save_file({"x": x, "residual": e}, paths["train"])
    save_file({"x": eval_x, "residual": eval_e}, paths["eval"])
    main([a for n, p in paths.items() for a in ("--" + n, str(p))] + ["--relative-ridge", "0"])
    restored = load_file(paths["output"])["weight"]
    doc = json.loads(paths["receipt"].read_text())
    assert restored.dtype == torch.float32 and torch.equal(restored, fit.d_new)
    assert doc["source_dtype"] == "torch.bfloat16" and doc["dtype"] == "torch.float32"
    assert doc["diagnostics"]["eval"]["fitted_rss"] == pytest.approx(direct_eval, abs=1e-18)
    assert doc["diagnostics"]["delta_fro_norm"] == pytest.approx(realized.norm().item(), rel=1e-14)
    # Even a sub-FP32-ULP update must report zero realized gain when storage rounds it away.
    tiny = fit_shared_expert(torch.ones(1, 1), torch.ones(1, 1), torch.tensor([[1e-9]], dtype=torch.float64), config=EXACT)
    assert tiny.d_new.item() == 1.0 and tiny.diagnostics.delta_fro_norm == 0.0
    assert tiny.diagnostics.train.mse_reduction == 0.0
    assert tiny.diagnostics.train.fitted_rss == tiny.diagnostics.train.baseline_rss


def test_singular_and_zero_designs_use_minimum_norm():
    x = torch.tensor([[1., 1., 0.]])
    old = torch.zeros(1, 3)
    e = torch.tensor([[4.]])
    result = fit_shared_expert(old, x, e, config=EXACT)
    torch.testing.assert_close(result.delta_weight, torch.tensor([[2., 2., 0.]], dtype=torch.float64))
    assert result.diagnostics.solver == "gelsd" and result.diagnostics.condition_number is None
    zero = fit_shared_expert(old, x * 0, e, config=EXACT)
    assert zero.diagnostics.solver == "zero" and torch.equal(zero.d_new, old)
    assert zero.diagnostics.train.fitted_mse == zero.diagnostics.train.baseline_mse == 16


def test_held_out_rows_and_repacked_weight_have_separate_errors():
    x = torch.eye(2)
    target = torch.tensor([[2., 3., -1.], [-2., 2., 0.]])
    w = torch.tensor([2., 1.])
    data = SharedExpertNormalEquations(2, 3).update(x, target, weights=w)
    fit = fit_shared_expert(OLD, EXACT_X, EXACT_E, config=EXACT, eval_equations=data, quantize_fn=lambda d: d + 1)
    metrics = evaluate_shared_expert_fit(DELTA, equations=data)
    assert metrics == fit.diagnostics.eval == evaluate_shared_expert_fit(
        DELTA, x, teacher_out=target + 1, student_out=torch.ones_like(target), weights=w)
    assert metrics.token_count == 2 and metrics.weight_sum == 3
    assert (metrics.baseline_rss, metrics.fitted_rss) == (36, 6)
    assert metrics.baseline_mse == 4 and metrics.fitted_mse == pytest.approx(2/3)
    assert metrics.mse_reduction == pytest.approx(10/3) and metrics.relative_mse_reduction == pytest.approx(5/6)
    assert torch.equal(fit.d_quant, OLD + DELTA.float() + 1)
    assert fit.diagnostics.quantized_eval.fitted_rss == pytest.approx(15)
    no_eval = fit_shared_expert(OLD, X, E, quantize_fn=torch.round)
    assert no_eval.d_quant is not None and no_eval.diagnostics.quantized_eval is None


def test_invalid_ridge_and_fit_inputs_fail_closed():
    for v in (-0.1, True, float("nan"), float("inf"), "1"):
        for key in ("ridge", "relative_ridge"):
            with pytest.raises(ValueError, match=key):
                SharedExpertFitConfig(**{key: v})
    eq = SharedExpertNormalEquations(2, 3)
    with pytest.raises(ValueError, match="tokens"):
        eq.solve(OLD)
    with pytest.raises(ValueError, match="dimensions"):
        eq.merge(SharedExpertNormalEquations(3, 2))
    for options in ({}, dict(teacher_out=E), dict(student_out=E), dict(residual=E, student_out=E),
                    dict(residual=E, teacher_out=E, student_out=E), dict(residual=E.T), dict(residual=E.bool()),
                    dict(residual=E * float("inf")), dict(residual=E, equations=eq)):
        with pytest.raises(ValueError):
            fit_shared_expert(OLD, X, **options)
    for w in (torch.ones(3), torch.ones(4, 1), torch.zeros(4), -torch.ones(4), torch.ones(4).bool(),
              torch.full((4,), float("nan")), torch.full((4,), float("inf"))):
        with pytest.raises(ValueError):
            fit_shared_expert(OLD, X, E, weights=w)
    for bad in (OLD.T, OLD.long(), OLD * float("nan"), OLD.to(torch.float8_e4m3fn), OLD.to(torch.float8_e5m2)):
        with pytest.raises(ValueError):
            fit_shared_expert(bad, X, E)
        with pytest.raises(ValueError, match="d_quant"):
            fit_shared_expert(OLD, X, E, quantize_fn=lambda _: bad)
    for bad in (X[:, 0], X.bool(), X * float("inf"), X.to(torch.float8_e4m3fn)):
        with pytest.raises(ValueError, match="x"):
            fit_shared_expert(OLD, bad, E)
    with pytest.raises(ValueError, match="d_new"):
        fit_shared_expert(OLD, X, E.double() * 1e39, config=EXACT)


def test_cli_writes_updated_weight_and_strict_receipt(tmp_path):
    key = "shared_expert.down_proj.weight"
    paths = {name: tmp_path / name for name in ("weights", "train", "eval", "output", "receipt")}
    save_file({key: OLD}, paths["weights"])
    save_file({"x": EXACT_X, "residual": EXACT_E}, paths["train"])
    save_file({"x": EXACT_X, "teacher_out": EXACT_E + 3, "student_out": torch.full_like(EXACT_E, 3)}, paths["eval"])
    main([arg for name, path in paths.items() for arg in ("--" + name, str(path))] +
         ["--weight-key", key, "--relative-ridge", "0"])
    restored = load_file(paths["output"])[key]
    assert torch.equal(restored, OLD + DELTA.float())
    np.testing.assert_array_equal(restored.numpy(), np.array([[2, 0], [-1, 7], [0, -2]], dtype=np.float32), strict=True)
    assert torch.equal(load_file(paths["weights"])[key], OLD)
    text = paths["receipt"].read_text()
    doc = json.loads(text)
    assert text == json.dumps(doc, indent=2, sort_keys=True, allow_nan=False)
    assert doc["schema"] == SCHEMA == "prismaquant.pact_shared_expert_fit.v1"
    assert doc["shape"] == [3, 2] and doc["source_dtype"] == "torch.float32" and doc["dtype"] == "torch.float32"
    assert doc["weight_key"] == key
    assert doc["config"] == {"ridge": 0., "relative_ridge": 0.}
    assert doc["diagnostics"]["train"] == doc["diagnostics"]["eval"]
    assert doc["diagnostics"]["train"]["fitted_mse"] == 0
    assert set(tmp_path.iterdir()) == set(paths.values())
