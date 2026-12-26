"""Fit the shared down projection to the complete MoE error on fixed student routes.

X contains the student's shared features after the scalar gate. E is teacher
output minus student output on the same histories. In row-vector notation,
Delta_D_row = (X.T @ X + lambda * I)^-1 @ X.T @ E has shape [d_in, d_out].
PyTorch Linear stores [d_out, d_in] and computes x @ weight.T. Thus
delta_weight = Delta_D_row.T and d_new = d_old + delta_weight minimize
||E - X @ delta_weight.T||_F^2 plus the ridge penalty. Repack d_new in place.
"""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass, replace
from math import isfinite
import os
from pathlib import Path
from sys import float_info
from tempfile import NamedTemporaryFile

import torch
from torch import Tensor

from .contract_checks import Contract

SCHEMA = "prismaquant.pact_shared_expert_fit.v1"
_SUPPORTED_DTYPES = frozenset((torch.float16, torch.bfloat16, torch.float32, torch.float64))
require = Contract().require


@dataclass(frozen=True)
class SharedExpertFitConfig:
    ridge: float = 0.0
    relative_ridge: float = 1e-4

    def __post_init__(self):
        for key, value in vars(self).items():
            require(type(value) in (int, float) and 0 <= value <= float_info.max,
                    f"{key} must be finite and nonnegative")


@dataclass(frozen=True)
class SharedExpertEvalMetrics:
    """MSE averages all output coordinates. Weights apply to token rows."""
    baseline_mse: float
    fitted_mse: float
    mse_reduction: float
    relative_mse_reduction: float | None
    baseline_rss: float
    fitted_rss: float
    token_count: int
    weight_sum: float

    def to_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class SharedExpertFitDiagnostics:
    train: SharedExpertEvalMetrics
    eval: SharedExpertEvalMetrics | None
    quantized_eval: SharedExpertEvalMetrics | None
    delta_fro_norm: float
    d_old_fro_norm: float
    relative_weight_delta: float | None
    min_eig: float
    max_eig: float
    condition_number: float | None
    ridge_used: float
    mean_gram_diag: float
    solver: str

    def to_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class SharedExpertFitResult:
    d_new: Tensor
    delta_weight: Tensor
    d_quant: Tensor | None
    diagnostics: SharedExpertFitDiagnostics


def _check_tensor(value, name, shape):
    require(isinstance(value, Tensor) and value.dtype in _SUPPORTED_DTYPES and value.ndim == len(shape)
            and all(n is None or n == size for n, size in zip(shape, value.shape))
            and torch.isfinite(value).all(),
            f"{name} must be a finite fp16/bf16/fp32/fp64 tensor of shape {shape}")


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None


class SharedExpertNormalEquations:
    """Accumulate weighted FP64 sufficient statistics without retaining token batches."""

    def __init__(self, d_in, d_out, *, device="cpu"):
        require(all(type(n) is int and n > 0 for n in (d_in, d_out)), "expected positive input and output widths")
        self.gram = torch.zeros((d_in, d_in), dtype=torch.float64, device=device)
        self.rhs = self.gram.new_zeros((d_in, d_out))
        self.e_sq_norm = self.gram.new_zeros(())
        self.token_count = 0
        self.weight_sum = 0.0

    @torch.no_grad()
    def update(self, x, residual=None, *, teacher_out=None, student_out=None, weights=None):
        d_in, d_out = self.rhs.shape
        _check_tensor(x, "x", (None, d_in))
        n = len(x)
        x = x.to(self.gram)
        if residual is None:
            _check_tensor(teacher_out, "teacher_out", (n, d_out))
            _check_tensor(student_out, "student_out", (n, d_out))
            error = teacher_out.to(self.gram) - student_out.to(self.gram)
        else:
            require(teacher_out is None and student_out is None, "give residual or teacher_out and student_out")
            _check_tensor(residual, "residual", (n, d_out))
            error = residual.to(self.gram)
        if weights is None:
            weighted_x, weighted_error, mass = x, error, n
        else:
            _check_tensor(weights, "weights", (n,))
            w = weights.to(self.gram)[:, None]
            require((w >= 0).all(), "weights must be nonnegative")
            weighted_x, weighted_error, mass = w * x, w * error, w.sum().item()
        self.gram.addmm_(x.T, weighted_x)
        self.rhs.addmm_(x.T, weighted_error)
        self.e_sq_norm.add_((error * weighted_error).sum())
        self.token_count += n
        self.weight_sum += mass
        return self

    def merge(self, other):
        require(isinstance(other, SharedExpertNormalEquations) and self.rhs.shape == other.rhs.shape,
                "normal equation dimensions differ")
        self.gram.add_(other.gram.to(self.gram))
        self.rhs.add_(other.rhs.to(self.rhs))
        self.e_sq_norm.add_(other.e_sq_norm.to(self.e_sq_norm))
        self.token_count += other.token_count
        self.weight_sum += other.weight_sum
        return self

    def _require_data(self):
        require(self.token_count > 0 and isfinite(self.weight_sum) and self.weight_sum > 0,
                "fit requires tokens with positive total weight")
        require(all(torch.isfinite(t).all() for t in (self.gram, self.rhs, self.e_sq_norm)),
                "non-finite normal equations")

    def _evaluate(self, delta_weight):
        self._require_data()
        delta = delta_weight.to(self.gram).T
        baseline = self.e_sq_norm.item()
        fitted = baseline + (delta * (self.gram @ delta - 2 * self.rhs)).sum().item()
        require(isfinite(fitted), "non-finite fitted error")
        fitted = max(0.0, fitted)  # An exact fit can round below zero in the expanded square.
        count = self.weight_sum * self.rhs.shape[1]
        return SharedExpertEvalMetrics(baseline / count, fitted / count, (baseline - fitted) / count,
                                       _ratio(baseline - fitted, baseline), baseline, fitted,
                                       self.token_count, self.weight_sum)

    @torch.no_grad()
    def solve(self, d_old, config=None) -> SharedExpertFitResult:
        self._require_data()
        _check_tensor(d_old, "d_old", self.rhs.T.shape)
        config = SharedExpertFitConfig() if config is None else config
        require(isinstance(config, SharedExpertFitConfig), "invalid shared expert fit config")
        gram = 0.5 * (self.gram + self.gram.T)
        eigenvalues = torch.linalg.eigvalsh(gram)
        low, high, mean = torch.stack((eigenvalues[0], eigenvalues[-1], gram.diagonal().mean())).tolist()
        ridge = config.ridge + config.relative_ridge * mean
        require(all(map(isfinite, (low, high, ridge))), "non-finite Gram spectrum or ridge")
        gram.diagonal().add_(ridge)
        factor, info = torch.linalg.cholesky_ex(gram)
        if info.item() == 0 and (ridge > 0 or (low > 0 and self.token_count >= len(gram))):
            correction = torch.cholesky_solve(self.rhs, factor)
            solver = "cholesky"
        elif not ridge and high == 0:
            correction = torch.zeros_like(self.rhs)
            solver = "zero"
        else:
            require(ridge == 0, "regularized Gram matrix is not positive definite")
            # Only the CPU LAPACK driver supports the minimum-norm rank-deficient solve.
            correction = torch.linalg.lstsq(gram.cpu(), self.rhs.cpu(), driver="gelsd").solution.to(self.gram)
            solver = "gelsd"
        delta = correction.T.contiguous().to(d_old.device)
        _check_tensor(delta, "delta_weight", d_old.shape)
        old = d_old.double()
        # Keep at least FP32 precision so narrow BF16/FP16 inputs do not drop small updates before repacking.
        out_dtype = torch.promote_types(d_old.dtype, torch.float32)
        new = (old + delta).to(device=d_old.device, dtype=out_dtype)
        _check_tensor(new, "d_new", d_old.shape)
        realized = new.double() - old
        change, norm = realized.norm().item(), old.norm().item()
        diagnostics = SharedExpertFitDiagnostics(
            self._evaluate(realized), None, None, change, norm, _ratio(change, norm),
            low, high, high / low if low > 0 else None, ridge, mean, solver)
        return SharedExpertFitResult(new, realized, None, diagnostics)


def _fit_data(weight, x, residual, teacher_out, student_out, weights, equations):
    _check_tensor(weight, "weight", (None, None))
    if equations is not None:
        require(all(v is None for v in (x, residual, teacher_out, student_out, weights)),
                "give equations or a batch")
        require(isinstance(equations, SharedExpertNormalEquations) and equations.rhs.T.shape == weight.shape,
                "normal equation dimensions differ from weight")
        return equations
    return SharedExpertNormalEquations(*weight.T.shape, device=weight.device).update(
        x, residual, teacher_out=teacher_out, student_out=student_out, weights=weights)


@torch.no_grad()
def evaluate_shared_expert_fit(delta_weight, x=None, residual=None, *, teacher_out=None, student_out=None,
                               weights=None, equations=None) -> SharedExpertEvalMetrics:
    data = _fit_data(delta_weight, x, residual, teacher_out, student_out, weights, equations)
    return data._evaluate(delta_weight)


@torch.no_grad()
def fit_shared_expert(d_old, x=None, residual=None, *, teacher_out=None, student_out=None, weights=None,
                      equations=None, eval_x=None, eval_residual=None, eval_teacher_out=None, eval_student_out=None,
                      eval_weights=None, eval_equations=None, quantize_fn=None, config=None) -> SharedExpertFitResult:
    train = _fit_data(d_old, x, residual, teacher_out, student_out, weights, equations)
    result = train.solve(d_old, config)
    quant = None
    if quantize_fn is not None:
        quant = quantize_fn(result.d_new.clone())
        _check_tensor(quant, "d_quant", d_old.shape)
    held_out = (eval_x, eval_residual, eval_teacher_out, eval_student_out, eval_weights, eval_equations)
    diagnostics = result.diagnostics
    if any(v is not None for v in held_out):
        data = _fit_data(d_old, *held_out)
        diagnostics = replace(diagnostics, eval=data._evaluate(result.delta_weight),
                              quantized_eval=None if quant is None else data._evaluate(
                                  quant.to(device=d_old.device, dtype=torch.float64) - d_old.double()))
    return replace(result, d_quant=quant, diagnostics=diagnostics)


def _fit_one(task):
    index, expert, inputs = task
    return index, expert, fit_shared_expert(**inputs)


def fit_shared_experts(fits, *, ordered_map=map) -> dict[str, SharedExpertFitResult]:
    """One ``fit_shared_expert`` for each expert, from ``{expert: keyword inputs}``, in the order of ``fits``.

    Each expert keeps its own closed-form solve, ridge and diagnostics. ``ordered_map`` runs the fits. Each fit names its
    expert, so a map that loses, repeats or moves one refuses."""
    tasks = tuple((i, expert, inputs) for i, (expert, inputs) in enumerate(fits.items()))
    results = list(ordered_map(_fit_one, list(tasks)))
    require([r[:2] for r in results] == [t[:2] for t in tasks], "the map lost, repeated or moved an expert fit")
    return {expert: result for _, expert, result in results}


@contextmanager
def _fit_output(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
    try:
        yield temp
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def main(argv=None):
    import argparse
    from safetensors.torch import load_file, save_file
    from .digests import DIRECT_ASCII_INDENT2_STRICT

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("weights", "train", "eval", "output", "receipt"):
        parser.add_argument("--" + name, type=Path, required=name in ("weights", "train", "output"))
    for key, default in (("weight", "weight"), ("x", "x"), ("residual", "residual"), ("teacher", "teacher_out"),
                         ("student", "student_out"), ("sample-weight", "weights")):
        parser.add_argument(f"--{key}-key", default=default)
    parser.add_argument("--ridge", type=float, default=SharedExpertFitConfig.ridge)
    parser.add_argument("--relative-ridge", type=float, default=SharedExpertFitConfig.relative_ridge)
    args = parser.parse_args(argv)
    config = SharedExpertFitConfig(args.ridge, args.relative_ridge)
    weights = load_file(args.weights)
    old = weights[args.weight_key]

    def read_batch(path):
        batch = load_file(path)
        return _fit_data(old, batch[args.x_key], batch.get(args.residual_key), batch.get(args.teacher_key),
                         batch.get(args.student_key), batch.get(args.sample_weight_key), None)

    result = fit_shared_expert(old, equations=read_batch(args.train),
                               eval_equations=read_batch(args.eval) if args.eval else None, config=config)
    weights[args.weight_key] = result.d_new
    with (_fit_output(args.receipt) if args.receipt else nullcontext()) as path:
        if path is not None:
            require(args.receipt.resolve() != args.output.resolve(), "receipt and output paths must differ")
            receipt = dict(schema=SCHEMA, weight_key=args.weight_key, shape=list(old.shape),
                           source_dtype=str(old.dtype), dtype=str(result.d_new.dtype),
                           config=asdict(config), diagnostics=result.diagnostics.to_dict())
            path.write_bytes(DIRECT_ASCII_INDENT2_STRICT.encoded(receipt))
        with _fit_output(args.output) as temp:
            save_file(weights, temp)


if __name__ == "__main__":
    main()
