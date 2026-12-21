"""WS-18 activation-precision contract guards (Opus 5.6 Audit B §1.6).

Under the per-leaf activation-precision contract (``PACT_ACT_CONTRACT.md``),
runtime dispatch may execute a leaf at any precision ``a' >= a`` (Invariant 1)
and always executes decode at ``A16`` (Invariant 2). Raw joint ``(W, A)`` loss
``L(W, W_hat, a)`` is NOT monotone in activation precision because the signed
cross term ``2 * dw^T H_{a,Delta} w`` can cancel weight and activation errors at
a coarse precision ``a`` and disappear at ``A16``.

This module provides exact, fail-closed pricing helpers for WS-18 scorers:
- ``monotonic_activation_losses``: upper-envelope effective loss
  ``effective_loss(W, W_hat, a) = max_{a' >= a} L(W, W_hat, a')`` anchored at
  ``A16``, guaranteeing that executing any precision ``a' >= a`` never exceeds
  the priced loss.
- ``joint_wa_gram_loss`` / ``joint_wa_sample_loss`` /
  ``monotonic_joint_wa_losses``: exact closed-form ``(W, A)`` Gram scoring with
  optional per-row negative cross-term flooring (``max(0, cross_i)``) and
  monotonic upper-envelope pricing.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math

A16_BITS = 16
#: Default executable activation bit-width ladder under PACT_ACT_CONTRACT Invariant 1 (A4 <= A8 <= A16).
CONTRACT_EXECUTABLE_ACT_BITS = (4, 8, A16_BITS)


@dataclass(frozen=True, slots=True)
class JointWALoss:
    """Closed-form joint ``(W, A)`` Gram loss decomposition."""

    loss: float
    raw_loss: float
    weight_term: float
    cross_term: float
    act_term: float
    floored_loss: float
    floor_negative_cross: bool


@dataclass(frozen=True, slots=True)
class JointWASampleLoss:
    """Sample-level joint ``(W, A)`` loss alongside its exact ``A16`` baseline."""

    loss: float
    raw_loss: float
    a16_loss: float
    upper_envelope_loss: float
    floored_loss: float
    weight_term: float
    cross_term: float
    act_term: float
    floor_negative_cross: bool


def _require_finite_number(value, *, name: str, positive: bool = False, nonnegative: bool = False) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite real number, got {value!r}")
    out = float(value)
    if positive and out <= 0.0:
        raise ValueError(f"{name} must be strictly positive, got {value!r}")
    if nonnegative and out < 0.0:
        raise ValueError(f"{name} must be non-negative, got {value!r}")
    return out


def _validate_executable_bits(executable_bits, *, anchor: float, require_a16: bool) -> tuple[float, ...] | None:
    if executable_bits is None:
        return None
    if isinstance(executable_bits, (str, bytes)) or not hasattr(executable_bits, "__iter__"):
        raise ValueError(f"executable_bits must be a non-empty iterable of bit-widths, got {executable_bits!r}")
    vals = sorted({_require_finite_number(b, name="executable_bits entry", positive=True) for b in executable_bits})
    if not vals:
        raise ValueError("executable_bits must be non-empty")
    if require_a16 and anchor not in vals:
        raise ValueError(f"executable_bits {vals} must include the A16 anchor {anchor:g}")
    return tuple(vals)


def monotonic_activation_losses(
    losses_by_bits: Mapping[int | float, float],
    *,
    a16_bits: int | float = A16_BITS,
    require_a16: bool = True,
    executable_bits: tuple[int | float, ...] | list[int | float] | set[int | float] | None = CONTRACT_EXECUTABLE_ACT_BITS,
) -> dict[int | float, float]:
    """Compute ``effective_loss(a) = max_{a' >= a} L(a')`` over candidate bit-widths.

    Ensures Invariant 1 safety: upgrading execution from ``a`` to any higher
    executable precision ``a' >= a`` (including every intermediate rung such as
    ``A8`` and the ``A16`` anchor) can never exceed the priced loss.
    """
    if not isinstance(losses_by_bits, Mapping) or not losses_by_bits:
        raise ValueError("losses_by_bits must be a non-empty mapping")
    if type(require_a16) is not bool:
        raise ValueError(f"require_a16 must be a bool, got {require_a16!r}")
    anchor = _require_finite_number(a16_bits, name="a16_bits", positive=True)
    exec_ladder = _validate_executable_bits(executable_bits, anchor=anchor, require_a16=require_a16)

    validated: list[tuple[int | float, float]] = []
    seen_float_bits: set[float] = set()
    for bits, raw in losses_by_bits.items():
        fbits = _require_finite_number(bits, name="activation_bits", positive=True)
        if fbits in seen_float_bits:
            raise ValueError(f"duplicate numeric activation bit-width {bits!r}")
        seen_float_bits.add(fbits)
        loss = _require_finite_number(raw, name=f"loss[{bits!r}]", nonnegative=True)
        validated.append((bits, loss))

    if require_a16 and not any(float(bits) >= anchor for bits, _ in validated):
        raise ValueError(
            f"monotonic_activation_losses requires an A16 (>={anchor:g}-bit) anchor price; "
            f"got bit-widths {sorted(b for b, _ in validated)}"
        )

    if exec_ladder is not None:
        exec_set = set(exec_ladder)
        for bits, _ in validated:
            fbits = float(bits)
            if fbits not in exec_set:
                raise ValueError(
                    f"activation bit-width {bits!r} is not in executable_bits {list(exec_ladder)}"
                )
        min_bits = min(seen_float_bits)
        missing_higher = [b for b in exec_ladder if b > min_bits and b not in seen_float_bits]
        if missing_higher:
            raise ValueError(
                f"missing executable higher activation precision(s) {missing_higher} required above {min_bits:g}-bit"
            )

    validated.sort(key=lambda pair: pair[0])
    running_max = -math.inf
    effective_rev: dict[int | float, float] = {}
    for bits, loss in reversed(validated):
        if loss > running_max:
            running_max = loss
        effective_rev[bits] = running_max
    return {bits: effective_rev[bits] for bits, _ in validated}


def _require_finite_tensor(tensor, *, name: str):
    import torch

    if not isinstance(tensor, torch.Tensor):
        raise ValueError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
    if not tensor.is_floating_point():
        raise ValueError(f"{name} must be a real floating-point tensor, got dtype {tensor.dtype}")
    if tensor.numel() == 0:
        raise ValueError(f"{name} must be non-empty")
    if not bool(torch.isfinite(tensor).all()):
        raise ValueError(f"{name} contains non-finite values")
    return tensor


def joint_wa_gram_loss(
    weight,
    w_hat,
    h_aa,
    h_a_delta,
    h_delta_delta,
    *,
    fisher_diag=None,
    floor_negative_cross: bool = False,
    scale: float = 1.0,
) -> JointWALoss:
    """Evaluate ``scale * sum_i g_i (dw_i^T H_aa dw_i + 2 dw_i^T H_{a,Delta} w_i + w_i^T H_{Delta,Delta} w_i)``.

    Here ``H_aa = X_hat^T X_hat``, ``H_{a,Delta} = X_hat^T (X_hat - X)``, and
    ``H_{Delta,Delta} = (X_hat - X)^T (X_hat - X)`` for ``weight, w_hat`` of
    shape ``[O, K]``. When ``floor_negative_cross=True``, negative per-row cross
    terms are clamped to ``0.0`` so fortuitous weight/activation cancellations
    cannot artificially depress the loss.
    """
    import torch

    if type(floor_negative_cross) is not bool:
        raise ValueError(f"floor_negative_cross must be a bool, got {floor_negative_cross!r}")
    factor = _require_finite_number(scale, name="scale", positive=True)

    w_t = _require_finite_tensor(weight, name="weight")
    wh_t = _require_finite_tensor(w_hat, name="w_hat")
    if w_t.ndim != 2 or tuple(wh_t.shape) != tuple(w_t.shape):
        raise ValueError(f"weight and w_hat must be 2D tensors with equal shape, got {tuple(w_t.shape)} and {tuple(wh_t.shape)}")
    out_dim, in_dim = w_t.shape

    haa = _require_finite_tensor(h_aa, name="h_aa")
    had = _require_finite_tensor(h_a_delta, name="h_a_delta")
    hdd = _require_finite_tensor(h_delta_delta, name="h_delta_delta")
    expected_gram = (in_dim, in_dim)
    for label, mat in (("h_aa", haa), ("h_a_delta", had), ("h_delta_delta", hdd)):
        if tuple(mat.shape) != expected_gram:
            raise ValueError(f"{label} must have shape {expected_gram}, got {tuple(mat.shape)}")

    device = w_t.device
    w64 = w_t.detach().to(device=device, dtype=torch.float64)
    dw64 = wh_t.detach().to(device=device, dtype=torch.float64) - w64
    haa64 = haa.detach().to(device=device, dtype=torch.float64)
    had64 = had.detach().to(device=device, dtype=torch.float64)
    hdd64 = hdd.detach().to(device=device, dtype=torch.float64)

    if fisher_diag is None:
        g64 = torch.ones(out_dim, device=device, dtype=torch.float64)
    else:
        fd = _require_finite_tensor(fisher_diag, name="fisher_diag")
        if fd.ndim != 1 or fd.shape[0] != out_dim:
            raise ValueError(f"fisher_diag must have shape ({out_dim},), got {tuple(fd.shape)}")
        if bool((fd < 0).any()):
            raise ValueError("fisher_diag must be non-negative")
        g64 = fd.detach().to(device=device, dtype=torch.float64)

    w_rows = ((dw64 @ haa64) * dw64).sum(dim=-1)
    c_rows = 2.0 * ((dw64 @ had64) * w64).sum(dim=-1)
    a_rows = ((w64 @ hdd64) * w64).sum(dim=-1)

    weight_term = float(factor * (g64 * w_rows).sum().item())
    cross_term = float(factor * (g64 * c_rows).sum().item())
    act_term = float(factor * (g64 * a_rows).sum().item())
    raw_loss = float(factor * (g64 * (w_rows + c_rows + a_rows)).sum().item())
    floored_loss = float(factor * (g64 * (w_rows + c_rows.clamp_min(0.0) + a_rows)).sum().item())

    return JointWALoss(
        loss=floored_loss if floor_negative_cross else raw_loss,
        raw_loss=raw_loss,
        weight_term=weight_term,
        cross_term=cross_term,
        act_term=act_term,
        floored_loss=floored_loss,
        floor_negative_cross=floor_negative_cross,
    )


def joint_wa_sample_loss(
    weight,
    w_hat,
    x,
    x_hat,
    *,
    fisher_diag=None,
    floor_negative_cross: bool = False,
    scale: float = 1.0,
) -> JointWASampleLoss:
    """Compute exact sample-level joint ``(W, A)`` loss, ``A16`` loss, and upper envelope."""
    import torch

    w_t = _require_finite_tensor(weight, name="weight")
    if w_t.ndim != 2:
        raise ValueError(f"weight must be a 2D tensor, got shape {tuple(w_t.shape)}")
    in_dim = w_t.shape[1]

    x_t = _require_finite_tensor(x, name="x")
    xh_t = _require_finite_tensor(x_hat, name="x_hat")
    if x_t.ndim < 2 or tuple(xh_t.shape) != tuple(x_t.shape) or x_t.shape[-1] != in_dim:
        raise ValueError(
            f"x and x_hat must have identical shape [..., {in_dim}], got {tuple(x_t.shape)} and {tuple(xh_t.shape)}"
        )

    device = w_t.device
    x64 = x_t.detach().reshape(-1, in_dim).to(device=device, dtype=torch.float64)
    xh64 = xh_t.detach().reshape(-1, in_dim).to(device=device, dtype=torch.float64)
    dx64 = xh64 - x64

    h_aa = xh64.T @ xh64
    h_a_delta = xh64.T @ dx64
    h_delta_delta = dx64.T @ dx64
    h_xx = x64.T @ x64
    zeros = torch.zeros_like(h_xx)

    gram = joint_wa_gram_loss(
        w_t,
        w_hat,
        h_aa,
        h_a_delta,
        h_delta_delta,
        fisher_diag=fisher_diag,
        floor_negative_cross=floor_negative_cross,
        scale=scale,
    )
    a16 = joint_wa_gram_loss(
        w_t,
        w_hat,
        h_xx,
        zeros,
        zeros,
        fisher_diag=fisher_diag,
        floor_negative_cross=False,
        scale=scale,
    )
    raw_loss = max(0.0, gram.raw_loss)
    a16_loss = max(0.0, a16.raw_loss)
    floored_loss = max(0.0, gram.floored_loss)
    upper_envelope_loss = max(raw_loss, a16_loss)
    selected = max(floored_loss, a16_loss) if floor_negative_cross else upper_envelope_loss

    return JointWASampleLoss(
        loss=selected,
        raw_loss=raw_loss,
        a16_loss=a16_loss,
        upper_envelope_loss=upper_envelope_loss,
        floored_loss=floored_loss,
        weight_term=gram.weight_term,
        cross_term=gram.cross_term,
        act_term=gram.act_term,
        floor_negative_cross=floor_negative_cross,
    )


def monotonic_joint_wa_losses(
    weight,
    w_hat,
    x,
    x_hat_by_bits: Mapping[int | float, object],
    *,
    fisher_diag=None,
    floor_negative_cross: bool = False,
    scale: float = 1.0,
    a16_bits: int | float = A16_BITS,
    executable_bits: tuple[int | float, ...] | list[int | float] | set[int | float] | None = CONTRACT_EXECUTABLE_ACT_BITS,
) -> dict[int | float, float]:
    """Score candidate activation bit-widths and return Invariant-1-safe monotonic losses.

    Always anchors ``a16_bits`` to the exact unquantized ``x`` baseline (refusing
    any caller-supplied ``x_hat_by_bits[a16_bits]`` that differs from ``x``) and
    requires every intermediate executable precision in ``executable_bits`` above
    the lowest scored precision.
    """
    import torch

    if not isinstance(x_hat_by_bits, Mapping) or not x_hat_by_bits:
        raise ValueError("x_hat_by_bits must be a non-empty mapping")
    anchor = _require_finite_number(a16_bits, name="a16_bits", positive=True)
    x_t = _require_finite_tensor(x, name="x")
    x64_ref = x_t.detach().to(dtype=torch.float64)

    raw_by_bits: dict[int | float, float] = {}
    a16_loss_val: float | None = None
    a16_key_out: int | float = a16_bits
    for bits, x_hat in x_hat_by_bits.items():
        fbits = _require_finite_number(bits, name="activation_bits", positive=True)
        xh_t = _require_finite_tensor(x_hat, name=f"x_hat_by_bits[{bits!r}]")
        if fbits == anchor:
            if (tuple(xh_t.shape) != tuple(x_t.shape)
                    or not bool(torch.equal(xh_t.detach().to(device=x_t.device, dtype=torch.float64), x64_ref))):
                raise ValueError("x_hat_by_bits[a16_bits] must equal unquantized x")
            a16_key_out = bits
        res = joint_wa_sample_loss(
            weight,
            w_hat,
            x,
            x_hat,
            fisher_diag=fisher_diag,
            floor_negative_cross=floor_negative_cross,
            scale=scale,
        )
        raw_by_bits[bits] = res.a16_loss if fbits == anchor else (res.floored_loss if floor_negative_cross else res.raw_loss)
        a16_loss_val = res.a16_loss

    assert a16_loss_val is not None
    raw_by_bits[a16_key_out] = a16_loss_val
    return monotonic_activation_losses(
        raw_by_bits, a16_bits=a16_bits, require_a16=True, executable_bits=executable_bits,
    )
