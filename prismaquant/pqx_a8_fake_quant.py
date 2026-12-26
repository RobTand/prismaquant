"""URTQ1 prefill operands and straight-through scale fitting. Codewords have shape [K, N]."""
from __future__ import annotations

import re

import torch
from torch import Tensor, nn

from .pqx_spec import FP16_MAX, FP16_NORMAL_MIN
from .urtq_spec import is_urtq1_a16_only_leaf

INT8_GROUP = 128
INT8_STEP = 1.5068359375 / 127
ACT_MODES = ("a16", "fp8_e4m3", "int8")
_GROUPED_LEAF_RE = re.compile(r"\.g(?:0|[1-9][0-9]*)$")


def is_a16_only_leaf(leaf_name: str) -> bool:
    return is_urtq1_a16_only_leaf(leaf_name) or bool(_GROUPED_LEAF_RE.search(leaf_name))


def leaf_activation_mode(leaf_name: str, act_mode: str) -> str:
    if act_mode not in ACT_MODES:
        raise ValueError(f"unknown activation mode {act_mode!r}")
    return "a16" if is_a16_only_leaf(leaf_name) else act_mode


class _StraightThrough(torch.autograd.Function):
    """Keep the rounded bits, including signed zero, without subtracting large operands."""

    @staticmethod
    def forward(ctx, source, rounded):
        return rounded

    @staticmethod
    def backward(ctx, grad):
        return grad, None


def _shift(x, exponent):
    # Both factors must be normal FP32. Do the small shift first on reconstruction.
    first = exponent.clamp(-126, 127)
    return torch.ldexp(torch.ldexp(x, exponent - first), first)


def _exponent(peak, offset=0):
    mantissa, exponent = torch.frexp(peak)
    return torch.where((peak > 0) & peak.isfinite(), exponent - (mantissa == 0.5).int() - offset, 0)


def _e4m3(x):
    return x.clamp(-448, 448).to(torch.float8_e4m3fn).float()


def quantize_activation_fp8(q: Tensor) -> Tensor:
    x = q.detach().float()
    peak = x.abs().amax(-1, keepdim=True)
    er = _exponent(peak, 8)
    rounded = _shift(_e4m3(_shift(x, -er)), er)
    return _StraightThrough.apply(q, rounded.masked_fill(~peak.isfinite(), torch.nan))


def quantize_codeword_fp8(c: Tensor) -> Tensor:
    return _StraightThrough.apply(c, _e4m3(c.detach().float() * 64) / 64)


def quantize_activation_int8(q: Tensor) -> Tensor:
    k = q.shape[-1]
    x = nn.functional.pad(q.detach().float(), (0, -k % INT8_GROUP)).unflatten(-1, (-1, INT8_GROUP))
    peak = x.abs().amax(-1, keepdim=True)
    eg = _exponent(peak)
    mx = _shift(peak, -eg)
    top = torch.full_like(mx, 127)
    codes = (_shift(x, -eg) * (top / mx.masked_fill(mx == 0, 1))).clamp(-127, 127).round()
    rounded = _shift(codes * (mx / top), eg).masked_fill(~peak.isfinite(), torch.nan)
    return _StraightThrough.apply(q, rounded.flatten(-2)[..., :k])


def quantize_codeword_int8(c: Tensor) -> Tensor:
    step = c.new_tensor(INT8_STEP, dtype=torch.float32)
    codes = (c.detach().float() / step).clamp(-127, 127).round()
    return _StraightThrough.apply(c, codes * step)


def fp16_ste(x: Tensor) -> Tensor:
    """Round once to normal FP16. A dead channel always stores positive zero."""
    words = x.detach().masked_fill(x == 0, 0.).half()
    valid = words.isfinite() & ((x == 0) | (words.abs() >= FP16_NORMAL_MIN))
    if not x.is_cuda and not valid.all():
        raise ValueError("scale needs a repack outside the FP16 normal range")
    return _StraightThrough.apply(x, words.float().masked_fill(~valid, torch.nan))


def balance_and_fp16_ste(su: Tensor | None, sv: Tensor) -> tuple[Tensor | None, Tensor]:
    """Use the QAD peak balance in FP64. Keep the balance fixed during differentiation."""
    if su is None:
        return None, fp16_ste(sv)
    u, v = su.double(), sv.double()
    a, b = u.detach().abs(), v.detach().abs()
    umax, vmax = a.amax(), b.amax()
    lo = torch.maximum(FP16_NORMAL_MIN / a.masked_fill(a == 0, torch.inf).amin(), vmax / FP16_MAX)
    hi = torch.minimum(FP16_MAX / umax, b.masked_fill(b == 0, torch.inf).amin() / FP16_NORMAL_MIN)
    peak = (vmax / umax).sqrt()
    alpha = torch.where((umax > 0) & (vmax > 0), peak.clamp(lo, hi), 1.)
    if not su.is_cuda and lo > hi:
        raise ValueError("infeasible FP16 balance")
    alpha = alpha.masked_fill(lo > hi, torch.nan)
    return fp16_ste(u * alpha), fp16_ste(v / alpha)


def a8_urtq_linear(x: Tensor, c_kn: Tensor, su: Tensor | None, sv: Tensor, act_mode="fp8_e4m3",
                   bias: Tensor | None = None, *, fp16_ste=True) -> Tensor:
    if fp16_ste:
        su, sv = balance_and_fp16_ste(su, sv)
    q = x.float() if su is None else x.float() * su.float()
    if act_mode == "fp8_e4m3":
        q, c_kn = quantize_activation_fp8(q), quantize_codeword_fp8(c_kn)
    elif act_mode == "int8":
        q, c_kn = quantize_activation_int8(q), quantize_codeword_int8(c_kn)
    elif act_mode != "a16":
        raise ValueError(f"unknown activation mode {act_mode!r}")
    y = (q @ c_kn.float()) * sv.float()
    return (y if bias is None else y + bias.float()).to(x.dtype)


class A8UrtqLinear(nn.Module):
    """Fit positive scale ratios. Frozen base scales retain their signs and dead channels."""

    def __init__(self, c_kn, su, sv, act_mode="fp8_e4m3", bias=None, *, fp16_ste=True, leaf_name=""):
        super().__init__()
        if (c_kn.ndim != 2 or sv.shape != (c_kn.shape[1],) or (su is not None and su.shape != (len(c_kn),))
                or (bias is not None and bias.shape != sv.shape)):
            raise ValueError("invalid URTQ1 linear dimensions")
        self.leaf_name = leaf_name
        self.act_mode = leaf_activation_mode(leaf_name, act_mode)
        self.fp16_ste = fp16_ste
        for name, value in (("c_kn", c_kn), ("su", su), ("sv", sv), ("bias", bias)):
            self.register_buffer(name, None if value is None else value.detach())
        self.log_u = None if su is None else nn.Parameter(torch.zeros_like(su, dtype=torch.float32))
        self.log_v = nn.Parameter(torch.zeros_like(sv, dtype=torch.float32))

    def _scales(self):
        u = None if self.su is None else self.su.double() * self.log_u.exp().double()
        return u, self.sv.double() * self.log_v.exp().double()

    @torch.no_grad()
    def effective_scales(self):
        """Return the FP16 words that the checkpoint writer must store."""
        u, v = balance_and_fp16_ste(*self._scales())
        return None if u is None else u.half(), v.half()

    def forward(self, x):
        if not x.is_floating_point() or not x.ndim or x.shape[-1] != len(self.c_kn):
            raise ValueError("invalid URTQ1 inputs")
        return a8_urtq_linear(x, self.c_kn, *self._scales(), self.act_mode, self.bias, fp16_ste=self.fp16_ste)
