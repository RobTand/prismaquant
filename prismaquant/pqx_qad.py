"""Experimental post-pack QAD for the signed scales of PQX trellis leaves (URTQ1 and legacy mul1) and for RMSNorm weights."""
from __future__ import annotations

import errno
import fcntl
import json
import math
import os
import stat
import struct
import sys
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import ExitStack, contextmanager, suppress
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from typing import BinaryIO
from uuid import uuid4

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .digests import DIRECT_ASCII_SPACED_LAX, IncrementalSha256, bytes_sha256hex, file_sha256hex
from .pqx_checkpoint import fsync_dir, read_checkpoint_sums, refresh_checkpoint_sums
from .urtq_spec import URTQ1_MARKER, check_urtq_tensors
from .pqx_header import check_pqx_header
from .pqx_spec import FP16_MAX, FP16_NORMAL_MIN, LEGACY_EXT_TRELLIS_SUFFIX, MUL1_MULTIPLIER, PAD_TO, STRICT_RATES, TILE
from .safetensors_header import read_descriptor_header, safetensors_header_spans
from .ieee_matmul import ieee_matmul_ctx

PathLike = str | Path
_QAD_FLOATS = {"F16": torch.float16, "BF16": torch.bfloat16, "F32": torch.float32}
_QAD_FROZEN = (".trellis", ".ext.trellis", ".mul1", ".urtq1")
_MARKERS = {".mul1": struct.pack("<I", MUL1_MULTIPLIER), ".urtq1": struct.pack("<I", URTQ1_MARKER)}


def _qad_require(ok: object, message: str) -> None:
    if not ok:
        raise ValueError(message)


def _qad_finite(x: Tensor, name: str, ndim: int = 1, *, cpu_only: bool = True) -> None:
    _qad_require(isinstance(x, Tensor) and (not cpu_only or x.device.type == "cpu") and x.is_floating_point()
                 and x.ndim == ndim and x.numel() and x.isfinite().all(), f"invalid or non-finite {name}")


def hadamard(block_size: int = PAD_TO, dtype: torch.dtype = torch.float64) -> Tensor:
    _qad_require(type(block_size) is int and block_size > 0 and block_size & (block_size - 1) == 0,
                 "block size must be a power of two")
    h = torch.ones(1, 1, dtype=dtype, device="cpu")
    h2 = h.new_tensor([[1, 1], [1, -1]])
    while h.size(0) < block_size:
        h = torch.kron(h, h2)
    return h / math.sqrt(block_size)


def exl3_weight(inner: Tensor, suh: Tensor, svh: Tensor, block_size: int = PAD_TO) -> Tensor:
    """Return padded [input, output]. Legacy mul1 decode, with the scale order and storage casts of its wire."""
    _qad_finite(inner, "inner", 2)
    _qad_finite(suh, "suh")
    _qad_finite(svh, "svh")
    m, n = inner.shape
    work = torch.float64 if inner.dtype == torch.float64 else torch.float32
    h = hadamard(block_size, work)
    _qad_require((m, n) == (len(suh), len(svh)) and m % block_size == n % block_size == 0,
                 "invalid padded dimensions")
    with ieee_matmul_ctx():
        w = (h @ inner.to(work).reshape(-1, block_size, n)).reshape(m, n).to(inner)
        w = w * suh.to(inner)[:, None]
        w = (w.to(work).reshape(-1, block_size) @ h).reshape(m, n).to(inner)
        return w * svh.to(inner)


def hf_weight(inner: Tensor, suh: Tensor, svh: Tensor, in_f: int, out_f: int,
              block_size: int = PAD_TO) -> Tensor:
    _qad_require(type(in_f) is type(out_f) is int and 0 < in_f <= len(suh) and 0 < out_f <= len(svh),
                 "invalid logical dimensions")
    return exl3_weight(inner, suh, svh, block_size)[:in_f, :out_f].T.contiguous()


def _qad_same_sign(old: Tensor, new: Tensor) -> bool:
    return torch.equal(old.sign(), new.sign()) and not bool(new[new == 0].signbit().any())


def _qad_normal(x: Tensor) -> bool:
    a = x[x != 0].abs()
    return bool(((a >= FP16_NORMAL_MIN) & (a <= FP16_MAX)).all())


def scale_ratio(old: Tensor, new: Tensor) -> Tensor:
    """Use identity on dead channels. Never evaluate 0 / 0."""
    _qad_finite(old, "old scales")
    _qad_finite(new, "new scales")
    _qad_require(old.shape == new.shape and _qad_same_sign(old, new), "sign or zero mask changed")
    nz = old != 0
    ratio = torch.ones_like(old, dtype=torch.float64)
    ratio[nz] = new[nz].double() / old[nz].double()
    _qad_positive(ratio, old.shape)
    return ratio


def _qad_positive(ratio: Tensor, shape: torch.Size, *, cpu_only: bool = True) -> None:
    _qad_finite(ratio, "ratio", cpu_only=cpu_only)
    _qad_require(ratio.shape == shape and (ratio > 0).all(), "expected one positive ratio per channel")


@dataclass(frozen=True)
class PeakBalanceResult:
    alpha: float
    lo: float | None
    hi: float | None
    bf16_escalation: bool
    clamped_u_count: int = 0
    clamped_v_count: int = 0
    max_rel_clamp_err: float = 0.0


def peak_balance(u: Tensor, v: Tensor) -> PeakBalanceResult:
    """Equalize nonzero peaks within the interval that keeps both vectors normal in F16."""
    _qad_finite(u, "suh")
    _qad_finite(v, "svh")
    a, b = (x[x != 0].double().abs() for x in (u, v))
    if not a.numel() or not b.numel():
        return PeakBalanceResult(1.0, None, None, not (_qad_normal(a) and _qad_normal(b)))
    u_max, v_max = float(a.max()), float(b.max())
    lo = max(FP16_NORMAL_MIN / float(a.min()), v_max / FP16_MAX)
    hi = min(FP16_MAX / u_max, float(b.min()) / FP16_NORMAL_MIN)
    ratio = v_max / u_max
    peak = math.sqrt(ratio) if 0 < ratio < math.inf else math.sqrt(v_max) / math.sqrt(u_max)
    if lo > hi or not math.isfinite(lo) or hi <= 0:
        return PeakBalanceResult(peak if math.isfinite(peak) and peak > 0 else 1.0,
                                 lo if math.isfinite(lo) else None, hi if math.isfinite(hi) else None, True)
    if not math.isfinite(hi):
        hi = sys.float_info.max
    return PeakBalanceResult(min(max(peak, lo), hi), lo, hi, False)


def _qad_balance_and_cast_scales(
    u: Tensor, v: Tensor, *, diagnostic_clamp: bool = False,
) -> tuple[Tensor, Tensor, PeakBalanceResult]:
    """Return normal F16 or a BF16 repack proposal. A clamp cannot authorize publication."""
    plan = peak_balance(u, v)
    originals = tuple(x.double().masked_fill(x == 0, 0.0) for x in (u, v))
    wide = originals[0] * plan.alpha, originals[1] / plan.alpha
    if not plan.bf16_escalation:
        words = tuple(x.half() for x in wide)
        if all(_qad_normal(y) and _qad_same_sign(x, y) for x, y in zip(originals, words)):
            return words[0], words[1], plan
    if diagnostic_clamp:
        clipped = tuple(x.sign() * x.abs().clamp(FP16_NORMAL_MIN, FP16_MAX) for x in wide)
        counts = [int((x != y).sum()) for x, y in zip(wide, clipped)]
        errors = [float(((y[x != 0] - x[x != 0]) / x[x != 0]).abs().max())
                  for x, y in zip(wide, clipped) if (x != 0).any()]
        error = max(errors, default=0.0)
        _qad_require(math.isfinite(error), "non-finite clamp error")
        result = tuple(x.half() for x in clipped)
    else:
        counts, error = [0, 0], 0.0
        result = tuple(x.bfloat16() for x in originals)
    _qad_require(all(y.isfinite().all() and _qad_same_sign(x, y) for x, y in zip(originals, result)),
                 "non-finite or lost scale in repack proposal")
    return result[0], result[1], PeakBalanceResult(plan.alpha, plan.lo, plan.hi, True, *counts, error)


balance_and_cast_scales = _qad_balance_and_cast_scales


def _qad_number(value: object) -> bool:
    return type(value) in (int, float) and abs(value) <= sys.float_info.max and math.isfinite(value)


def _qad_check_plan(plan: PeakBalanceResult) -> None:
    _qad_require(isinstance(plan, PeakBalanceResult) and type(plan.bf16_escalation) is bool, "invalid balance plan")
    _qad_require(not plan.bf16_escalation, "bf16_escalation=True requires a full shard repack")
    _qad_require(_qad_number(plan.alpha) and plan.alpha > 0 and (
        (plan.lo is None and plan.hi is None and plan.alpha == 1) or
        (_qad_number(plan.lo) and _qad_number(plan.hi) and 0 < plan.lo <= plan.alpha <= plan.hi)
    ), "invalid balance interval")
    _qad_require(type(plan.clamped_u_count) is type(plan.clamped_v_count) is int
                 and type(plan.max_rel_clamp_err) in (int, float)
                 and plan.clamped_u_count == plan.clamped_v_count == plan.max_rel_clamp_err == 0,
                 "diagnostic clamp cannot authorize a rewrite")


@torch.no_grad()
def materialize_scales(
    suh: Tensor, svh: Tensor, r_u: Tensor, r_v: Tensor,
) -> tuple[Tensor, Tensor, PeakBalanceResult]:
    """Update the logical prefixes in FP64 and retain the original F16 padding words."""
    active = []
    for orig, ratio in ((suh, r_u), (svh, r_v)):
        _qad_finite(orig, "wire scale")
        _qad_require(orig.dtype == torch.float16, "expected F16 wire scale")
        _qad_require(isinstance(ratio, Tensor), "expected a ratio tensor")
        old = orig[:ratio.numel()].double()
        _qad_positive(ratio, old.shape)
        value = old * ratio.double()
        _qad_require(torch.equal(value.sign(), old.sign()), "ratio caused scale underflow")
        active.append(value)
    u, v, stats = balance_and_cast_scales(*active)
    _qad_check_plan(stats)
    out_u, out_v = suh.clone(), svh.clone()
    out_u[:len(u)], out_v[:len(v)] = u, v
    return out_u, out_v, stats


def scale_gradients(x: Tensor, grad_out: Tensor, weight: Tensor, r_u: Tensor, r_v: Tensor) -> tuple[Tensor, Tensor]:
    """Closed-form ``dL/d rho_u`` and ``dL/d rho_v`` of ``y = r_v * (W (r_u * x))``, the same for every trellis codec.

    ``dL/d rho_v[o] = sum_t G[t, o] y[t, o]`` needs the forward output. ``w = (r_v * G) W`` is the GEMM that the input
    gradient needs anyway, and ``dL/d rho_u[i] = sum_t (r_u * x)[t, i] w[t, i]``."""
    s = x * r_u
    y = F.linear(s, weight) * r_v
    w = (grad_out * r_v) @ weight
    dims = tuple(range(x.dim() - 1))
    return (s * w).sum(dims), (grad_out * y).sum(dims)


class TrellisScaleAdapter(nn.Module):
    """Wrap a Linear or a bias-free callable. Register only two trainable vectors."""

    def __init__(self, base: nn.Linear | Callable[[Tensor], Tensor], in_f: int | None = None,
                 out_f: int | None = None, *, bias: Tensor | None = None, train_input: bool = False):
        super().__init__()
        if isinstance(base, nn.Linear):
            _qad_require(bias is None and in_f in (None, base.in_features) and out_f in (None, base.out_features),
                         "conflicting Linear arguments")
            in_f, out_f, bias = base.in_features, base.out_features, base.bias
            self.register_buffer("weight", base.weight.detach())
            self.project = None
            device = base.weight.device
        else:
            _qad_require(callable(base) and getattr(base, "bias", None) is None, "expected a bias-free callable")
            self.project = base.__call__ if isinstance(base, nn.Module) else base
            device = "cpu"
        _qad_require(type(in_f) is int and type(out_f) is int and min(in_f, out_f) > 0, "invalid dimensions")
        if bias is not None:
            _qad_finite(bias, "bias", cpu_only=False)
            _qad_require(bias.shape == (out_f,), "wrong bias size")
            if self.project is not None:
                device = bias.device
        if isinstance(base, nn.Module):
            base.requires_grad_(False)
        self.register_buffer("bias", None if bias is None else bias.detach())
        # The locked Stage 4 policy trains the output scale only; train_input=True is the opt-in joint fit.
        self.log_r_u = nn.Parameter(torch.zeros(in_f, dtype=torch.float32, device=device), requires_grad=train_input)
        self.log_r_v = nn.Parameter(torch.zeros(out_f, dtype=torch.float32, device=device))

    @property
    def r_u(self) -> Tensor:
        return self.log_r_u.exp()

    @property
    def r_v(self) -> Tensor:
        return self.log_r_v.exp()

    def forward(self, x: Tensor) -> Tensor:
        u, v = self.r_u.to(x), self.r_v.to(x)
        _qad_positive(u, self.log_r_u.shape, cpu_only=False)
        _qad_positive(v, self.log_r_v.shape, cpu_only=False)
        _qad_require(x.shape[-1] == u.numel(), "wrong input size")
        y = F.linear(x * u, self.weight) if self.project is None else self.project(x * u)
        _qad_require(y.shape == (*x.shape[:-1], len(v)), "wrong output size")
        y = y * v
        return y if self.bias is None else y + self.bias

    def materialize_scales(self, suh_f16: Tensor, svh_f16: Tensor) -> tuple[Tensor, Tensor, PeakBalanceResult]:
        return materialize_scales(suh_f16, svh_f16, self.r_u, self.r_v)


def _split_trellis_key(key: str) -> tuple[str, str]:
    if key.endswith(".ext.trellis"):
        return key[:-len(".ext.trellis")], "ext.trellis"
    return key.rpartition(".")[::2]


def resolve_norm_consumers(norm_key: str, keys: Iterable[str], *, layout: str = "ungrouped",
                           expert_count: int = 0, shared_expert: bool = False,
                           shared_gate: bool = False) -> tuple[str, ...]:
    """Resolve one declared physical layout. The model supplies the expert count independently."""
    attn = {"ungrouped": ("q_proj", "k_proj", "v_proj"), "grp4": ("qkv_proj",),
            "qkv5": ("q_proj", "kv_proj")}
    _qad_require(layout in attn and type(expert_count) is int and expert_count >= 0, "invalid layout")
    _qad_require(not shared_gate or shared_expert, "shared gate without shared expert")
    _qad_require(not shared_expert or expert_count, "shared expert without routed experts")
    layer, _, norm = norm_key.removesuffix(".weight").rpartition(".")
    keys = set(keys)
    _qad_require(norm_key.endswith(".weight") and norm_key in keys, "missing norm")
    routers: list[str] = []
    if norm in ("input_layernorm", "operator_norm"):
        _qad_require(not expert_count, "unexpected attention experts")
        branch, names = "self_attn", list(attn[layout])
        excluded = {"o_proj", "out_proj", "q_norm", "k_norm", "q_layernorm", "k_layernorm"}
    else:
        _qad_require(norm in ("ffn_norm", "post_attention_layernorm"), "unsupported norm")
        lfm = norm == "ffn_norm"
        branch = "feed_forward" if lfm else "mlp"
        _qad_require(layout == "ungrouped" or not (lfm or expert_count), "unsupported fused experts")
        pair = ("w1", "w3") if lfm else ("gate_proj", "up_proj")
        inputs = pair if layout == "ungrouped" else ("gate_up_proj",)
        groups = [f"experts.{e}." for e in range(expert_count)] or [""]
        if shared_expert:
            groups.append("shared_expert.")
        names = [group + name for group in groups for name in inputs]
        excluded = {group + ("w2" if lfm else "down_proj") for group in groups}
        if expert_count:
            routers.append("gate")
        if shared_gate:
            routers.append("shared_expert_gate")
    prefix = (layer + "." if layer else "") + branch + "."
    present = {_split_trellis_key(key[len(prefix):])[0] for key in keys if key.startswith(prefix)
               and key.endswith((".suh", ".svh", ".weight", *_QAD_FROZEN))}
    _qad_require(present - excluded == set(names + routers), f"incomplete or mixed consumers of {norm_key}")
    result = []
    for name in names + routers:
        root = prefix + name
        choices = [root + s for s in (".suh", ".weight") if root + s in keys]
        packed = any(root + s in keys for s in (".svh", *_QAD_FROZEN))
        _qad_require(len(choices) == 1 and (name not in routers or choices[0].endswith(".weight"))
                     and (not packed or choices[0].endswith(".suh")), f"ambiguous or missing consumer {root}")
        result.append(choices[0])
    return tuple(result)


def fold_rmsnorm_scales(gamma: Tensor, s: Tensor, consumers: Mapping[str, Tensor],
                        expected: Iterable[str]) -> tuple[Tensor, dict[str, Tensor]]:
    """Fold effective gamma into all logical input columns in FP64, before storage rounding."""
    _qad_finite(gamma, "gamma")
    _qad_positive(s, gamma.shape)
    roster = tuple(expected)
    _qad_require(roster and len(set(roster)) == len(roster) and set(roster) == consumers.keys(),
                 "missing, extra or duplicate sibling")
    experts = {k.split(".experts.")[1].split(".")[0] for k in roster if ".experts." in k}
    s = s.double()
    new_gamma = gamma.double() * s
    _qad_require(new_gamma.isfinite().all() and torch.equal(new_gamma.sign(), gamma.sign()), "invalid folded gamma")
    folded = {}
    for name, x in consumers.items():
        _qad_require(name.endswith((".suh", ".weight")), f"unsupported consumer {name}")
        _qad_finite(x, name, 1 if name.endswith(".suh") else 2)
        _qad_require(x.shape[-1] == len(gamma), f"wrong input width for {name}")
        if name.endswith((".gate.weight", ".shared_expert_gate.weight")):
            rows = len(experts) if name.endswith(".gate.weight") else 1
            _qad_require(x.shape[0] == rows, f"wrong router size for {name}")
        new = x.double() / s
        _qad_require(new.isfinite().all() and torch.equal(new.sign(), x.sign()), "fold overflow or underflow")
        folded[name] = new
    return new_gamma, folded


@dataclass(frozen=True)
class ShardHeader:
    raw: bytes
    tensors: dict[str, dict]
    metadata: dict[str, str]
    spans: tuple[tuple[int, int, str], ...]

    @property
    def prefix(self) -> bytes:
        return struct.pack("<Q", len(self.raw)) + self.raw


def _qad_read_header_fd(fd: int) -> ShardHeader:
    raw = b""

    def _qad_capture(blob: bytes) -> dict:
        nonlocal raw
        _qad_require(blob.startswith(b"{"), "invalid safetensors header")
        raw = blob
        return {}

    _, payload_offset, size = read_descriptor_header(fd, loads=_qad_capture)
    try:
        spans = safetensors_header_spans(raw, data_bytes=size - payload_offset, where="PQX shard")
        tensors = json.loads(raw)
    except (TypeError, json.JSONDecodeError, UnicodeError) as exc:
        raise ValueError("invalid safetensors header") from exc
    metadata = tensors.pop("__metadata__", {})
    return ShardHeader(raw, tensors, metadata, spans)


@contextmanager
def _qad_open_readonly(path: PathLike) -> Iterator[tuple[int, ShardHeader]]:
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | getattr(os, "O_CLOEXEC", 0))
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise ValueError("symlink shard path is not allowed") from exc
        raise
    try:
        # read_descriptor_header checks the file type and size in one fstat.
        yield fd, _qad_read_header_fd(fd)
    finally:
        os.close(fd)


def _qad_read_safetensors_header(path: PathLike) -> ShardHeader:
    """Read the length and the exact header bytes without payload read-ahead."""
    with _qad_open_readonly(path) as (_, header):
        return header


read_safetensors_header = _qad_read_safetensors_header


@dataclass(frozen=True)
class TrellisLeaf:
    """A trellis leaf whose two scales QAD may rewrite. ``codec`` is ``mul1`` (``suh``/``svh``, padded to 128) or
    ``urtq1`` (``su``/``sv``, unpadded). ``scale_gradients`` supports both derivatives on every codec; the default
    Stage 4 policy trains ``rho_v`` (``sv``) only and keeps the stored input scale bits. A joint fit is opt-in."""
    keys: dict[str, str]
    in_pad: int
    out_pad: int
    k_bits: int | float
    suh_dtype: str
    svh_dtype: str
    codec: str = "mul1"

    @property
    def scale_suffixes(self) -> tuple[str, str]:
        return ("su", "sv") if self.codec == "urtq1" else ("suh", "svh")

    @property
    def suh_shape(self) -> tuple[int]:
        return (self.in_pad,)

    @property
    def svh_shape(self) -> tuple[int]:
        return (self.out_pad,)


def _qad_leaves(header: ShardHeader) -> dict[str, TrellisLeaf]:
    entries = header.tensors
    inventory: dict[str, dict[str, str]] = {}
    for key in entries:
        _qad_require(not key.endswith(LEGACY_EXT_TRELLIS_SUFFIX), f"invalid trellis suffix at {key}")
        prefix, suffix = _split_trellis_key(key)
        inventory.setdefault(prefix, {})[suffix] = key
    leaves = {}
    for prefix, names in sorted(inventory.items()):
        if "urtq1" in names:  # Dispatch on the codec marker before any mul1 scale rule.
            header = {s: entries[key] for s, key in names.items()}
            t = header["ext.trellis"]
            k = t["shape"][2] / TILE if t["shape"][2] % TILE else t["shape"][2] // TILE
            check_urtq_tensors(header, k, {"F16": "fp16", "BF16": "bf16"}.get(header["su"]["dtype"], "?"))
            leaves[prefix] = TrellisLeaf(names, *header["su"]["shape"], *header["sv"]["shape"], k,
                                      header["su"]["dtype"], header["sv"]["dtype"], "urtq1")
            continue
        if not names.keys() & {"suh", "svh", "mul1", "ext.trellis"}:
            if "trellis" not in names or len(entries[names["trellis"]]["shape"]) == 2:
                continue
        trellises = names.keys() & {"trellis", "ext.trellis"}
        _qad_require(prefix and not prefix.endswith(".ext") and len(trellises) == 1
                     and names.keys() - trellises - {"bias"} == {"suh", "svh", "mul1"},
                     f"missing or mixed mul1 tensors at {prefix}")
        suffix, = trellises
        t, u, v, marker = (entries[names[k]] for k in (suffix, "suh", "svh", "mul1"))
        _qad_require(t["dtype"] == "I16" and len(t["shape"]) == 3, f"invalid trellis at {prefix}")
        rows, cols, words = t["shape"]
        m, n = rows * TILE, cols * TILE
        k = words // TILE if words % TILE == 0 else words / TILE
        if suffix == "trellis":
            _qad_require(k in STRICT_RATES, f"requires ext.trellis at {prefix}")
            check_pqx_header({s: entries[key] for s, key in names.items()}, k)
        else:
            # Custom rotations and masks can require the extension even at a strict rate.
            _qad_require(marker["dtype"] == "I32" and marker["shape"] == [] and TILE <= words <= 8 * TILE
                         and m > 0 and n > 0 and m % PAD_TO == n % PAD_TO == 0
                         and u["shape"] == [m] and v["shape"] == [n]
                         and u["dtype"] == v["dtype"] in ("F16", "BF16"), f"invalid extended leaf at {prefix}")
            if "bias" in names:
                bias = entries[names["bias"]]
                _qad_require(bias["dtype"] == "F16" and bias["shape"] == [n], f"invalid bias at {prefix}")
        leaves[prefix] = TrellisLeaf(names, m, n, k, u["dtype"], v["dtype"])
    return leaves


def inspect_trellis_header(path: PathLike) -> dict[str, TrellisLeaf]:
    """Return complete physical leaves in a single shard. Do not read marker values."""
    return _qad_leaves(read_safetensors_header(path))


@dataclass(frozen=True)
class RewriteReceipt:
    before_sha256: str
    after_sha256: str
    updated_tensors: dict[str, str]
    frozen_trellis_sha256: dict[str, str]
    per_layer_balance_stats: dict[str, dict]
    bf16_escalated_layers: tuple[str, ...]
    header_sha256: str
    untouched_sha256: dict[str, str]


def _qad_tensor_bytes(x: Tensor) -> bytes:
    _qad_require(sys.byteorder == "little", "PQX requires little-endian storage")
    return x.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()


@contextmanager
def _qad_atomic(path: Path) -> Iterator[BinaryIO]:
    try:
        dir_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0))
    except OSError as exc:
        if exc.errno in (errno.ELOOP, errno.ENOTDIR):
            raise ValueError("symlink destination directory is not allowed") from exc
        raise
    try:
        with suppress(FileNotFoundError):
            st = os.lstat(path.name, dir_fd=dir_fd)
            _qad_require(stat.S_ISREG(st.st_mode), "destination must be a regular file")
        with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False) as tmp:
            scratch = Path(tmp.name)
            try:
                yield tmp
                os.fchmod(tmp.fileno(), 0o644)
                tmp.flush()
                os.fsync(tmp.fileno())
                tmp.close()
                os.replace(scratch.name, path.name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
                os.fsync(dir_fd)
            finally:
                with suppress(FileNotFoundError):
                    os.unlink(scratch.name, dir_fd=dir_fd)
    finally:
        os.close(dir_fd)


def _qad_write(f: BinaryIO, data: bytes) -> None:
    rest = memoryview(data)
    while rest:
        n = f.write(rest)
        _qad_require(n and 0 < n <= len(rest), "short write")
        rest = rest[n:]


def _qad_read_exact(f: BinaryIO, count: int, name: str) -> bytes:
    chunks = []
    while count:
        chunk = f.read(count)
        _qad_require(chunk, f"short read at {name}")
        chunks.append(chunk)
        count -= len(chunk)
    return b"".join(chunks)


def _qad_check_scale(name: str, data: bytes, update: bytes, count: int, dtype: torch.dtype = torch.float16) -> None:
    old = torch.frombuffer(bytearray(data), dtype=dtype)
    _qad_finite(old.float(), name)
    size = count * old.element_size()
    _qad_require(data[size:] == update[size:], f"padding changed at {name}")
    new = torch.frombuffer(bytearray(update[:size]), dtype=dtype)
    _qad_require(_qad_same_sign(old[:count].float(), new.float()) and _qad_normal_for(new),
                 f"sign, zero mask or normal range changed at {name}")


def _qad_normal_for(x: Tensor) -> bool:
    """FP16 keeps the FP16 normal range; BF16 keeps a finite, normal BF16 value on every live entry."""
    if x.dtype == torch.float16:
        return _qad_normal(x)
    live = x.float()[x != 0].abs()
    return bool(torch.isfinite(live).all() and (live >= torch.finfo(torch.bfloat16).tiny).all())


@torch.no_grad()
def materialize_output_scales(sv: Tensor, r_v: Tensor) -> Tensor:
    """The default ``sv``-only Stage 4 update: ``sv * r_v`` in FP64, cast once to the stored dtype.

    The input scale keeps its stored bits, so no rebalancing is possible: an output scale that leaves the stored
    dtype's normal range, changes sign or loses a live value needs a full repack and rescore instead."""
    _qad_require(sv.dtype in (torch.float16, torch.bfloat16), "expected an F16 or BF16 output scale")
    _qad_positive(r_v, sv[:r_v.numel()].shape)
    value = sv[:r_v.numel()].double() * r_v.double()
    out = sv.clone()
    out[:r_v.numel()] = value.to(sv.dtype)
    _qad_require(_qad_same_sign(sv[:r_v.numel()].float(), out[:r_v.numel()].float())
                 and _qad_normal_for(out[:r_v.numel()]),
                 "the output-only update needs rebalancing; require a full repack and rescore")
    return out


def _qad_stream(f: BinaryIO, header: ShardHeader, dst: BinaryIO | None = None,
                replacements: Mapping[str, bytes] | None = None,
                active: Mapping[str, int] | None = None,
                dtypes: Mapping[str, torch.dtype] | None = None) -> tuple[str, dict[str, str]]:
    """Hash the source while copying. Read back the staged file when dst is absent."""
    prefix = header.prefix
    payload_offset = len(prefix)
    if dst is None:
        f.seek(0)
        _qad_require(_qad_read_exact(f, payload_offset, "header") == prefix, "header changed")
    else:
        _qad_write(dst, prefix)
    f.seek(payload_offset)
    whole = IncrementalSha256()
    whole.update(prefix)
    hashes = {}
    for start, end, name in header.spans:
        digest = IncrementalSha256()
        left = end - start
        update = replacements.get(name) if replacements else None
        while left:
            count = left if update is not None else min(left, 1 << 20)
            data = _qad_read_exact(f, count, name)
            digest.update(data)
            whole.update(data)
            if marker := next((m for m in _MARKERS if name.endswith(m)), None):
                _qad_require(data == _MARKERS[marker], f"wrong {marker[1:]} marker at {name}")
            if active and name in active:
                _qad_check_scale(name, data, update, active[name], (dtypes or {}).get(name, torch.float16))
            if dst is not None:
                _qad_write(dst, data if update is None else update)
            left -= count
        hashes[name] = digest.hexdigest()
    _qad_require(not f.read(1), "shard grew during read")
    return whole.hexdigest(), hashes


def rewrite_trellis_scales_safetensors(
    src_path: PathLike, dst_path: PathLike, updates: Mapping[str, Tensor], *,
    balances: Mapping[str, PeakBalanceResult] | None = None,
    logical_shapes: Mapping[str, tuple[int, int]] | None = None,
    norm_keys: Iterable[str] = (),
    joint: bool | None = None,
) -> RewriteReceipt:
    """Stage one shard with independent logical dimensions per leaf.

    The default is the locked ``sv``-only policy: only output scales change, and the input scale streams verbatim
    as a frozen span. A joint update is opt-in: ``joint=True``, or balance plans for every leaf (the explicit legacy
    request), also rewrites the input scale. F16 and BF16 scale leaves keep their dtype, sign, zero mask and normal
    range."""
    balances, logical_shapes = balances or {}, logical_shapes or {}
    joint = bool(balances) if joint is None else joint
    _qad_require(updates and type(joint) is bool, "missing updates or logical shapes")
    _qad_require(not joint or balances.keys() == logical_shapes.keys(), "a joint update needs a balance plan per leaf")
    _qad_require(joint or not balances, "an sv-only update has no balance plan")
    with _qad_open_readonly(src_path) as (fd, header):
        leaves = _qad_leaves(header)
        active: dict[str, int] = {}
        dtypes: dict[str, torch.dtype] = {}
        for name, dims in logical_shapes.items():
            if joint:
                _qad_check_plan(balances[name])
            _qad_require(name in leaves, f"unknown leaf at {name}")
            leaf = leaves[name]
            _qad_require(leaf.suh_dtype == leaf.svh_dtype in _QAD_FLOATS, f"unsupported scale dtype at {name}")
            _qad_require(isinstance(dims, (tuple, list)) and len(dims) == 2, f"invalid shape at {name}")
            slack = 1 if leaf.codec == "urtq1" else PAD_TO  # URTQ1 has no padding.
            for suffix, count, pad in zip(leaf.scale_suffixes, dims, (leaf.in_pad, leaf.out_pad)):
                _qad_require(type(count) is int and pad - slack < count <= pad, f"bad logical size at {name}")
                if joint or suffix == leaf.scale_suffixes[1]:
                    active[leaf.keys[suffix]] = count
                    dtypes[leaf.keys[suffix]] = _QAD_FLOATS[leaf.suh_dtype]
        norms = tuple(norm_keys)
        _qad_require(all(type(k) is str and k.lower().endswith("norm.weight") for k in norms), "unexpected norm key")
        _qad_require(updates.keys() == active.keys() | set(norms) and updates.keys() <= header.tensors.keys(),
                     "unknown tensor, missing sibling or undeclared update")
        replacements = {}
        for key, value in updates.items():
            info = header.tensors[key]
            _qad_finite(value, key)
            _qad_require(value.dtype == _QAD_FLOATS.get(info["dtype"]) and list(value.shape) == info["shape"],
                         f"dtype or shape mismatch at {key}")
            raw = _qad_tensor_bytes(value)
            start, end = info["data_offsets"]
            _qad_require(len(raw) == end - start, f"length mismatch at {key}")
            replacements[key] = raw
        with os.fdopen(fd, "rb", closefd=False) as src, _qad_atomic(Path(dst_path)) as dst:
            before, old = _qad_stream(src, header, dst, replacements, active, dtypes)
            dst.flush()
            after, observed = _qad_stream(dst, header)
            changed = {k: bytes_sha256hex(data) for k, data in replacements.items()}
            _qad_require(observed == old | changed, "updated or frozen tensor digest differs")
            changed = {k: h for k, h in changed.items() if old[k] != h}
            receipt = RewriteReceipt(
                before, after, changed, {k: h for k, h in old.items() if k.endswith(_QAD_FROZEN) or (
                    not joint and any(k == leaves[n].keys[leaves[n].scale_suffixes[0]] for n in logical_shapes))},
                {k: asdict(p) for k, p in balances.items()}, (), bytes_sha256hex(header.raw),
                {k: h for k, h in old.items() if k not in changed},
            )
            json.dumps(asdict(receipt), allow_nan=False)
    return receipt


def _regular_destination(dst):
    _qad_require(not os.path.lexists(dst) or stat.S_ISREG(os.lstat(dst).st_mode), "destination must be a regular file")


def _preflight_fits(stack, paths, require_sha256sums):
    """Lock each output directory once. Pin the source digests before any worker starts."""
    _qad_require(type(require_sha256sums) is bool, "invalid require_sha256sums")
    physical, parents, expected, refresh, manifests = {}, {}, {}, set(), {}
    paired = len(paths) > 1
    for parent in sorted({dst.parent for _, dst in paths}):
        sums = parent / "SHA256SUMS"
        if not paired and not require_sha256sums and not os.path.lexists(sums):
            continue
        try:
            fd = os.open(parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        except NotADirectoryError as exc:
            if parent.is_symlink():
                raise OSError(errno.ELOOP, "symlink destination directory", parent) from exc
            raise
        stack.callback(os.close, fd)
        info = os.fstat(fd)
        parents[parent] = physical.setdefault((info.st_dev, info.st_ino), (parent, fd))[0]
    directories = []
    for key in sorted(physical):
        parent, fd = physical[key]
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        directories.append(fd)
        if not paired or require_sha256sums or os.path.lexists(parent / "SHA256SUMS"):
            refresh.add(parent)

    def listed(path):
        sums = path.parent / "SHA256SUMS"
        if sums not in manifests:
            _qad_require(os.path.lexists(sums), f"missing SHA256SUMS at {sums}")
            manifests[sums] = read_checkpoint_sums(sums)
        _qad_require(path.name in manifests[sums], f"missing SHA256SUMS entry for {path}")
        return manifests[sums][path.name].lower()

    for src, dst in paths:
        _qad_require(dst.name != "SHA256SUMS", "destination overlaps SHA256SUMS")
        _regular_destination(dst)
        if require_sha256sums or os.path.lexists(src.parent / "SHA256SUMS"):
            expected[src] = listed(src)
        if parents.get(dst.parent) in refresh:
            listed(parents[dst.parent] / dst.name)
    pinned = {parent: manifests[parent / "SHA256SUMS"] for parent in refresh}
    return directories, expected, pinned, [parents.get(dst.parent, dst.parent) / dst.name for _, dst in paths]


def _check_source_digest(src, receipt, expected):
    _qad_require(src not in expected or receipt.before_sha256 == expected[src], f"SHA256SUMS mismatch for {src}")


def fit_output_scales(src_path: PathLike, dst_path: PathLike, ratios: Mapping[str, Tensor],
                      logical_shapes: Mapping[str, tuple[int, int]], *, require_sha256sums: bool = False) -> RewriteReceipt:
    """Verify the source and the reloaded output before publishing a release shard and its checksum."""
    src, dst = Path(src_path), Path(dst_path)
    with ExitStack() as stack, ExitStack() as cleanup:
        directories, expected, refresh, _ = _preflight_fits(stack, [(src, dst)], require_sha256sums)
        staged = dst.with_name(f".{uuid4().hex}.staged")
        cleanup.callback(staged.unlink, missing_ok=True)
        receipt = _rewrite_output_scales(src, staged, ratios, logical_shapes)
        _check_source_digest(src, receipt, expected)
        _qad_require(file_sha256hex(staged) == receipt.after_sha256, "the receipt differs from the staged file")
        if refresh:
            sums = dst.parent / "SHA256SUMS"
            pending = staged.with_suffix(".sums")
            cleanup.callback(pending.unlink, missing_ok=True)
            refresh_checkpoint_sums(sums, pending, {dst.name: receipt.after_sha256}, expected=refresh[dst.parent])
            _publish_together({staged: dst, pending: sums}, directories)
        else:
            _regular_destination(dst)
            os.replace(staged, dst)
            fsync_dir(dst.parent)
        cleanup.pop_all()
        return receipt


def _rewrite_output_scales(src_path, dst_path, ratios, logical_shapes):
    """Apply output ratios and check every updated and frozen tensor against its expected bytes."""
    from safetensors.torch import load_file

    source = load_file(str(src_path))
    leaves = inspect_trellis_header(src_path)
    updates = {}
    for name, r_v in ratios.items():
        leaf = leaves[name]
        key = leaf.keys[leaf.scale_suffixes[1]]
        updates[key] = materialize_output_scales(source[key], r_v)
    receipt = rewrite_trellis_scales_safetensors(src_path, dst_path, updates, logical_shapes=logical_shapes)
    written = load_file(str(dst_path))
    _qad_require(written.keys() == source.keys(), "the rewrite changed the tensor inventory")
    for key, tensor in written.items():
        expected = updates.get(key, source[key])
        _qad_require(_qad_tensor_bytes(tensor) == _qad_tensor_bytes(expected), f"reloaded bytes differ at {key}")
    return receipt


def _fit_arm(task: tuple) -> tuple[str, Path, RewriteReceipt | Exception]:
    """``(name, staged file, receipt)``. A refusal comes back as the last item, so it never ends a map while the other arm writes."""
    name, staged, (source, _, ratios, shapes), pending = task
    try:
        with pending.open("rb") as lease:
            fcntl.flock(lease, fcntl.LOCK_SH)
            _qad_require(os.path.samestat(os.fstat(lease.fileno()), pending.stat()), "arm submission closed")
            return name, staged, fit_output_scales(source, staged, ratios, shapes)
    except Exception as error:
        return name, staged, error


def _publish_together(files: Mapping[Path, Path], directories: list[int]) -> None:
    """Rename each staged file to its destination. If one rename fails, put back the files that the others replaced."""
    for dst in files.values():
        _regular_destination(dst)
    kept, done = {staged: dst.with_name(f".{uuid4().hex}.old") for staged, dst in files.items()}, []
    try:
        for staged, dst in files.items():
            with suppress(FileNotFoundError):
                os.link(dst, kept[staged])
        for staged, dst in files.items():
            done.append(staged)
            os.replace(staged, dst)
        for fd in directories:
            os.fsync(fd)
        done.clear()
    except BaseException:
        while done:
            staged = done[-1]
            if not staged.exists():
                if kept[staged].exists():
                    os.replace(kept[staged], files[staged])
                else:
                    files[staged].unlink(missing_ok=True)
            done.pop()
        raise
    finally:
        # Never delete the last recovery link after a failed restore.
        for staged, old in kept.items():
            if staged not in done:
                with suppress(OSError):
                    old.unlink(missing_ok=True)


def fit_selected_and_uniform_arms(arms: Mapping[str, tuple], *, ordered_map=map,
                                  require_sha256sums: bool = False) -> dict[str, RewriteReceipt]:
    """Fit the selected arm and its matched-byte uniform control the same way; standing needs both receipts.

    Each arm stages a regular file. One writer holds both directories and commits the two verified hashes with
    one rename of .<selected>.pair.json. Readers must check both files against the same receipt."""
    _qad_require(arms.keys() == {"selected", "control"}, "fit both the selected arm and the uniform control")
    _qad_require(all(len(arm) == 4 for arm in arms.values()), "an arm is (source, destination, ratios, logical shapes)")
    selected, control = ({Path(p).resolve() for p in arms[name][:2]} for name in ("selected", "control"))
    written = {Path(arm[1]).resolve() for arm in arms.values()}
    _qad_require(not written & selected & control, "one arm writes a file of the other arm")
    paths = [(Path(src), Path(dst)) for src, dst, *_ in arms.values()]
    selected_path = Path(arms["selected"][1])
    receipt_path = selected_path.with_name(f".{selected_path.name}.pair.json")
    _qad_require(receipt_path.resolve() not in selected | control, "pair receipt overlaps an arm")
    pending = receipt_path.with_name(f".{uuid4().hex}.pending")
    with ExitStack() as stack:
        directories, expected, refresh, destinations = _preflight_fits(stack, paths, require_sha256sums)
        stages = {parent: Path(stack.enter_context(TemporaryDirectory(dir=parent, prefix=".", suffix=".stage",
                                                                      ignore_cleanup_errors=True)))
                  for parent in {dst.parent for dst in destinations}}
        files = {stages[dst.parent] / dst.name: dst for dst in destinations}
        _qad_require(len(files) == len(paths), "one arm writes a file of the other arm")
        tasks = tuple((name, staged, arm, pending) for (name, arm), staged in zip(arms.items(), files, strict=True))
        with pending.open("xb") as lease:
            committed = False
            try:
                results = list(ordered_map(_fit_arm, list(tasks)))
                _qad_require([r[:2] for r in results] == [t[:2] for t in tasks], "the map lost, repeated or moved an arm")
                receipts = {name: receipt for name, _, receipt in results}
                for error in receipts.values():
                    if isinstance(error, Exception):
                        raise error
                changed = {parent: {} for parent in refresh}
                for name, staged, receipt in results:
                    _check_source_digest(Path(arms[name][0]), receipt, expected)
                    _qad_require(file_sha256hex(staged) == receipt.after_sha256, f"the receipt of the {name} arm differs from its file")
                    dst = files[staged]
                    if dst.parent in changed:
                        changed[dst.parent][dst.name] = receipt.after_sha256
                sums_files = {}
                for parent in sorted(changed):
                    sums, target = parent / "SHA256SUMS", stages[parent] / "SHA256SUMS"
                    refresh_checkpoint_sums(sums, target, changed[parent], expected=refresh[parent])
                    sums_files[target] = sums
                pair = {name: dict(path=os.path.relpath(arm[1], receipt_path.parent), sha256=receipts[name].after_sha256)
                        for name, arm in arms.items()}
                lease.write(DIRECT_ASCII_SPACED_LAX.encoded(pair))
                lease.flush()
                os.fsync(lease.fileno())
                _publish_together({**files, **sums_files, pending: receipt_path}, directories)
                committed = True
            finally:
                # Stop queued work, then drain every writer accepted before a partial submission failed.
                if not committed:
                    pending.unlink(missing_ok=True)
                    fcntl.flock(lease, fcntl.LOCK_EX)
    return receipts
