"""ATGQ1 wire grammar for PQX 1.0: rates, names, exact bytes, the cubic codeword book and the reference render.

ATGQ1 stores ``W[K, N] = diag(su) C diag(sv)`` with no rotation. ``C`` is the FP16 cubic codeword of each 16-bit
trellis state. The leaf is ``L.ext.trellis`` I16 ``[K/16, N/16, T]``, ``L.atgq1`` I32 ``0x31475441`` (ASCII ``ATG1``),
``L.su`` ``[K]`` and ``L.sv`` ``[N]`` in F16 or BF16, and an optional ``L.bias``. ``K`` and ``N`` must be multiples of
16 on every physical shard. ATGQ1 has no padding mode.
"""
from functools import cache

from .digests import bytes_sha256hex
from .exl3_rates import HALF_MASK, TILE, ResolvedRate
from .exl3_spec import LinearBytes

QUANT_FORMAT, CODEBOOK, FAMILY = "atgq1", "atgq1_cubic", "ATGQ1"
MARKER, MARKER_BYTES = 0x31475441, 4
RATES = (2, 2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6, 6.5, 7, 8)
HASH_MULTIPLIER = 0x83DCD12D
#: SHA-256 of the 1,021 FP16 codewords (z = 0..1020) as little-endian U16, frozen by the v1 ABI.
BOOK_SHA256 = "d0d291f668ab6bcbb2cabbccd99f262229078c37f5248d646d843372b3b6d01a"
ACTIVATION_CONTRACT = "fp16_unquantized"
SCALE_WIRE_DTYPES = {"fp16": "F16", "bf16": "BF16"}
UNALIGNED_SHARD = "atgq1_unaligned_shard"


def _require(ok, where):
    if not ok:
        raise ValueError(f"invalid ATGQ1 {where}")


class AtgqUnalignedShard(ValueError):
    """A physical shard with a dimension that is not a positive multiple of 16. The cell is not eligible."""
    reason = UNALIGNED_SHARD


def atgq_rate(rate) -> ResolvedRate:
    """The exact rate: integer rates are ``int``, half rates ``float``, and only the 12 frozen rates exist."""
    _require(type(rate) in (int, float) and rate in RATES and (type(rate) is int) == (rate == int(rate)), f"rate {rate!r}")
    return ResolvedRate(int(rate), HALF_MASK if type(rate) is float else 0)


def k2_of(rate) -> int:
    return atgq_rate(rate).words // 8


def format_atgq_name(rate) -> str:
    r = atgq_rate(rate)
    return f"{FAMILY}_KA{r.ka}_M{r.mask:04X}"


_NAMES = {format_atgq_name(k): k for k in RATES}


def is_atgq_format_name(fmt) -> bool:
    return isinstance(fmt, str) and fmt.startswith(FAMILY + "_")


def parse_atgq_format_name(fmt):
    _require(isinstance(fmt, str) and fmt in _NAMES, f"format {fmt!r}")
    return _NAMES[fmt]


def require_aligned(in_features, out_features, where=""):
    if not all(type(d) is int and d > 0 and d % TILE == 0 for d in (in_features, out_features)):
        raise AtgqUnalignedShard(f"{UNALIGNED_SHARD}: {where} K={in_features} N={out_features}")


def atgq_linear_bytes(in_features, out_features, rate, *, has_bias=False) -> LinearBytes:
    """Wire ``K*N*k2/16 + 2*(K+N) + 4`` and resident ``K*N*k2/16 + 2*(K+N)`` bytes of one physical shard."""
    require_aligned(in_features, out_features)
    _require(type(has_bias) is bool, "has_bias")
    shape = (in_features // TILE, out_features // TILE, atgq_rate(rate).words)
    trellis, bias = 2 * shape[0] * shape[1] * shape[2], 2 * out_features if has_bias else 0
    resident = trellis + 2 * (in_features + out_features) + bias
    return LinearBytes(in_features, out_features, shape, trellis, 2 * in_features, 2 * out_features, bias, resident,
                       resident + MARKER_BYTES, MARKER_BYTES)


def check_atgq_tensors(header, rate, scale_dtype, shape=None):
    """The exact tensor set of one leaf from ``{suffix: {dtype, shape}}``. ``shape`` is the Linear ``[N, K]``."""
    names = set(header)
    _require({"ext.trellis", "atgq1", "su", "sv"} <= names <= {"ext.trellis", "atgq1", "su", "sv", "bias"},
             f"tensor inventory {sorted(names)}")
    su, sv = header["su"], header["sv"]
    _require(scale_dtype in SCALE_WIRE_DTYPES and su["dtype"] == sv["dtype"] == SCALE_WIRE_DTYPES[scale_dtype]
             and len(su["shape"]) == len(sv["shape"]) == 1, "scale header")
    k, n = su["shape"][0], sv["shape"][0]
    _require(shape is None or list(shape) == [n, k], "logical shape")
    layout = atgq_linear_bytes(k, n, rate)
    _require(header["ext.trellis"]["dtype"] == "I16" and list(header["ext.trellis"]["shape"]) == list(layout.trellis_shape),
             "trellis header")
    _require(header["atgq1"]["dtype"] == "I32" and list(header["atgq1"]["shape"]) == [], "marker header")
    _require("bias" not in header or header["bias"]["dtype"] in ("F16", "BF16", "F32")
             and list(header["bias"]["shape"]) == [n], "bias header")
    return layout


def moe_plan_table_bytes(local_experts, roles, global_experts) -> int:
    """``Atgq1MoePlan`` device tables of one layer and rank: ``48*E*R + 4*E`` plus the ``8*E_global`` map."""
    _require(all(type(n) is int and n >= 0 for n in (local_experts, roles, global_experts))
             and roles in (2, 3) and local_experts <= global_experts, "MoE plan table")
    return 48 * local_experts * roles + 4 * local_experts + 8 * global_experts


def required_tokens(scale_dtype) -> frozenset[str]:
    _require(scale_dtype in SCALE_WIRE_DTYPES, f"scale_dtype {scale_dtype!r}")
    return frozenset({"atgq1", "custom_rotation"} | ({"bf16_scales"} if scale_dtype == "bf16" else set()))


def leaf_descriptor(rate, scale_dtype="fp16") -> dict:
    atgq_rate(rate)
    required_tokens(scale_dtype)
    return dict(quant_format=QUANT_FORMAT, codebook=CODEBOOK, bits_per_weight=rate,
                rotation=dict(kind="none", block_size=0, sides="none", scale_dtype=scale_dtype))


@cache
def codeword_table():
    """The 1,021 FP16 codewords, ``z = 0..1020``, checked against ``BOOK_SHA256``.

    Each line rounds once from an exact FP64 value: FP16 products are exact in FP64 and every sum here fits.
    NumPy casts FP64 to FP16 directly with round-to-nearest-even, so no double rounding occurs."""
    import numpy as np

    a, b = np.array([0x16EE, 0xC131], dtype="<u2").view("<f2").astype(np.float64)
    t = ((1024 + np.arange(1021, dtype=np.float64)) * a + b).astype("<f2").astype(np.float64)
    table = (t * (1 + t * t).astype("<f2").astype(np.float64)).astype("<f2")
    if bytes_sha256hex(table.tobytes()) != BOOK_SHA256:
        raise ArithmeticError("ATGQ1 codeword table differs from the frozen SHA-256 pin")
    return table


def codeword_values(states):
    """FP16 codewords of integer 16-bit states, on the device of ``states``."""
    import torch

    h = (states.to(torch.int64) & 0xFFFF) * HASH_MULTIPLIER & 0xFFFFFFFF
    z = (h & 255) + (h >> 8 & 255) + (h >> 16 & 255) + (h >> 24)
    return torch.from_numpy(codeword_table()).to(states.device)[z]


@cache
def ring_slots():
    """Ring position ``p(r, c)`` of tile row (input) ``r`` and column (output) ``c``."""
    import torch

    r, c = torch.meshgrid(torch.arange(TILE), torch.arange(TILE), indexing="ij")
    return 32 * (c % 8) + 8 * ((r % 8) // 2) + 4 * (c // 8) + 2 * (r // 8) + r % 2


def atgq_windows(trellis, rate):
    """The 256 states of each tile in ring order, ``int64 [K/16, N/16, 256]``.

    U32 words pair adjacent I16 values with the first in the low half and are read from bit 31. The state at slot
    ``p`` is the 16-bit window that ends at bit ``((p + 1) * k2) // 2`` of the circular stream."""
    import torch

    words_per_tile = atgq_rate(rate).words
    _require(isinstance(trellis, torch.Tensor) and trellis.dtype == torch.int16 and trellis.ndim == 3
             and trellis.shape[2] == words_per_tile and trellis.numel() > 0, "trellis tensor")
    k2 = words_per_tile // 8
    words = trellis.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    end = torch.arange(1, 257, device=trellis.device) * k2 // 2
    # A window takes at most 16 bits from the previous word, so the pair needs 48 bits.
    pairs = (torch.roll(words, 1, -1) & 0xFFFF) << 32 | words
    return pairs[..., (end - 1) // 32] >> ((-end) % 32) & 0xFFFF


def atgq_decode(trellis, rate):
    """The unscaled FP16 matrix ``C`` in wire layout ``[K, N]``."""
    m, n, _ = trellis.shape
    values = codeword_values(atgq_windows(trellis, rate))[..., ring_slots().to(trellis.device)]
    return values.permute(0, 2, 1, 3).reshape(TILE * m, TILE * n)


def render_atgq1(trellis, su, sv, rate, *, dtype=None):
    """``W_hat`` in Linear layout ``[N, K]``: ``RN32(RN32(C * su) * sv)`` per weight, then cast to ``dtype``."""
    import torch

    c = atgq_decode(trellis, rate)
    _require(su.shape == (c.shape[0],) and sv.shape == (c.shape[1],) and su.dtype == sv.dtype
             and su.dtype in (torch.float16, torch.bfloat16), "scale tensors")
    w = (c.float() * su.float()[:, None] * sv.float()).t()
    return w if dtype is None else w.to(dtype)

