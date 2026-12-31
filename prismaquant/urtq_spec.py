"""URTQ1 wire grammar for PQX 1.0 and 1.1: rates, names, exact bytes, the cubic codeword book and the reference render.

URTQ1 stores ``W[K, N] = diag(su) C diag(sv)`` with no rotation. ``C`` is the FP16 cubic codeword of each 16-bit
trellis state. The leaf is ``L.ext.trellis`` I16 ``[K/16, N/16, T]``, ``L.urtq1`` I32 ``0x31515455`` (opaque v1 marker),
``L.su`` ``[K]`` and ``L.sv`` ``[N]`` in F16 or BF16, and an optional ``L.bias``. ``K`` and ``N`` must be multiples of
16 on every physical shard. URTQ1 has no padding mode.
"""
from functools import cache
import math
import re

from .digests import bytes_sha256hex
from .urtq_names import MXL1_TOKEN, is_mxl1_format_name, parse_mxl1_format_name
from .urtq_names import (FAMILY, RATES, RATES_V11, QUARTER_RATES, URTQ1_QUARTER_RATES_TOKEN, urtq_rate, format_urtq_name,
                         is_urtq_format_name, is_v11_quarter_rate, k2_of, k4_of, parse_urtq_format_name)
from .pqx_rates import TILE, LinearBytes, ResolvedRate, parse_exl3_format_name
from .pqx_spec import EMBED_GROUP_DIM, EMBEDDING_LOOKUP_OWNERS, MUL1_RING_FORMAT, embedding_scopes, ring_embedding_shapes

QUANT_FORMAT, CODEBOOK, NONE_CODEBOOK = "urtq1", "urtq1_cubic", "none"
URTQ1_MARKER, MARKER_BYTES = 0x31515455, 4
HASH_MULTIPLIER = 0x83DCD12D
#: SHA-256 of the 1,021 FP16 codewords (z = 0..1020) as little-endian U16, frozen by the v1 ABI.
BOOK_SHA256 = "d0d291f668ab6bcbb2cabbccd99f262229078c37f5248d646d843372b3b6d01a"
ACTIVATION_CONTRACT = "fp16_unquantized"
SCALE_WIRE_DTYPES = {"fp16": "F16", "bf16": "BF16"}
UNALIGNED_SHARD = "urtq1_unaligned_shard"
#: Row-collapse limits, calibrated on Qwen3-4B and Qwen4 at 2.5 to 6 bits: the error of the matrix, the error of its worst
#: live output row, and the matrix error above which the row limit counts. All are relative Frobenius norms.
COLLAPSE_REL_FROB, COLLAPSE_ROW_REL_FROB, COLLAPSE_ROW_MIN_REL_FROB = 0.50, 2.0, 0.35


def _check_urtq(ok, where):
    if not ok:
        raise ValueError(f"invalid URTQ1 {where}")


class UrtqUnalignedShard(ValueError):
    """A physical shard with a dimension that is not a positive multiple of 16. The cell is not eligible."""
    reason = UNALIGNED_SHARD


def require_aligned(in_features, out_features, where=""):
    if not all(type(d) is int and d > 0 and d % TILE == 0 for d in (in_features, out_features)):
        raise UrtqUnalignedShard(f"{UNALIGNED_SHARD}: {where} K={in_features} N={out_features}")


def urtq_linear_bytes(in_features, out_features, rate, *, has_bias=False, bias_itemsize=2, allow_v11=False) -> LinearBytes:
    """A physical shard holds K*N*k4/32 trellis bytes, scales and optional bias. Only the wire has a marker."""
    require_aligned(in_features, out_features)
    _check_urtq(type(has_bias) is bool, "has_bias")
    _check_urtq(type(bias_itemsize) is int and bias_itemsize in (2, 4), "bias_itemsize")
    shape = (in_features // TILE, out_features // TILE, urtq_rate(rate, allow_v11=allow_v11).words)
    trellis, bias = 2 * math.prod(shape), bias_itemsize * out_features if has_bias else 0
    if allow_v11:
        _check_urtq(max(in_features, out_features, trellis // 4) < 2**31, "plan dimensions or word count exceed int32")
    resident = trellis + 2 * (in_features + out_features) + bias
    return LinearBytes(in_features, out_features, shape, trellis, 2 * in_features, 2 * out_features, bias, resident,
                       resident + MARKER_BYTES, MARKER_BYTES)


def collapse_reasons(rel, worst, rate, *, leak=False) -> tuple[str, ...]:
    """The limits that the matrix error ``rel`` and the worst row error ``worst`` of one render exceed. ``leak``: a zero row has an error.

    The limits hold for 2 bits and more. Below 2 bits the best possible error of a Gaussian source, ``2^-rate``, already
    reaches them, so its square is subtracted there before the comparison."""
    excess = math.sqrt(max(0.0, rel * rel - 4.0 ** -rate)) if rate < 2 else rel
    return tuple(name for name, hit in (("dead_row_leak", leak), ("rel_frob", excess > COLLAPSE_REL_FROB), (
        "max_row_rel_frob", worst > COLLAPSE_ROW_REL_FROB and excess > COLLAPSE_ROW_MIN_REL_FROB)) if hit)


def check_urtq_tensors(header, rate, scale_dtype, shape=None, *, allow_v11=False):
    """The exact tensor set of one leaf from ``{suffix: {dtype, shape}}``. ``shape`` is the Linear ``[N, K]``."""
    names = set(header)
    _check_urtq(all(all(type(d) is int for d in plane["shape"]) for plane in header.values()), "tensor dimensions")
    _check_urtq({"ext.trellis", "urtq1", "su", "sv"} <= names <= {"ext.trellis", "urtq1", "su", "sv", "bias"},
             f"tensor inventory {sorted(names)}")
    su, sv = header["su"], header["sv"]
    _check_urtq(scale_dtype in SCALE_WIRE_DTYPES and su["dtype"] == sv["dtype"] == SCALE_WIRE_DTYPES[scale_dtype]
             and len(su["shape"]) == len(sv["shape"]) == 1, "scale header")
    k, n = su["shape"][0], sv["shape"][0]
    _check_urtq(shape is None or list(shape) == [n, k], "logical shape")
    layout = urtq_linear_bytes(k, n, rate, allow_v11=allow_v11, has_bias="bias" in header,
                               bias_itemsize=4 if header.get("bias", {}).get("dtype") == "F32" else 2)
    _check_urtq(header["ext.trellis"]["dtype"] == "I16" and list(header["ext.trellis"]["shape"]) == list(layout.trellis_shape),
             "trellis header")
    _check_urtq(header["urtq1"]["dtype"] == "I32" and list(header["urtq1"]["shape"]) == [], "marker header")
    _check_urtq("bias" not in header or header["bias"]["dtype"] in ("F16", "BF16", "F32")
             and list(header["bias"]["shape"]) == [n], "bias header")
    return layout


def moe_plan_table_bytes(local_experts, roles, global_experts) -> int:
    """``Urtq1MoePlan`` device tables of one layer and rank: ``48*E*R + 4*E`` plus the ``8*E_global`` map."""
    _check_urtq(all(type(n) is int and n >= 0 for n in (local_experts, roles, global_experts))
             and roles in (2, 3) and local_experts <= global_experts, "MoE plan table")
    return 48 * local_experts * roles + 4 * local_experts + 8 * global_experts if local_experts else 0


def quantized_format_q256(fmt, *, allow_v11=False) -> int | None:
    """Bit-rate in ``q256`` units for a quantized leaf format, or ``None`` for ``BF16`` / unrecognized formats."""
    if not isinstance(fmt, str) or fmt == "BF16":
        return None
    if is_mxl1_format_name(fmt):
        return int(256 * parse_mxl1_format_name(fmt))
    if is_urtq_format_name(fmt):
        return TILE * urtq_rate(parse_urtq_format_name(fmt, allow_v11=allow_v11), allow_v11=allow_v11).words
    if fmt in ("FP8_E4M3", "FP8_E4M3_BLOCK"):
        return 8 * 256
    if fmt.startswith("EXL3_EXT_"):
        match = re.fullmatch(r"EXL3_EXT_KA([1-8])_M([0-9A-F]{4})", fmt)
        _check_urtq(bool(match), f"extended EXL3 format {fmt!r}")
        return TILE * ResolvedRate(int(match[1]), int(match[2], 16)).words
    if fmt.startswith("EXL3_"):
        return int(round(parse_exl3_format_name(fmt, allow_extended=True) * 256))
    return None


def required_tokens(scale_dtype, *, rate=None, allow_v11=False) -> frozenset[str]:
    _check_urtq(scale_dtype in SCALE_WIRE_DTYPES, f"scale_dtype {scale_dtype!r}")
    tokens = {"urtq1", "custom_rotation"}
    if rate is not None:
        urtq_rate(rate, allow_v11=allow_v11)
        if is_v11_quarter_rate(rate):
            tokens.add(URTQ1_QUARTER_RATES_TOKEN)
    if scale_dtype == "bf16":
        tokens.add("bf16_scales")
    return frozenset(tokens)


def leaf_descriptor(rate, scale_dtype="fp16", *, allow_v11=False) -> dict:
    urtq_rate(rate, allow_v11=allow_v11)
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
        raise ArithmeticError("URTQ1 codeword table differs from the frozen SHA-256 pin")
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


def urtq_windows(trellis, rate):
    """The 256 states of each tile in ring order, ``int64 [K/16, N/16, 256]``.

    Read U32 words from bit 31. The first I16 holds the low half. Zero shifts repeat the raw window."""
    return _trellis_windows(trellis, urtq_rate(rate, allow_v11=True))


def _trellis_windows(trellis, tile):
    import torch

    words_per_tile = tile.words
    _check_urtq(isinstance(trellis, torch.Tensor) and trellis.dtype == torch.int16 and trellis.ndim == 3
             and trellis.shape[2] == words_per_tile and trellis.numel() > 0, "trellis tensor")
    words = trellis.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    p = torch.arange(256, device=trellis.device)
    if tile.mask in (0, 0xAAAA):
        end = (p + 1) * (words_per_tile // 8) // 2
    else:
        end = (tile.ka + ((tile.mask >> (p % 4)) & 1)).cumsum(0)
    # A window takes at most 16 bits from the previous word, so the pair needs 48 bits.
    pairs = (torch.roll(words, 1, -1) & 0xFFFF) << 32 | words
    return pairs[..., (end - 1) // 32] >> ((-end) % 32) & 0xFFFF


def mxl1_tile(rate):
    from .urtq_names import format_mxl1_name

    format_mxl1_name(rate)
    return ResolvedRate(int(rate), {2.5: 0xAAAA, 3: 0, 3.25: 0x1111, 3.5: 0xAAAA, 3.75: 0x7777}[rate])


def render_mxl1(trellis, plane, rate):
    """Independent stored-wire oracle for parity. Round ties to even at each E2M1 boundary."""
    import torch

    from . import mxl1

    tile = mxl1_tile(rate)
    k, n = (16 * d for d in trellis.shape[:2])
    raw = plane.cpu().numpy().tobytes()
    grid, table, _ = mxl1.unpack_plane(raw, k, n)
    dev = trellis.device
    e = torch.from_numpy(grid).to(dev, torch.int32)
    stretch = torch.from_numpy(table.copy()).to(dev)[(e - raw[4]).long()]
    unit = torch.ldexp(torch.ones_like(stretch), e - 127)
    code = codeword_values(_trellis_windows(trellis, tile))[..., ring_slots().to(dev)]
    code = code.permute(1, 3, 0, 2).reshape(n, k // 32, 32).float(memory_format=torch.contiguous_format)
    value = (code * stretch[..., None]) / unit[..., None]
    levels = value.new_tensor([0, .5, 1, 1.5, 2, 3, 4, 6])
    mid = (levels[1:] + levels[:-1]) * .5
    magnitude = value.abs()
    index = torch.bucketize(magnitude, mid)
    index += (index % 2 == 1) & (magnitude == mid[index.clamp_max(6)])
    signed = torch.where((index != 0) & (value < 0), -levels[index], levels[index])
    return (signed * unit[..., None]).reshape(n, k)


def urtq_decode(trellis, rate):
    """The unscaled FP16 matrix ``C`` in wire layout ``[K, N]``."""
    m, n, _ = trellis.shape
    states = urtq_windows(trellis, rate)
    if rate < 1:
        # Change only the emission at a zero shift. Packing always uses raw states.
        repeated = states[..., (1 if rate == 0.5 else 3)::(2 if rate == 0.5 else 4)]
        repeated.copy_((((repeated << 5) | (repeated >> 11)) & 0xFFFF) ^ 0xA5C3)
    values = codeword_values(states)[..., ring_slots().to(trellis.device)]
    return values.permute(0, 2, 1, 3).reshape(TILE * m, TILE * n)


def render_urtq1(trellis, su, sv, rate, *, dtype=None):
    """``W_hat`` in Linear layout ``[N, K]``: ``RN32(RN32(C * su) * sv)`` per weight, then cast to ``dtype``."""
    import torch

    c = urtq_decode(trellis, rate)
    _check_urtq(su.shape == (c.shape[0],) and sv.shape == (c.shape[1],) and su.dtype == sv.dtype
             and su.dtype in (torch.float16, torch.bfloat16), "scale tensors")
    w = (c.float() * su.float()[:, None] * sv.float()).t()
    return w if dtype is None else w.to(dtype)


PQX_SUMMARY = dict(quant_method="pqx", format_version="1.0", compat_profile="pqx-1.0")
FORMAT_VERSION_V11, COMPAT_PROFILE_V11 = "1.1", "pqx-1.1"
PQX_V11_SUMMARY = dict(quant_method="pqx", format_version=FORMAT_VERSION_V11, compat_profile=COMPAT_PROFILE_V11)
URTQ1_ACTIVATION_TOKEN = "per_leaf_activation_precision_v2"
URTQ1_ACTIVATION_FORMAT_BITS = {"bf16": 16, "fp16": 16, "fp8_e4m3": 8, "int8": 8, "nvfp4": 4, "iu4": 4}
#: Public descriptor fields per leaf format. A publisher writes only these; the validator refuses any other field.
DESCRIPTOR_FIELDS = {
    "mxl1": frozenset({"quant_format", "bits_per_weight", "logical_shape"}),
    MUL1_RING_FORMAT: frozenset({"quant_format", "ring_kind", "codebook", "bits_per_weight", "logical_shape",
                                 "stored_tensors", "compute_hint"}),
    QUANT_FORMAT: frozenset({"quant_format", "codebook", "bits_per_weight", "rotation", "tile_words", "logical_shape",
                             "stored_tensors", "compute_hint", "activation_format", "activation_bits"}),
    "rtq1": frozenset({"quant_format", "codebook", "bits_per_weight", "ka", "period16_mask", "tile_words", "rotation",
                       "mul1_multiplier", "logical_shape", "stored_tensors", "compute_hint"}),
    "mul1": frozenset({"quant_format", "codebook", "bits_per_weight", "mul1_multiplier", "logical_shape",
                       "stored_tensors", "compute_hint", "rotation"}),
    "fp8_e4m3": frozenset({"quant_format", "scale_strategy", "block_structure", "rotation", "stored_tensors"}),
    "bf16": frozenset({"quant_format", "stored_tensors"}),
    "fp16": frozenset({"quant_format", "stored_tensors"}),
}
#: Where the routed experts of a model round. An artifact of a model that needs the choice declares one of them (``pqx_topology``).
MOE_BOUNDARY_TOKENS = frozenset({"moe_reference_boundaries", "moe_tp_fp32_partial"})
PQX_TOKENS = MOE_BOUNDARY_TOKENS | frozenset({MXL1_TOKEN, "urtq1", "custom_rotation", "bf16_scales", "rtq1", "extended_half_rates", "period16_mask",
                        "arbitrary_period16_mask", "per_expert_mixed_k", "split_gate_up_k", "native_fp8_fp4",
                        URTQ1_ACTIVATION_TOKEN})
PQX_V11_TOKENS = PQX_TOKENS | frozenset({URTQ1_QUARTER_RATES_TOKEN})
_LEGACY_SUFFIX = {"mul1": "trellis", "rtq1": "ext.trellis"}
_PLAIN_FORMATS = ("bf16", "fp16")
_FLOAT_DTYPES = ("F16", "BF16", "F32")
_GROUPED_LEAF_RE = re.compile(r"\.g(?:0|[1-9][0-9]*)$")
#: Plain tensors that an owner holds next to its Linears: the state-space parameters of a gated delta net, and the hyper-connections, the
#: attention sink and the n-gram gates of DeepSeek-V4.1.
_AUXILIARY = ({"A_log", "dt_bias"}, {f"hc_{part}_{name}" for part in ("attn", "ffn") for name in ("fn", "base", "scale")}, {"attn_sink"}, {"q_weight", "k_weight"})


def is_urtq1_a16_only_leaf(leaf: str) -> bool:
    """Output heads, routed MoE experts and grouped projections (.g0, .g1, ...) require A16 activations."""
    from .pqx_spec import resolve_moe_expert_role

    return (leaf.rsplit(".", 1)[-1] == "lm_head" or _GROUPED_LEAF_RE.search(leaf) is not None
            or resolve_moe_expert_role(leaf) is not None)


def tensor_owner(key):
    """The leaf that owns a physical tensor key: ``<leaf>.ext.<x>`` or ``<leaf>.<suffix>``."""
    if ".ext." in key:
        leaf, _, suffix = key.partition(".ext.")
        return leaf, "ext." + suffix
    leaf, _, suffix = key.rpartition(".")
    _check_urtq(leaf and suffix, f"tensor key {key!r}")
    return leaf, suffix


def _native_planes(meta, own):
    from .pqx_spec import _native_shapes

    weight = own.get("weight", own.get("ext.weight"))
    _check_urtq(weight is not None and len(weight["shape"]) == 2, "native weight plane")
    out_f, in_f = weight["shape"]
    shapes = _native_shapes(dict(in_f=in_f, out_f=out_f), meta, own, {})
    return {k: dict(dtype=d, shape=list(shape)) for k, (d, shape) in shapes.items()}, in_f, out_f


def derive_pqx_tokens(qcfg, shard_headers, markers, *, cfg=None, allow_v11=False):
    """Check every physical owner of a PQX release. Return ``(must_understand, trellis codecs)``.

    Each owner dispatches on ``quant_format`` before any tensor check, so the F16/BF16 ``.su``/``.sv`` of an URTQ1
    leaf never meet the packed mul1 scale rules and a relabeled leaf fails on its tensor set or marker. Defaults apply
    to every owner, so a plain tensor needs an explicit plain override. Every plane must be expected: no unknown
    suffix is filtered out. ``markers`` holds four-byte markers and the checked MXL1 planes."""
    from .pqx_spec import (EXTENDED_FORMAT, MUL1_MULTIPLIER, expand_leaf_storage, extended_leaf_tokens,
                            moe_cohort_tokens, resolve_moe_expert_role)

    tensors = {k: h for shard in shard_headers.values() for k, h in shard["tensors"].items()}
    _check_urtq(len(tensors) == sum(len(s["tensors"]) for s in shard_headers.values()), "duplicate tensor")
    owners = {}
    for key, header in tensors.items():
        leaf, suffix = tensor_owner(key)
        owners.setdefault(leaf, {})[suffix] = header
    if "tensor_storage" in qcfg:
        storage = qcfg["tensor_storage"]
        _check_urtq(isinstance(storage, dict) and not {"leaf_defaults", "leaf_overrides"} & qcfg.keys(), "tensor_storage")
    else:
        default = qcfg.get("leaf_defaults")
        _check_urtq(isinstance(default, dict), "leaf_defaults")
        if default.get("quant_format") == "mxl1":
            from .urtq_names import format_mxl1_name
            format_mxl1_name(default.get("bits_per_weight"))
        elif "bits_per_weight" in default:
            if default.get("quant_format") == QUANT_FORMAT:
                urtq_rate(default["bits_per_weight"], allow_v11=allow_v11)
            else:
                _check_urtq(not is_v11_quarter_rate(default["bits_per_weight"]), "quarter rate on a non-URTQ1 default")
        storage = expand_leaf_storage(qcfg.get("leaf_defaults", {}), qcfg.get("leaf_overrides", {}), sorted(owners))
    _check_urtq(storage.keys() == owners.keys(), f"owners without descriptors {sorted(owners.keys() ^ storage.keys())[:3]}")
    if "compute_hint" in qcfg:
        _check_urtq(isinstance(qcfg["compute_hint"], dict), "compute_hint")
    required, codecs, experts, seen_roles, suffixes = set(), set(), {}, set(), {}
    for leaf, meta in storage.items():
        _check_urtq(isinstance(meta, dict), f"{leaf} descriptor")
        own, fmt = owners[leaf], meta.get("quant_format")
        _check_urtq(fmt in DESCRIPTOR_FIELDS and meta.keys() <= DESCRIPTOR_FIELDS[fmt], f"{leaf} descriptor {sorted(meta)}")
        if "compute_hint" in meta:
            _check_urtq(isinstance(meta["compute_hint"], dict), f"{leaf} compute_hint")
        rate = None
        if fmt == "mxl1":
            from . import mxl1
            rate = meta.get("bits_per_weight")
            checked = markers.get(leaf + ".mxl1_plane")
            if isinstance(checked, bytes):
                checked = mxl1.inspect_plane(checked)
            _check_urtq(isinstance(checked, mxl1.CheckedPlane), f"{leaf} missing MXL1 plane")
            mxl1.check_tensors(own, rate, checked.shape, checked.info)
            _check_urtq(".experts." not in leaf or checked.shape[0] % 32 == 0, f"{leaf} MXL1 routed width")
            _check_urtq("logical_shape" not in meta or meta["logical_shape"] == list(reversed(checked.shape))
                        and all(type(d) is int for d in meta["logical_shape"]), f"{leaf} MXL1 logical shape")
            mxl1.check_role(leaf)
            required.add(MXL1_TOKEN)
        elif fmt == QUANT_FORMAT:
            rate, rot = meta.get("bits_per_weight"), meta.get("rotation")
            urtq_rate(rate, allow_v11=allow_v11)
            if is_v11_quarter_rate(rate):
                _check_urtq({"lm_head", "mtp", "embed_tokens"}.isdisjoint(leaf.split(".")), f"{leaf} quarter rate")
            _check_urtq(meta.get("codebook") == CODEBOOK and isinstance(rot, dict)
                     and rot.keys() == {"kind", "block_size", "sides", "scale_dtype"}
                     and rot["kind"] == "none" and type(rot["block_size"]) is int and rot["block_size"] == 0
                     and rot["sides"] == "none", f"{leaf} rotation")
            if "logical_shape" in meta:
                shape = meta["logical_shape"]
                _check_urtq(isinstance(shape, list) and len(shape) == 2
                         and all(type(d) is int and d > 0 for d in shape), f"{leaf} logical_shape")
                expected_shape = shape[::-1]
            else:
                expected_shape = None
            layout = check_urtq_tensors(own, rate, rot["scale_dtype"], expected_shape, allow_v11=allow_v11)
            if "tile_words" in meta:
                tw = meta["tile_words"]
                _check_urtq(type(tw) is int and tw == layout.trellis_shape[2], f"{leaf} tile_words")
            _check_urtq(markers.get(f"{leaf}.urtq1") == URTQ1_MARKER.to_bytes(4, "little"), f"{leaf} marker")
            required |= required_tokens(rot["scale_dtype"], rate=rate, allow_v11=allow_v11)
            if "activation_format" in meta or "activation_bits" in meta:
                act_fmt = meta.get("activation_format")
                wire_bits = meta.get("activation_bits")
                if "activation_format" in meta:
                    _check_urtq(isinstance(act_fmt, str) and act_fmt in URTQ1_ACTIVATION_FORMAT_BITS,
                               f"{leaf} activation_format {act_fmt!r}")
                if "activation_bits" in meta:
                    _check_urtq(type(wire_bits) is int and wire_bits in (4, 8, 16),
                               f"{leaf} activation_bits {wire_bits!r}")
                    if act_fmt is not None:
                        _check_urtq(wire_bits == URTQ1_ACTIVATION_FORMAT_BITS[act_fmt],
                                   f"{leaf} activation_bits={wire_bits} conflicts with activation_format={act_fmt!r}")
                eff_bits = wire_bits if wire_bits is not None else URTQ1_ACTIVATION_FORMAT_BITS[act_fmt]
                if eff_bits < 16:
                    _check_urtq(not is_urtq1_a16_only_leaf(leaf), f"{leaf} requires A16 activations")
                    required.add(URTQ1_ACTIVATION_TOKEN)
        elif fmt == MUL1_RING_FORMAT:
            _check_urtq(leaf in EMBEDDING_LOOKUP_OWNERS, f"{leaf} is not an allowed mul1_ring embedding owner")
            if cfg is not None:
                _check_urtq(all(s.get("tie_word_embeddings") is False for s in embedding_scopes(cfg)),
                            f"{leaf} requires tie_word_embeddings=false")
            _check_urtq(own.keys() == {"trellis", "signs"}, f"{leaf} mul1_ring tensor set")
            for suffix, plane in own.items():
                dims = plane.get("shape")
                _check_urtq(isinstance(dims, (list, tuple)) and len(dims) == 2
                            and all(type(d) is int and d > 0 for d in dims), f"{leaf}.{suffix} shape")
            expected = ring_embedding_shapes(leaf, meta, own["trellis"]["shape"][0], own["signs"]["shape"][0] * EMBED_GROUP_DIM)
            for suffix, (dtype, shape) in expected.items():
                plane = own[suffix]
                _check_urtq(plane.get("dtype") == dtype and list(plane["shape"]) == shape, f"{leaf}.{suffix} layout")
            continue
        elif fmt in _LEGACY_SUFFIX:
            _check_urtq(not allow_v11 and not is_v11_quarter_rate(meta.get("bits_per_weight")), f"{leaf} legacy rate")
            trellis = "ext.trellis" if "ext.trellis" in own else "trellis"
            _check_urtq(fmt == "mul1" or trellis == "ext.trellis", f"{leaf} rtq1 requires .ext.trellis")
            _check_urtq({trellis, "mul1", "suh", "svh"} <= own.keys() <= {trellis, "mul1", "suh", "svh", "bias"}
                     and meta.get("mul1_multiplier") == MUL1_MULTIPLIER, f"{leaf} legacy tensor set")
            _check_urtq(markers.get(f"{leaf}.mul1") == MUL1_MULTIPLIER.to_bytes(4, "little"), f"{leaf} mul1 marker")
            rate = meta.get("bits_per_weight")
            suffixes[leaf] = trellis
            if fmt == "rtq1":
                required |= {"rtq1"} | extended_leaf_tokens(EXTENDED_FORMAT, rate, meta.get("period16_mask"),
                                                            meta.get("rotation"))
        elif fmt in _PLAIN_FORMATS:
            _check_urtq("weight" in own and own.keys() <= {"weight", "bias", "e_score_correction_bias"}
                     or len(own) == 1 and own.keys() <= {"bias", "expert_bias", "e_score_correction_bias"}
                     or own.keys() in _AUXILIARY,
                     f"{leaf} plain tensor set {sorted(own)}")
            _check_urtq(all(h["dtype"] in _FLOAT_DTYPES for h in own.values()), f"{leaf} plain dtype")
        else:
            from .pqx_spec import DEFAULT_NATIVE_ROTATION, PAD_TO
            strategy, group = meta.get("scale_strategy"), meta.get("group_size")
            block = meta.get("block_structure")
            _check_urtq(strategy in ("block", "channel") and group is None, f"{leaf} native scale layout")
            if strategy == "block":
                _check_urtq(isinstance(block, (list, tuple)) and tuple(block) == (PAD_TO, PAD_TO)
                           and all(type(v) is int for v in block), f"{leaf} fp8 block_structure")
            else:
                _check_urtq(block is None, f"{leaf} channel fp8 forbids block_structure")
            # P1-17: enforce the exact plugin rotation contract (keys, kind, block_size=128/0, sides, scale_dtype, alignment).
            raw_rot = meta.get("rotation")
            if raw_rot is None:
                rot = dict(DEFAULT_NATIVE_ROTATION)
            else:
                _check_urtq(isinstance(raw_rot, dict) and raw_rot.keys() == DEFAULT_NATIVE_ROTATION.keys(),
                           f"{leaf} native rotation keys")
                rot = raw_rot
            r_kind, r_block, r_sides, r_dtype = rot["kind"], rot["block_size"], rot["sides"], rot["scale_dtype"]
            _check_urtq(r_kind in ("hadamard", "none") and type(r_block) is int
                       and r_block == (PAD_TO if r_kind == "hadamard" else 0), f"{leaf} native rotation kind or block_size")
            _check_urtq(r_sides in ("none", "in_only", "out_only", "in_out") and ((r_kind == "none") == (r_sides == "none")),
                       f"{leaf} native rotation sides")
            _check_urtq(r_dtype in ("fp16", "bf16", "none"), f"{leaf} native rotation scale_dtype")
            expected, in_f, out_f = _native_planes(meta, own)
            _check_urtq({k: dict(dtype=h["dtype"], shape=list(h["shape"])) for k, h in own.items()} == expected,
                     f"{leaf} native planes")
            if rot != DEFAULT_NATIVE_ROTATION:
                _check_urtq(r_block == PAD_TO and r_dtype != "none",
                           f"{leaf} custom_rotation requires block_size 128 and scales")
                _check_urtq(r_sides not in ("in_out", "in_only") or in_f % PAD_TO == 0, f"{leaf} rotation input alignment")
                _check_urtq(r_sides not in ("in_out", "out_only") or out_f % PAD_TO == 0, f"{leaf} rotation output alignment")
                required.add("custom_rotation")
                if r_dtype == "bf16":
                    required.add("bf16_scales")
            required.add("native_fp8_fp4")
        codecs.add(fmt)
        role = resolve_moe_expert_role(leaf)
        if role is not None:
            _check_urtq(role not in seen_roles, f"{leaf} duplicate MoE projection")
            seen_roles.add(role)
            if rate is not None:
                experts[leaf] = role, rate
    if MXL1_TOKEN in required:
        _check_urtq(not codecs.intersection(_LEGACY_SUFFIX), "MXL1 with legacy trellis")
        mxl1.check_experts({leaf: meta["quant_format"] for leaf, meta in storage.items()})
        experts = {leaf: (role, (storage[leaf]["quant_format"], rate)) for leaf, (role, rate) in experts.items()}
    if experts:
        tokens, _, mixed = moe_cohort_tokens({role: rate for role, rate in experts.values()}, True)
        required |= set(tokens)
        for leaf, (role, _) in experts.items():
            _check_urtq(leaf not in suffixes or (role[0], role[2]) not in mixed or suffixes[leaf] == "ext.trellis",
                     f"{leaf} in a mixed-rate cohort requires .ext.trellis")
    return sorted(required), codecs & {QUANT_FORMAT, *_LEGACY_SUFFIX}


def summary_codebook(codecs) -> str:
    """Summary codebook of a PQX release: ``urtq1_cubic`` for URTQ1, ``none`` for all-native/BF16, ``mul1`` for legacy."""
    if not codecs:
        return NONE_CODEBOOK
    return CODEBOOK if codecs == {QUANT_FORMAT} else "mul1"


def validate_pqx_1_0(cfg, qcfg, shard_headers, markers):
    return _validate_release(cfg, qcfg, shard_headers, markers, False)


def validate_pqx_1_1(cfg, qcfg, shard_headers, markers):
    return _validate_release(cfg, qcfg, shard_headers, markers, True)


def _validate_release(cfg, qcfg, shard_headers, markers, v11):
    from .digests import DIRECT_ASCII_STRICT
    from .pqx_spec import SIDECAR_ONLY_KEYS

    summary = cfg.get("quantization_config")
    profile = PQX_V11_SUMMARY if v11 else PQX_SUMMARY
    _check_urtq(isinstance(summary, dict) and profile.items() <= summary.items() and isinstance(qcfg, dict)
                and DIRECT_ASCII_STRICT.encoded({k: v for k, v in qcfg.items() if k not in SIDECAR_ONLY_KEYS})
                == DIRECT_ASCII_STRICT.encoded(summary), f"{profile['compat_profile']} summary or sidecar parity")
    if v11 or isinstance(summary.get("must_understand"), (list, tuple)) and MXL1_TOKEN in summary["must_understand"]:
        _check_urtq(summary.keys() <= {*profile, "bits", "codebook", "must_understand", "version", "head_bits",
                       "out_scales", "mtp_bits", "rotation_defaults", "shard_alignment", "compute_hint",
                       "ngram_sidecars", "excluded_components"}, "unknown summary fields")
        _check_urtq(type(summary.get("must_understand")) is list, "must_understand list")
        bits = summary.get("bits")
        _check_urtq(type(bits) in (float, int) and 0 < bits <= 32 and (not v11 or summary.get("codebook") == CODEBOOK), "bits or codebook")
        for key in ("head_bits", "mtp_bits"):
            _check_urtq(key not in summary or type(summary[key]) in (float, int) and 1 <= summary[key] <= 16, key)
    required, codecs = derive_pqx_tokens(qcfg, shard_headers, markers, cfg=cfg, allow_v11=v11)
    _check_urtq((URTQ1_QUARTER_RATES_TOKEN in required) == v11, "pqx-1.1 requires an effective quarter-rate leaf")
    _check_urtq(summary.get("codebook") == summary_codebook(codecs), "summary codebook")
    raw_tokens = summary["must_understand"] if "must_understand" in summary else ()
    _check_urtq(isinstance(raw_tokens, (list, tuple)) and all(isinstance(t, str) for t in raw_tokens),
               "must_understand tokens")
    declared = set(raw_tokens)
    _check_urtq(len(declared) == len(raw_tokens), "duplicate must_understand tokens")
    allowed = PQX_V11_TOKENS - {"rtq1", "extended_half_rates", "period16_mask", "arbitrary_period16_mask"} if v11 else PQX_TOKENS
    _check_urtq(declared <= allowed, f"unsupported must_understand {sorted(declared - allowed)}")
    _check_urtq(not MOE_BOUNDARY_TOKENS <= declared, "two MoE boundary tokens")
    _check_urtq((MXL1_TOKEN in declared) == (MXL1_TOKEN in required), "MXL1 token differs from effective leaves")
    if MXL1_TOKEN in required:
        _check_urtq(declared & MOE_BOUNDARY_TOKENS, "missing MXL1 MoE boundary")
        _check_urtq(("custom_rotation" in declared) == ("custom_rotation" in required) == (QUANT_FORMAT in codecs)
                    and ("urtq1" in declared) == (QUANT_FORMAT in codecs)
                    and "rotation_defaults" not in summary, "MXL1 rotation")
    _check_urtq(set(required) <= declared, f"must_understand lacks {required}")
    return required
