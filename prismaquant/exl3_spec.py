"""EXL3 safetensors 1.0 wire grammar, byte counts and compatibility checks."""
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from .exl3_rates import (EXTENDED_HALF_RATES, STRICT_HALF_RATES, STRICT_INT_RATES, STRICT_RATES, _wire_ok,
                         format_exl3_name, parse_exl3_format_name, validate_exl3_rate)

QUANT_METHOD, FORMAT_VERSION, CODEBOOK = "exl3", "1.0", "mul1"
MUL1_MULTIPLIER, MUL1_MARKER_BYTES = 0x83DCD12D, 4
PAD_TO, TILE, Q256_UNIT, HALF_MASK = 128, 16, 256, 0xAAAA
MAX_SAFETENSORS_HEADER_BYTES = 100_000_000
ALIGN_4K, ALIGN_128, PAD_TENSOR_PREFIX = 4096, 128, "__exl3_pad__."
EMBED_GROUP_DIM, PLE_MAX_DIM, NGRAM_FORMAT_VERSION = 256, 256, "1"
FP16_NORMAL_MIN, FP16_MAX = 2.0 ** -14, 65504.0
COMPAT_STRICT, COMPAT_EXTENDED = "exllamav3-1.7-strict", "extended"
VALID_COMPAT_PROFILES = frozenset({COMPAT_STRICT, COMPAT_EXTENDED})
TRELLIS_SUFFIX, EXT_TRELLIS_SUFFIX, LEGACY_EXT_TRELLIS_SUFFIX = ".trellis", ".ext.trellis", ".trellis_ext"
STRICT_DTYPES = frozenset({"I8", "U8", "I16", "I32", "I64", "F16", "BF16", "F32"})
TORCH_TO_WIRE_DTYPE = {
    "torch.int8": "I8", "torch.uint8": "U8", "torch.int16": "I16", "torch.int32": "I32",
    "torch.int64": "I64", "torch.float16": "F16", "torch.bfloat16": "BF16", "torch.float32": "F32",
    "torch.float8_e4m3fn": "F8_E4M3", "torch.float8_e5m2": "F8_E5M2", "torch.bool": "BOOL", "torch.float64": "F64",
}
_WIDTH = dict(I8=1, U8=1, I16=2, I32=4, I64=8, F16=2, BF16=2, F32=4, BOOL=1, F64=8, F8_E4M3=1, F8_E5M2=1)
RESERVED_MUST_UNDERSTAND_TOKENS = frozenset({
    "per_expert_mixed_k", "split_gate_up_k", "extended_half_rates", "period16_mask",
    "custom_rotation", "native_fp8_fp4", "bf16_scales", "pad_tensors",
})
DAY1_SUPPORTED_TOKENS = frozenset({"pad_tensors"})
EXTENDED_MOE_SUPPORTED_TOKENS = DAY1_SUPPORTED_TOKENS | frozenset({"per_expert_mixed_k"})
STRICT_K2_RATES = tuple(round(2 * k) for k in STRICT_RATES)
EXTENDED_K2_RATES = tuple(round(2 * k) for k in EXTENDED_HALF_RATES)
STRICT_Q256_RATES = tuple(int(k * Q256_UNIT) for k in STRICT_RATES)
RAW_PASSTHROUGH_Q256 = 16 * Q256_UNIT
DEFAULT_EXL3_ROTATION = MappingProxyType(dict(kind="hadamard", block_size=128, sides="in_out", scale_dtype="fp16"))
DEFAULT_NATIVE_ROTATION = MappingProxyType(dict(kind="none", block_size=0, sides="none", scale_dtype="none"))
_NATIVE = ("fp8_e4m3", "mxfp8_e4m3", "mxfp8_e5m2", "mxfp4", "nvfp4")
_SIDECAR = "ngram_embedding.safetensors"
_MOE_PROJ_ALIAS = {"gate": "gate", "gate_proj": "gate", "w1": "gate", "up": "up", "up_proj": "up", "w3": "up",
                   "down": "down", "down_proj": "down", "w2": "down"}
_ANY_EXPERT_LEAF_RE = re.compile(r"(.+\.experts)\.(\d+)\.(.+)")
_ROUTED_NAME_RE = re.compile(r"(?:^|\.)\d+\.(?:gate|up|down|w1|w2|w3)(?:_proj)?$")

def _wire_dims(*dims):
    _wire_ok(all(type(d) is int and d > 0 for d in dims), f"dimensions {dims}")

def rate_to_q256(rate, *, allow_extended=False):
    return int(validate_exl3_rate(rate, allow_extended=allow_extended) * Q256_UNIT)

def q256_to_rate(q256, *, allow_extended=False):
    _wire_ok(type(q256) is int and 0 < q256 <= 8 * Q256_UNIT, "q256")
    whole, part = divmod(q256, Q256_UNIT)
    return validate_exl3_rate(q256 / Q256_UNIT if part else whole, allow_extended=allow_extended)

def rate_to_k2(rate, *, allow_extended=False) -> int:
    return rate_to_q256(rate, allow_extended=allow_extended) // (Q256_UNIT // 2)

def k2_to_rate(k2, *, allow_extended=False) -> int | float:
    _wire_ok(type(k2) is int and 2 <= k2 <= 16, "k2")
    return q256_to_rate(k2 * (Q256_UNIT // 2), allow_extended=allow_extended)


@dataclass(frozen=True)
class LinearBytes:
    in_pad: int
    out_pad: int
    trellis_shape: tuple[int, int, int]
    trellis_bytes: int
    suh_bytes: int
    svh_bytes: int
    bias_bytes: int
    resident_bytes: int
    disk_bytes: int
    marker_bytes: int = MUL1_MARKER_BYTES

def _padded(in_features, out_features):
    _wire_dims(in_features, out_features)
    return tuple(-(-d // PAD_TO) * PAD_TO for d in (in_features, out_features))

def exl3_linear_bytes(in_features, out_features, rate, *, has_bias=False, allow_half_bits=True,
                      allow_extended_half_rates=False):
    i, o = _padded(in_features, out_features)
    k = validate_exl3_rate(rate, allow_half_bits=allow_half_bits, allow_extended=allow_extended_half_rates)
    _wire_ok(type(has_bias) is bool, "has_bias")
    shape = (i // TILE, o // TILE, int(TILE * k))
    trellis, bias = 2 * math.prod(shape), 2 * o if has_bias else 0
    resident = trellis + 2 * (i + o) + bias
    return LinearBytes(i, o, shape, trellis, 2 * i, 2 * o, bias, resident, resident + MUL1_MARKER_BYTES)

def is_trellis_4k_aligned(in_features, out_features, rate):
    return exl3_linear_bytes(in_features, out_features, rate, allow_extended_half_rates=True).trellis_bytes % ALIGN_4K == 0


@dataclass(frozen=True)
class EmbeddingBytes:
    disk_bytes: int
    resident_bytes: int
    trellis_shape: tuple[int, int] | None = None
    signs_shape: tuple[int, int] | None = None
    trellis_bytes: int = 0
    signs_bytes: int = 0

def exl3_embedding_bytes(vocab_size, hidden_size, *, mode="resident", bits=None):
    _wire_dims(vocab_size, hidden_size)
    if mode != "trellis":
        _wire_ok(mode in ("resident", "streamed") and bits is None, "embedding mode or bits")
        size = 2 * vocab_size * hidden_size
        return EmbeddingBytes(size, size if mode == "resident" else 0)
    _wire_ok(type(bits) is int and bits in STRICT_INT_RATES, "embedding bits")
    g = -(-hidden_size // EMBED_GROUP_DIM)
    t, s = (vocab_size, g * (1 + TILE * bits)), (g, EMBED_GROUP_DIM)
    size = 2 * (math.prod(t) + math.prod(s))
    return EmbeddingBytes(size, size, t, s, 2 * math.prod(t), 2 * math.prod(s))


@dataclass(frozen=True)
class NgramBytes:
    row_words: int
    row_bytes: int
    disk_bytes: int
    resident_bytes: int

def exl3_ngram_bytes(rows, dim, bits, *, streamed=True):
    """Price the ring table only. Head and layer metadata depend on the architecture."""
    _wire_dims(rows, dim, bits)
    _wire_ok(dim <= PLE_MAX_DIM and dim % TILE == 0 and bits in STRICT_INT_RATES and type(streamed) is bool, "PLE")
    words = 1 + dim * bits // TILE
    size = rows * words * 2
    return NgramBytes(words, words * 2, size, 0 if streamed else size)


@dataclass(frozen=True)
class Fp16Balance:
    feasible: bool
    alpha: float | None
    scale_dtype: str

def balance_fp16_scales(u_min, u_max, v_min, v_max):
    for pair in ((u_min, u_max), (v_min, v_max)):
        if pair != (None, None):
            _wire_ok(all(type(x) in (int, float) and math.isfinite(x) and x > 0 for x in pair)
                     and pair[0] <= pair[1], "scale extrema")
    if u_min is None or v_min is None:
        low, high = (v_min, v_max) if u_min is None else (u_min, u_max)
        if low is None or FP16_NORMAL_MIN <= low and high <= FP16_MAX:
            return Fp16Balance(True, 1.0, "fp16")
        return Fp16Balance(False, None, "bf16")
    lo = max(FP16_NORMAL_MIN / u_min, v_max / FP16_MAX)
    hi = min(FP16_MAX / u_max, v_min / FP16_NORMAL_MIN)
    if lo > hi:
        return Fp16Balance(False, None, "bf16")
    return Fp16Balance(True, min(max(math.sqrt(v_max / u_max), lo), hi), "fp16")

def validate_compute_hint(hint, *, strict_values=False) -> dict[str, str]:
    allowed = {"prefill_activation": ("auto", "int8", "fp16", "fp8", "bf16"),
               "decode_activation": ("auto", "int8", "fp16"), "out_dtype": ("fp16", "fp32")}
    valid = {k: v for k, v in hint.items() if v in allowed.get(k, ())}
    _wire_ok(not strict_values or valid == hint, "compute_hint")
    return valid

def _rotation(default, override):
    _wire_ok(isinstance(override, (dict, MappingProxyType)), "rotation")
    rot = {**default, **override}
    kind, size = rot["kind"], rot["block_size"]
    _wire_ok(rot.keys() == default.keys() and kind in ("none", "hadamard", "orthogonal", "dct")
             and type(size) is int and size in ((0,) if kind == "none" else (64, 128, 256, 512))
             and rot["sides"] in ("none", "in_only", "out_only", "in_out")
             and rot["scale_dtype"] in ("none", "fp16", "bf16"), "rotation")
    return rot

def canonical_period16_mask(rate) -> int:
    _wire_ok(type(rate) in (int, float) and 1 <= rate <= 8 and math.isfinite(rate)
             and (type(rate) is int or rate != int(rate)), "rate")
    return 0 if type(rate) is int else HALF_MASK

def _check_mask(rate, ka, mask, canon_mask, where):
    _wire_ok(type(ka) is int and 1 <= ka <= 8 and type(mask) is int and 0 <= mask <= 0xFFFE
             and (ka != 8 or mask == 0), f"{where} mask canonical")
    _wire_ok(TILE * rate == TILE * ka + mask.bit_count(), f"{where} mask rate")
    if mask == canon_mask:
        validate_exl3_rate(rate, allow_extended=True)

def trellis_tensor_suffix(rate, rotation=None, period16_mask=None, *, in_mixed_cohort=False):
    _wire_ok(type(in_mixed_cohort) is bool, "in_mixed_cohort")
    rot = _rotation(DEFAULT_EXL3_ROTATION, {} if rotation is None else rotation)
    canon_mask = canonical_period16_mask(rate)
    mask = canon_mask if period16_mask is None else period16_mask
    _check_mask(rate, math.floor(rate), mask, canon_mask, "period16_mask")
    standard = not in_mixed_cohort and mask == canon_mask and rate in STRICT_RATES and rot == DEFAULT_EXL3_ROTATION
    return TRELLIS_SUFFIX if standard else EXT_TRELLIS_SUFFIX

def _canonical_expert_id(expert) -> int:
    if type(expert) is int and expert >= 0:
        return expert
    _wire_ok(type(expert) is str and expert.isdecimal() and str(int(expert)) == expert, "expert id")
    return int(expert)

def resolve_moe_expert_role(leaf: str, spec: Mapping | None = None):
    """Use the declared role if available. Otherwise resolve the expert name."""
    match = _ANY_EXPERT_LEAF_RE.fullmatch(leaf)
    role = None
    if spec is not None:
        _wire_ok(isinstance(spec, Mapping), f"{leaf} specification")
        structure = spec.get("structure")
        if structure == "dense":
            _wire_ok(_ROUTED_NAME_RE.search(leaf) is None and match is None,
                     f"{leaf}: expert-named unit cannot be dense")
            return None
        if structure == "routed_moe" or "moe_role" in spec:
            role = spec.get("moe_role")
            if role is None and {"layer", "expert", "projection"} <= spec.keys():
                role = spec["layer"], spec["expert"], spec["projection"]
            _wire_ok(role is not None or match is not None, f"{leaf} routed leaf missing moe_role")
    if role is None:
        if match is None:
            return None
        role = match.groups()
    _wire_ok(isinstance(role, (tuple, list)) and len(role) == 3, f"{leaf} moe_role")
    layer, expert, proj_raw = role
    _wire_ok(type(layer) is str and layer, f"{leaf} moe_role")
    proj = _MOE_PROJ_ALIAS.get(proj_raw) if type(proj_raw) is str else None
    _wire_ok(proj is not None, f"{leaf} unrecognized MoE projection {proj_raw!r}")
    return layer, _canonical_expert_id(expert), proj

def resolve_cohort_capabilities(compat_profile, must_understand=(), *,
                                allow_per_expert_mixed=None, allow_split_gate_up=None) -> tuple[bool, bool]:
    _wire_ok(type(compat_profile) is str and compat_profile in VALID_COMPAT_PROFILES, "compat_profile")
    validate_must_understand(must_understand, ())
    _wire_ok(compat_profile != COMPAT_STRICT or not must_understand, "strict profile forbids must_understand")
    for token, flag in (("per_expert_mixed_k", allow_per_expert_mixed), ("split_gate_up_k", allow_split_gate_up)):
        _wire_ok(flag is None or type(flag) is bool and flag == (token in must_understand),
                 f"{token} conflicts with must_understand")
    return "per_expert_mixed_k" in must_understand, "split_gate_up_k" in must_understand

def moe_cohort_tokens(assignments, gated):
    _wire_ok(type(gated) is bool, "gated")
    projections, experts = {}, {}
    for (layer, expert, projection), k in assignments.items():
        proj = _MOE_PROJ_ALIAS.get(projection) if type(projection) is str else None
        _wire_ok(proj is not None, "MoE projection")
        row = experts.setdefault((layer, _canonical_expert_id(expert)), {})
        _wire_ok(proj not in row, "duplicate MoE projection")
        row[proj] = k
        projections.setdefault((layer, proj), set()).add(k)
    mixed_cohorts = frozenset(lp for lp, rates in projections.items() if len(rates) > 1)
    tokens = []
    if mixed_cohorts:
        tokens.append("per_expert_mixed_k")
    if gated and any(r.get("gate") != r.get("up") for r in experts.values()):
        tokens.append("split_gate_up_k")
    return tuple(tokens), experts, mixed_cohorts

_cohort_tokens = moe_cohort_tokens

def validate_bucket_limit(compat_profile, limit):
    if limit is not None:
        _wire_ok(type(limit) is int and limit >= 1, "max_buckets_per_layer")
        _wire_ok(compat_profile != COMPAT_STRICT or limit == 1, "strict max_buckets_per_layer")

def validate_moe_projection_cohorts(assignments, *, gated=True, compat_profile=COMPAT_STRICT, must_understand=(),
                                    allow_per_expert_mixed=None, allow_split_gate_up=None,
                                    allow_half_bits=True, max_buckets_per_layer=None):
    """Check a map from (layer, expert, projection) to K."""
    _wire_ok(type(gated) is bool and type(allow_half_bits) is bool, "cohort flags")
    mixed_ok, split_ok = resolve_cohort_capabilities(compat_profile, must_understand,
        allow_per_expert_mixed=allow_per_expert_mixed, allow_split_gate_up=allow_split_gate_up)
    validate_bucket_limit(compat_profile, max_buckets_per_layer)
    for k in assignments.values():
        validate_exl3_rate(k, allow_half_bits=allow_half_bits, allow_extended=False)
    tokens, experts, _ = moe_cohort_tokens(assignments, gated)
    _wire_ok(mixed_ok or "per_expert_mixed_k" not in tokens, "per_expert_mixed_k")
    _wire_ok(split_ok or "split_gate_up_k" not in tokens, "split_gate_up_k")
    if max_buckets_per_layer is not None:
        buckets = {}
        fields = ("gate", "up", "down") if gated else ("up", "down")
        for (layer, _), row in experts.items():
            buckets.setdefault(layer, set()).add(tuple(row.get(p) for p in fields))
            _wire_ok(len(buckets[layer]) <= max_buckets_per_layer, f"{layer} max_buckets_per_layer")

def derive_required_must_understand(tensor_storage, *, rotation_defaults=None, tensor_keys=(),
                                    pad_tensors=False, gated=True, expected_leaves=None) -> frozenset[str]:
    defaults = {} if rotation_defaults is None else rotation_defaults
    tokens, assignments, trellis_leaves = set(), {}, []
    _wire_ok(type(pad_tensors) is bool and type(gated) is bool, "pad_tensors or gated")
    if pad_tensors or any(key.startswith(PAD_TENSOR_PREFIX) for key in tensor_keys):
        tokens.add("pad_tensors")
    for leaf, meta in tensor_storage.items():
        fmt = meta.get("quant_format")
        if fmt in (None, "fp16", "bf16"):
            continue
        native = fmt in _NATIVE
        _wire_ok(native or fmt == QUANT_METHOD, f"{leaf} quant_format")
        base = DEFAULT_NATIVE_ROTATION if native else DEFAULT_EXL3_ROTATION
        default = _rotation(base, defaults.get("native" if native else "exl3", {}))
        rot = _rotation(default, meta.get("rotation", {}))
        if rot != base:
            tokens.add("custom_rotation")
        if rot["scale_dtype"] == "bf16":
            tokens.add("bf16_scales")
        if native:
            tokens.add("native_fp8_fp4")
            continue
        _wire_ok(not leaf.endswith(".ext"), f"{leaf} cannot end with .ext")
        k = meta["bits_per_weight"]
        canon_mask = canonical_period16_mask(k)
        mask = meta.get("period16_mask", canon_mask)
        _check_mask(k, meta.get("ka", math.floor(k)), mask, canon_mask, leaf)
        if mask != canon_mask:
            tokens.add("period16_mask")
        if k in EXTENDED_HALF_RATES:
            tokens.add("extended_half_rates")
        role = resolve_moe_expert_role(leaf, expected_leaves.get(leaf) if expected_leaves else None)
        if role is not None:
            _wire_ok(role not in assignments, f"{leaf} duplicate MoE projection")
            assignments[role] = k
        trellis_leaves.append((leaf, meta, k, rot, mask, role))
    cohort_tokens, _, mixed_cohorts = moe_cohort_tokens(assignments, gated)
    tokens.update(cohort_tokens)
    for leaf, meta, k, rot, mask, role in trellis_leaves:
        in_mixed = role is not None and (role[0], role[2]) in mixed_cohorts
        suffix = trellis_tensor_suffix(k, rot, mask, in_mixed_cohort=in_mixed)
        if "stored_tensors" in meta:
            present = {leaf + TRELLIS_SUFFIX, leaf + EXT_TRELLIS_SUFFIX, leaf + LEGACY_EXT_TRELLIS_SUFFIX}
            _wire_ok(present & meta["stored_tensors"].keys() == {leaf + suffix}, leaf + suffix)
    return frozenset(tokens)

def validate_must_understand(declared, required, *, supported=RESERVED_MUST_UNDERSTAND_TOKENS):
    _wire_ok(isinstance(declared, (list, tuple, set, frozenset)) and all(type(t) is str for t in declared)
             and set(required) <= set(declared) <= supported, f"must_understand {declared!r}, required {sorted(required)}")


class MalformedExl3CheckpointError(ValueError):
    """The checkpoint cannot represent a valid strict or extended model."""

def _physical(shards, index):
    tensors, files, pads, total = {}, {}, set(), 0
    for file, shard in shards.items():
        length, size = shard["header_len"], shard["data_size"]
        _wire_dims(length, size)
        _wire_ok(length <= MAX_SAFETENSORS_HEADER_BYTES, f"{file} header_len")
        cursor = 0
        for key, hdr in sorted(shard["tensors"].items(), key=lambda item: item[1]["data_offsets"]):
            start, end = hdr["data_offsets"]
            dtype, shape = hdr["dtype"], hdr["shape"]
            _wire_ok(key not in tensors and type(shape) is list, f"duplicate key or invalid shape {key}")
            _wire_dims(*shape)
            count = _WIDTH[dtype] * math.prod(shape)
            _wire_ok(type(start) is type(end) is int and start == cursor and end == start + count, f"{key} offsets")
            tensors[key] = dtype, shape, count
            cursor = end
            if key.startswith(PAD_TENSOR_PREFIX):
                _wire_ok(file != _SIDECAR and dtype == "U8" and len(shape) == 1, key)
                pads.add(key)
            if file != _SIDECAR:
                files[key] = file
        _wire_ok(cursor == size, f"{file} data size")
        total += size if file != _SIDECAR else 0
    _wire_ok(files and (index is not None or (set(shards) == {"model.safetensors"} and not pads)), "model index")
    if index is not None:
        n = index["metadata"]["total_size"]
        _wire_ok(type(n) is int and n == total and index["weight_map"] == files, "model index")
    return tensors, files, pads

def _ple_shapes(leaf, spec, shard):
    md = shard["__metadata__"]
    rows, dim, heads, layers = (spec[k] for k in ("rows", "dim", "heads", "layers"))
    bits, chunk = int(md["K"]), int(md["shard_rows"])
    _wire_dims(heads, layers, chunk)
    price = exl3_ngram_bytes(rows, dim, bits)
    required = dict(format="exl3_ngram_trellis", version=NGRAM_FORMAT_VERSION, codebook=CODEBOOK,
                    K=str(bits), rows=str(rows), row_dim=str(dim), shard_rows=str(chunk), source="")
    _wire_ok(required.items() <= md.items(), "PLE metadata")
    shapes = {"head_bias": ("F16", [heads, dim]), "head_offsets": ("I64", [heads]),
              "head_vocab_sizes": ("I64", [heads]), "layer_multipliers": ("I64", [layers])}
    previous = None
    for n, start in enumerate(range(0, rows, chunk)):
        name = "trellis" if chunk >= rows and leaf + ".trellis" in shard["tensors"] else f"shard_{n}.trellis"
        a, b = shard["tensors"][f"{leaf}.{name}"]["data_offsets"]
        _wire_ok(previous in (None, a), "PLE shard adjacency")
        previous = b
        shapes[name] = "I16", [min(chunk, rows - start), price.row_words]
    return shapes

def unit_allows_half_bits(unit, name, *, require=_wire_ok):
    q, a = unit.get("q_half_bits", True), unit.get("allow_half_bits", True)
    require(type(q) is bool and type(a) is bool, f"{name}: invalid EXL3 half-bit flag")
    require("q_half_bits" not in unit or "allow_half_bits" not in unit or q == a,
            f"{name}: allow_half_bits disagrees with q_half_bits")
    return q and a

def _leaf_shapes(leaf, meta, spec, shards, markers, errors, defaults):
    fmt = meta.get("quant_format")
    entries = {key.removeprefix(leaf + "."): value for key, value in meta["stored_tensors"].items()}
    if fmt is None and spec.get("kind") == "tensor":
        shape = spec["shape"]
        _wire_ok(type(shape) is list, f"{leaf} shape")
        _wire_dims(*shape)
        dtype = spec.get("dtype")
        tag = None if dtype is None else TORCH_TO_WIRE_DTYPE.get(dtype, dtype)
        _wire_ok(tag is None or tag in _WIDTH, f"{leaf} dtype")
        return {"": (tag, shape)}
    if fmt is None and spec.get("kind") == "ple":
        return _ple_shapes(leaf, spec, shards[_SIDECAR])
    if fmt is None and spec.get("kind") == "embed_tokens":
        v, h = spec["vocab_size"], spec["hidden_size"]
        if "trellis" not in entries:
            return {"weight": (None, [v, h])}
        bits = (entries["trellis"]["shape"][1] // -(-h // EMBED_GROUP_DIM) - 1) // TILE
        _wire_ok(type(meta.get("bits_per_weight", bits)) is int and meta.get("bits_per_weight", bits) == bits, leaf)
        price = exl3_embedding_bytes(v, h, mode="trellis", bits=bits)
        return {"trellis": ("I16", list(price.trellis_shape)), "signs": ("F16", list(price.signs_shape))}
    if fmt in _NATIVE:
        return _native_shapes(fmt, spec, meta, entries, defaults)
    if fmt != QUANT_METHOD:
        if fmt:
            errors.append(f"{leaf}: quant_format {fmt}")
        shape = spec["shape"] if "shape" in spec else [spec["out_f"], spec["in_f"]]
        tag = {"fp16": "F16", "bf16": "BF16", None: None}[fmt]
        return {"weight": (tag, shape)} | ({"bias": (tag, [shape[0]])} if spec.get("has_bias") else {})
    k = meta["bits_per_weight"]
    i, o = spec["in_f"], spec["out_f"]
    logical = meta.get("logical_shape", [i, o])
    _wire_ok(logical == [i, o] and all(type(d) is int for d in logical), f"{leaf} logical_shape")
    i, o = _padded(i, o)
    half = unit_allows_half_bits(spec, leaf)
    if (spec.get("is_dsv4_attn") or not half) and k not in STRICT_INT_RATES:
        errors.append(f"{leaf}: DSV4 attention or q_half_bits=False requires integer K")
    marker = markers[leaf + ".mul1"]
    _wire_ok(type(meta["mul1_multiplier"]) is int and meta["mul1_multiplier"] == MUL1_MULTIPLIER
             and type(marker) is bytes and marker == MUL1_MULTIPLIER.to_bytes(4, "little"), leaf + ".mul1")
    suffix = "ext.trellis" if "ext.trellis" in entries else "trellis"
    shapes = {suffix: ("I16", [i // TILE, o // TILE, int(TILE * k)]), "mul1": ("I32", [])}
    scale = {**DEFAULT_EXL3_ROTATION, **defaults.get("exl3", {}), **meta.get("rotation", {})}["scale_dtype"]
    for name, d in (("su", i), ("sv", o)):
        if name in entries:
            _wire_ok(scale != "bf16", f"{leaf} packed {name}")
            shapes[name] = "I16", [d // TILE]
        else:
            shapes[name + "h"] = ("BF16" if scale == "bf16" else "F16"), [d]
    if spec.get("has_bias"):
        shapes["bias"] = "F16", [o]
    return shapes

def _native_shapes(fmt, spec, meta, entries, defaults):
    i, o = spec["in_f"], spec["out_f"]
    _wire_dims(i, o)
    if fmt == "fp8_e4m3":
        shapes = {"weight": ("F8_E4M3", [o, i])}
        if meta["scale_strategy"] == "channel":
            shapes["weight_scale"] = "F32", [o, 1]
        else:
            _wire_ok(meta["scale_strategy"] == "block" and meta["block_structure"] == [128, 128], "FP8 block")
            _wire_ok("weight_scale" not in entries, "FP8 block forbids weight_scale")
            shapes["weight_scale_inv"] = "F32", [-(-o // 128), -(-i // 128)]
    else:
        group = 16 if fmt == "nvfp4" else 32
        _wire_ok(type(meta["group_size"]) is int and meta["group_size"] == group and i % group == 0, "native group")
        shapes = {"weight_scale": ("F8_E4M3" if group == 16 else "U8", [o, i // group])}
        if fmt.endswith("fp4"):
            shapes["weight_packed"] = "U8", [o, i // 2]
        else:
            shapes["weight"] = ("F8_E5M2" if fmt.endswith("e5m2") else "F8_E4M3"), [o, i]
        if group == 16:
            shapes["weight_global_scale"] = "F32", [1]
            if "input_global_scale" in entries:
                shapes["input_global_scale"] = "F32", [1]
    rot = {**DEFAULT_NATIVE_ROTATION, **defaults.get("native", {}), **meta.get("rotation", {})}
    if rot["kind"] != "none":
        dtype = {"fp16": "F16", "bf16": "BF16"}[rot["scale_dtype"]]
        shapes.update(suh=(dtype, [i]), svh=(dtype, [o]))
    return shapes

def _typed_setting(value):
    """Compare unordered JSON objects without equating true, 1 and 1.0."""
    if isinstance(value, dict):
        return {key: _typed_setting(v) for key, v in value.items()}
    if isinstance(value, list):
        return [_typed_setting(v) for v in value]
    _wire_ok(value is None or type(value) in (bool, str, int) or type(value) is float and math.isfinite(value),
             "JSON config value")
    return type(value), value

def _exl3_summary(config):
    data = dict(config)
    if "avg_bits" in data:
        _wire_ok("bits" not in data, "duplicate bits")
        data["bits"] = data.pop("avg_bits")
    for key in data.keys() & {"bits", "head_bits", "mtp_bits"}:
        _wire_ok(type(data[key]) in (float, int) and data[key] > 0, key)
    return _typed_setting(data)

def validate_strict_exllamav3_1_7(cfg, qcfg, shard_headers, marker_bytes_map, arch_info, *,
                                  allow_missing_config_qcfg=False) -> list[str]:
    """Return strict violations. Reject structural errors before classification.

    ``exl3_compile.read_checkpoint_headers`` reads shard files. Supply {filename: {header_len, data_size, tensors,
    __metadata__?}} from physical headers and file sizes, and each .mul1 payload
    as four bytes. arch_info supplies the parsed index, expected_leaves by path
    (in_f, out_f, has_bias, is_dsv4_attn, shape or ring dimensions), fused_groups,
    gated and has_separate_lm_head. No tensor payload other than markers is read.
    With ``allow_missing_config_qcfg`` a cfg without ``quantization_config`` skips the parity check.
    """
    try:
        summary = dict(qcfg)
        storage = summary.pop("tensor_storage")
        own = _exl3_summary(summary)
        _wire_ok(type(allow_missing_config_qcfg) is bool and (allow_missing_config_qcfg and "quantization_config" not in cfg
                 or _exl3_summary(cfg["quantization_config"]) == own), "config parity")
        _wire_ok(qcfg["format_version"] == FORMAT_VERSION and qcfg["compat_profile"] in VALID_COMPAT_PROFILES
                 and qcfg["quant_method"] == QUANT_METHOD and qcfg["codebook"] == CODEBOOK, "format or profile")
        expected = arch_info["expected_leaves"]
        _wire_ok(storage.keys() == expected.keys(), "leaf inventory")
        tensors, indexed, pads = _physical(shard_headers, arch_info.get("index"))
        defaults = qcfg.get("rotation_defaults", {})
        pad = qcfg.get("shard_alignment", {}).get("pad_tensors", False)
        required = derive_required_must_understand(storage, rotation_defaults=defaults, tensor_keys=tensors,
                                                  pad_tensors=pad, gated=arch_info.get("gated", True), expected_leaves=expected)
        declared = qcfg["must_understand"]
        _wire_ok(type(declared) is list and (not pads or pad), "extension metadata")
        validate_must_understand(declared, required)
        errors = [f"must_understand: {token}" for token in sorted(declared)]
        if _rotation(DEFAULT_EXL3_ROTATION, defaults.get("exl3", {})) != DEFAULT_EXL3_ROTATION:
            errors.append("non-default rotation_defaults.exl3")
        if arch_info.get("has_separate_lm_head") and any(
                scope.get("tie_word_embeddings") is not False for scope in (cfg, cfg.get("text_config", cfg))):
            errors.append("tie_word_embeddings must be false")
        for group in arch_info.get("fused_groups", ()):
            _wire_ok(len({storage[leaf].get("quant_format") for leaf in group}) == 1, "fused codebook")
        for leaf, meta in storage.items():
            _wire_ok(meta.get("codebook", CODEBOOK) == CODEBOOK, f"{leaf} codebook")
            spec = expected[leaf]
            shapes = _leaf_shapes(leaf, meta, spec, shard_headers, marker_bytes_map, errors, defaults)
            stored = meta["stored_tensors"]
            _wire_ok(stored.keys() == {f"{leaf}.{s}" if s else leaf for s in shapes}, f"{leaf} suffixes")
            for suffix, (tag, dims) in shapes.items():
                key = f"{leaf}.{suffix}" if suffix else leaf
                dtype, shape, count = tensors.pop(key)
                desc = stored[key]
                _wire_dims(*desc["shape"], desc["n_bytes"])
                wire = TORCH_TO_WIRE_DTYPE.get(desc["dtype"], desc["dtype"])
                _wire_ok((key in indexed) == (spec.get("kind") != "ple") and dtype == wire and tag in (None, dtype)
                         and shape == dims == desc["shape"] and count == desc["n_bytes"], key)
                if dtype not in STRICT_DTYPES:
                    errors.append(f"{key}: {dtype}")
        _wire_ok(tensors.keys() == pads, "unclaimed tensors")
        return errors
    except (KeyError, IndexError, TypeError, AttributeError, ValueError, ArithmeticError) as exc:
        raise MalformedExl3CheckpointError(str(exc)) from exc
