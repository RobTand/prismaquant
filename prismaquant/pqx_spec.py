"""PQX safetensors: byte counts, sidecars, partitions and the wire grammar of the legacy trellis. ``urtq_spec`` owns URTQ1."""
import copy
import gzip
import json
import math
import os
import re
import stat
import zlib
from collections import Counter
from collections.abc import Iterable, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from decimal import Decimal
from types import MappingProxyType

from .pqx_rates import (MXL1_TOKEN, URTQ1_QUARTER_RATES_TOKEN, EXTENDED_HALF_RATES, EXTENDED_RATES_Q16, HALF_MASK, MUL1_MARKER_BYTES, STRICT_HALF_RATES,
                         STRICT_INT_RATES, STRICT_RATES, TILE, LinearBytes, ResolvedRate, _wire_ok, format_exl3_name,
                         parse_exl3_format_name, resolve_extended_rate, validate_exl3_rate)

LEGACY_QUANT_METHOD, FORMAT_VERSION, CODEBOOK = "exl3", "1.0", "mul1"
EXTENDED_FORMAT = "exl3_ext"
STRICT_FORMATS = (LEGACY_QUANT_METHOD, CODEBOOK)
INT8_PREFILL_MAX_K = 5.0
MUL1_MULTIPLIER = 0x83DCD12D
PAD_TO, Q256_UNIT = 128, 256
MAX_SAFETENSORS_HEADER_BYTES = 100_000_000
MAX_METADATA_BYTES = 256 * 1024 * 1024
SIDECAR_ONLY_KEYS = frozenset({"tensor_storage", "leaf_defaults", "leaf_overrides"})
_PER_LEAF_FIELDS = frozenset({"stored_tensors", "logical_shape"})
_MERGED_LEAF_FIELDS = ("rotation", "compute_hint")
SIDECAR_CONFIG_NAMES = ("quantization_config.json", "quantization_config.json.zst", "quantization_config.json.gz")
SIDECAR_COMPRESSIONS = ("none", "gzip", "zstd")
SIDECAR_NAME_BY_COMPRESSION = MappingProxyType({
    "none": SIDECAR_CONFIG_NAMES[0], "gzip": SIDECAR_CONFIG_NAMES[2], "zstd": SIDECAR_CONFIG_NAMES[1],
})
ALIGN_4K, ALIGN_128, PAD_TENSOR_PREFIX = 4096, 128, "__exl3_pad__."
EMBED_GROUP_DIM, PLE_MAX_DIM, VOCAB_PAD_ROWS, NGRAM_FORMAT_VERSION = 256, 256, 64, "1"
MUL1_RING_FORMAT, MUL1_RING_KIND_EMBED = "mul1_ring", "embed"
MUL1_RING_STREAMED_SUFFIX = "_STREAMED"
LOOKUP_STRUCTURES = ("embed_tokens", "ple")
HOST_BF16_FORMAT = "BF16_HOST"
UMA_HOST_REFUSAL = "BF16_HOST frees 0 B on unified memory, where the GPU and host share one pool"
UNDECLARED_HOST_REFUSAL = "BF16_HOST needs a declared discrete GPU (unified_memory: false)"
# pact_embedding.EMBEDDING_OWNERS, restated here so pqx_spec keeps its import surface; test_mul1_ring_embed pins them equal.
EMBEDDING_LOOKUP_OWNERS = ("model.embed_tokens", "model.language_model.embed_tokens", "embed")
FP16_SUBNORMAL_MIN, FP16_NORMAL_MIN, FP16_MAX = 2.0 ** -24, 2.0 ** -14, 65504.0
COMPAT_STRICT, COMPAT_EXTENDED = "exllamav3-1.7-strict", "extended"
VALID_COMPAT_PROFILES = frozenset({COMPAT_STRICT, COMPAT_EXTENDED})
TRELLIS_SUFFIX, EXT_TRELLIS_SUFFIX, LEGACY_EXT_TRELLIS_SUFFIX = ".trellis", ".ext.trellis", ".trellis_ext"
STRICT_DTYPES = frozenset({"I8", "U8", "I16", "I32", "I64", "F16", "BF16", "F32"})
TORCH_TO_WIRE_DTYPE = {
    "torch.int8": "I8", "torch.uint8": "U8", "torch.int16": "I16", "torch.int32": "I32",
    "torch.int64": "I64", "torch.float16": "F16", "torch.bfloat16": "BF16", "torch.float32": "F32",
    "torch.float8_e4m3fn": "F8_E4M3", "torch.float8_e5m2": "F8_E5M2", "torch.bool": "BOOL", "torch.float64": "F64",
}
_WIDTH = dict(I8=1, U8=1, I16=2, I32=4, I64=8, F16=2, BF16=2, F32=4, BOOL=1, F64=8, F8_E4M3=1, F8_E5M2=1, F8_E8M0=1)
RESERVED_MUST_UNDERSTAND_TOKENS = frozenset({
    "per_expert_mixed_k", "split_gate_up_k", "extended_half_rates", "period16_mask",
    "custom_rotation", "native_fp8_fp4", "bf16_scales", "pad_tensors",
})
DAY1_SUPPORTED_TOKENS = frozenset({"pad_tensors"})
EXTENDED_MOE_SUPPORTED_TOKENS = DAY1_SUPPORTED_TOKENS | frozenset({"per_expert_mixed_k"})
EXTENDED_SUPPORTED_TOKENS = EXTENDED_MOE_SUPPORTED_TOKENS | frozenset({
    "extended_half_rates", "period16_mask", "custom_rotation", "bf16_scales",
})
STRICT_K2_RATES = tuple(round(2 * k) for k in STRICT_RATES)
EXTENDED_K2_RATES = tuple(round(2 * k) for k in EXTENDED_HALF_RATES)
STRICT_Q256_RATES = tuple(int(k * Q256_UNIT) for k in STRICT_RATES)
RAW_PASSTHROUGH_Q256 = 16 * Q256_UNIT
DEFAULT_EXL3_ROTATION = MappingProxyType(dict(kind="hadamard", block_size=128, sides="in_out", scale_dtype="fp16"))
R_IN_ONLY = MappingProxyType(dict(DEFAULT_EXL3_ROTATION, sides="in_only"))
DEFAULT_NATIVE_ROTATION = MappingProxyType(dict(kind="none", block_size=0, sides="none", scale_dtype="none"))
_NATIVE = ("fp8_e4m3",)
_SIDECAR = "ngram_embedding.safetensors"
_RING_SIDECAR = re.compile(r"ngram_embedding(?:-[A-Za-z0-9_.-]+)?\.safetensors")
_MOE_PROJ_ALIAS = {"gate": "gate", "gate_proj": "gate", "w1": "gate", "up": "up", "up_proj": "up", "w3": "up",
                   "down": "down", "down_proj": "down", "w2": "down"}
_MOE_LEAF_PROJ_ALIAS = {"gate_proj": "gate", "w1": "gate", "up_proj": "up", "w3": "up",
                        "down_proj": "down", "w2": "down"}
_ANY_EXPERT_LEAF_RE = re.compile(r"((?:.*\.)?experts)\.([0-9]+)\.(.*)")
_ROUTED_NAME_RE = re.compile(r"(?:^|\.)\d+\.(?:gate|up|down|w1|w2|w3)(?:_proj)?$")

def check_mul1_ring_rate(k):
    if type(k) is not int or k not in STRICT_INT_RATES:
        raise ValueError("mul1_ring K must be an integer in [1, 8]")


def format_mul1_ring_name(k: int, *, streamed=False) -> str:
    check_mul1_ring_rate(k)
    _wire_ok(type(streamed) is bool, "mul1_ring streamed")
    return f"MUL1_RING_K{k}" + (MUL1_RING_STREAMED_SUFFIX if streamed else "")


def is_mul1_ring_format_name(name: object) -> bool:
    return isinstance(name, str) and re.fullmatch(r"MUL1_RING_K[1-8]", name) is not None


def parse_mul1_ring_format_name(name: str) -> int:
    if not is_mul1_ring_format_name(name):
        raise ValueError(f"invalid mul1_ring format {name!r}")
    return int(name[-1])


def is_mul1_ring_streamed_format_name(name: object) -> bool:
    return (isinstance(name, str) and name.endswith(MUL1_RING_STREAMED_SUFFIX)
            and is_mul1_ring_format_name(name.removesuffix(MUL1_RING_STREAMED_SUFFIX)))


def is_mul1_ring_ple_format_name(name: object) -> bool:
    return is_mul1_ring_format_name(name) or is_mul1_ring_streamed_format_name(name)


def parse_mul1_ring_ple_format_name(name: str) -> tuple[int, bool]:
    if not is_mul1_ring_ple_format_name(name):
        raise ValueError(f"invalid mul1_ring PLE format {name!r}")
    return parse_mul1_ring_format_name(name.removesuffix(MUL1_RING_STREAMED_SUFFIX)), name.endswith(MUL1_RING_STREAMED_SUFFIX)


def is_ring_sidecar(name) -> bool:
    """A ring table file: the PLE sidecar or ``ngram_embedding-<table>.safetensors``. Never in the model index."""
    return type(name) is str and _RING_SIDECAR.fullmatch(name) is not None and ".." not in name

def _load_zstd():
    try:
        from compression import zstd
    except ImportError:
        try:
            import zstandard as zstd
        except ImportError as exc:
            raise ImportError("zstd sidecar support requires Python 3.14+ compression.zstd or zstandard") from exc
    return zstd

def require_sidecar_compression(compression: str) -> str:
    _wire_ok(type(compression) is str and compression in SIDECAR_COMPRESSIONS, "sidecar_compression")
    if compression == "zstd":
        _load_zstd()
    return compression

def compress_pqx_sidecar(payload: bytes, compression: str) -> bytes:
    if require_sidecar_compression(compression) == "zstd":
        zstd = _load_zstd()
        return zstd.compress(payload) if hasattr(zstd, "compress") else zstd.ZstdCompressor().compress(payload)
    return gzip.compress(payload, mtime=0) if compression == "gzip" else payload

def _json_number(value):
    if type(value) is list:
        return [_json_number(v) for v in value]
    return float(value) if type(value) is Decimal else value


def _unique_json_object(pairs):
    data = {}
    for key, value in pairs:
        _wire_ok(key not in data, f"duplicate JSON key {key!r}")
        if key == "bits_per_weight" and type(value) is Decimal:
            _wire_ok(value == float(value), "inexact bits_per_weight")
        data[key] = _json_number(value)
    return data

def _reject_json_constant(value):
    raise ValueError(f"invalid JSON constant {value}")

def _check_zstd_frames(raw, zstd):
    """The zstandard stream reader can return EOF inside a frame. Check RFC 8878 block boundaries."""
    fd, pos = raw.fileno(), 0
    size = os.fstat(fd).st_size
    while pos < size:
        header = os.pread(fd, 18, pos)
        if 0x184D2A50 <= int.from_bytes(header[:4], "little") <= 0x184D2A5F:  # Skippable frame.
            pos += 8 + int.from_bytes(header[4:8], "little")
            continue
        checksum = zstd.get_frame_parameters(header).has_checksum
        pos += zstd.frame_header_size(header)
        while True:
            block = os.pread(fd, 3, pos)
            _wire_ok(len(block) == 3, "truncated zstd block")
            flags = int.from_bytes(block, "little")
            pos += 3 + (1 if flags & 6 == 2 else flags >> 3)  # A run-length block stores one byte.
            if flags & 1:
                break
        if checksum:
            pos += 4
    _wire_ok(pos == size, "truncated zstd frame")

def read_pqx_metadata(path, *, max_bytes=MAX_METADATA_BYTES, _dir_fd=None) -> dict:
    """Read one regular JSON file. The limit applies to decoded bytes."""
    _wire_ok(type(max_bytes) is int and max_bytes > 0, "max_bytes")
    name = os.path.basename(os.fspath(path))
    _wire_ok(name.endswith((".json", ".json.gz", ".json.zst")), f"metadata file {name}")
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | getattr(os, "O_CLOEXEC", 0)
    errors = (OSError, UnicodeDecodeError, json.JSONDecodeError, EOFError, zlib.error)
    try:
        with open(path, "rb", opener=lambda p, _: os.open(p, flags, dir_fd=_dir_fd)) as raw:
            _wire_ok(stat.S_ISREG(os.fstat(raw.fileno()).st_mode), f"metadata file {name}")
            stream, fallback = raw, False
            if name.endswith(".gz"):
                stream = gzip.open(raw, "rb")
            elif name.endswith(".zst"):
                zstd = _load_zstd()
                errors += (zstd.ZstdError,)
                fallback = not hasattr(zstd, "ZstdFile")
                stream = (zstd.ZstdDecompressor().stream_reader(raw, read_across_frames=True, closefd=False)
                          if fallback else zstd.open(raw, "rb"))
            buf = bytearray()
            with stream:
                while chunk := stream.read(min(65536, max_bytes + 1 - len(buf))):
                    buf.extend(chunk)
                    _wire_ok(len(buf) <= max_bytes, f"{name} exceeds metadata limit of {max_bytes} bytes")
            if fallback:
                _check_zstd_frames(raw, zstd)
        data = json.loads(buf.decode("utf-8"), object_pairs_hook=_unique_json_object, parse_constant=_reject_json_constant,
                          parse_float=Decimal if name in SIDECAR_CONFIG_NAMES else float)
    except errors as exc:
        raise ValueError(f"invalid PQX metadata {name}: {exc}") from exc
    _wire_ok(isinstance(data, dict), "metadata root")
    return data

@contextmanager
def _pqx_sidecar(directory):
    try:
        fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            found = {}
            for name in SIDECAR_CONFIG_NAMES:
                try:
                    found[name] = os.lstat(name, dir_fd=fd)
                except FileNotFoundError:
                    pass
            if len(found) != 1:
                reason = "multiple" if found else "missing"
                raise ValueError(f"{directory}: {reason} quantization_config sidecar files")
            name, = found
            _wire_ok(stat.S_ISREG(found[name].st_mode), f"sidecar {name}")
            yield fd, name
        finally:
            os.close(fd)
    except OSError as exc:
        raise ValueError(f"invalid PQX sidecar directory {directory}") from exc

def find_pqx_sidecar(directory) -> "Path":
    from pathlib import Path

    with _pqx_sidecar(directory) as (_, name):
        return Path(directory) / name

def read_pqx_sidecar(directory, *, max_bytes=MAX_METADATA_BYTES) -> dict:
    with _pqx_sidecar(directory) as (fd, name):
        data = read_pqx_metadata(name, max_bytes=max_bytes, _dir_fd=fd)
    _wire_ok(name == SIDECAR_CONFIG_NAMES[0] or data.get("compat_profile") in (COMPAT_EXTENDED, "pqx-1.0", "pqx-1.1"),
             "compressed sidecar requires extended or pqx-1.0 or pqx-1.1 profile")
    return data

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


def _padded(in_features, out_features):
    _wire_dims(in_features, out_features)
    return tuple(-(-d // PAD_TO) * PAD_TO for d in (in_features, out_features))

def exl3_linear_bytes(in_features, out_features, rate, *, has_bias=False, allow_half_bits=True,
                      allow_extended_half_rates=False):
    k = validate_exl3_rate(rate, allow_half_bits=allow_half_bits, allow_extended=allow_extended_half_rates)
    return trellis_linear_bytes(in_features, out_features, int(TILE * k), has_bias=has_bias)

def trellis_linear_bytes(in_features, out_features, tile_words, *, has_bias=False) -> LinearBytes:
    i, o = _padded(in_features, out_features)
    _wire_ok(type(tile_words) is int and tile_words in EXTENDED_RATES_Q16, "tile_words")
    _wire_ok(type(has_bias) is bool, "has_bias")
    shape = (i // TILE, o // TILE, tile_words)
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

def pqx_embedding_bytes(vocab_size, hidden_size, *, mode="resident", bits=None):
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


def embedding_scopes(cfg):
    text = cfg.get("text_config")
    return (cfg, text) if isinstance(text, dict) else (cfg,)


def ring_embedding_shapes(leaf, meta, v, h):
    """The two physical planes of an explicit mul1_ring embedding."""
    logical = meta.get("logical_shape", [v, h])
    _wire_ok(logical == [v, h] and all(type(d) is int for d in logical) and h % EMBED_GROUP_DIM == 0,
             f"{leaf} mul1_ring logical_shape")
    _wire_ok(meta.get("ring_kind", MUL1_RING_KIND_EMBED) == MUL1_RING_KIND_EMBED
             and meta.get("codebook", CODEBOOK) == CODEBOOK, f"{leaf} ring_kind or codebook")
    price = pqx_embedding_bytes(v, h, mode="trellis", bits=meta.get("bits_per_weight"))
    return {"trellis": ("I16", list(price.trellis_shape)), "signs": ("F16", list(price.signs_shape))}


@dataclass(frozen=True)
class NgramBytes:
    row_words: int
    row_bytes: int
    disk_bytes: int
    resident_bytes: int

def pqx_ngram_bytes(rows, dim, bits, *, streamed=True):
    """Price the ring table only. Head and layer metadata depend on the architecture."""
    _wire_dims(rows, dim, bits)
    _wire_ok(dim <= PLE_MAX_DIM and dim % TILE == 0 and bits in STRICT_INT_RATES and type(streamed) is bool, "PLE")
    words = 1 + dim * bits // TILE
    size = rows * words * 2
    return NgramBytes(words, words * 2, size, 0 if streamed else size)


def pqx_vocab_partition_rows(rows, ranks=1, *, require=_wire_ok):
    """vLLM VocabParallelEmbedding pads vocab_size to 64 rows before TP sharding."""
    _wire_dims(rows, ranks)
    padded = -(-rows // VOCAB_PAD_ROWS) * VOCAB_PAD_ROWS
    require(padded % ranks == 0, "uneven PQX vocabulary partition")
    return padded // ranks


def check_lookup_format(structure, fmt, unified_memory, *, tied=False, require=_wire_ok):
    """One format policy for menu construction, pricing, binding and replay."""
    require(type(unified_memory) is bool or unified_memory is None, "unified_memory must be boolean or absent")
    require(type(tied) is bool, "tie_word_embeddings must be boolean")
    if fmt == HOST_BF16_FORMAT:
        require(unified_memory is False, UMA_HOST_REFUSAL if unified_memory is True else UNDECLARED_HOST_REFUSAL)
        require(not tied, "BF16_HOST requires tie_word_embeddings=false")
    elif fmt != "BF16":
        embed = structure == "embed_tokens"
        require(is_mul1_ring_format_name(fmt) if embed else is_mul1_ring_ple_format_name(fmt),
                f"unsupported {structure} format {fmt!r}")
        require(not tied, "mul1_ring requires tie_word_embeddings=false")


def pqx_lookup_bytes(name, unit, fmt, unified_memory, *, tp_ranks=1, require=_wire_ok):
    """Price disk bytes of the whole table and per-rank device resident bytes (64-row padded for embed_tokens)."""
    rows, dim = unit["out_features"], unit["in_features"]
    _wire_dims(rows, dim)
    kind, axis = unit["structure"], unit.get("tp_axis", "replicated")
    require(kind in LOOKUP_STRUCTURES and not unit.get("has_bias", False) and not unit.get("bias_bytes"),
            f"{name}: expected a lookup without bias")
    check_lookup_format(kind, fmt, unified_memory, tied=unit.get("tied", False), require=require)
    streamed = unit.get("streamed", False)
    require(type(streamed) is bool, f"{name}: invalid streamed flag")
    host = fmt == HOST_BF16_FORMAT
    if kind == "embed_tokens":
        require(name in EMBEDDING_LOOKUP_OWNERS and not streamed, f"{name}: invalid embed_tokens owner or streaming")
        require(axis in ("column", "replicated"), f"{name}: invalid embed_tokens tp_axis")
        if is_mul1_ring_format_name(fmt):
            require(dim % EMBED_GROUP_DIM == 0, f"{name}: embed_tokens requires H % 256 == 0")
            k = parse_mul1_ring_format_name(fmt)
            disk = pqx_embedding_bytes(rows, dim, mode="trellis", bits=k)
            shard_rows = pqx_vocab_partition_rows(rows, tp_ranks, require=require)
            res = pqx_embedding_bytes(shard_rows, dim, mode="trellis", bits=k).resident_bytes
            return EmbeddingBytes(disk.disk_bytes, res, disk.trellis_shape, disk.signs_shape,
                                  disk.trellis_bytes, disk.signs_bytes)
        disk = pqx_embedding_bytes(rows, dim, mode="streamed" if host else "resident")
        if host:
            return disk
        shard_rows = pqx_vocab_partition_rows(rows, tp_ranks, require=require)
        res = pqx_embedding_bytes(shard_rows, dim, mode="resident").resident_bytes
        return EmbeddingBytes(disk.disk_bytes, res)
    require(axis == "replicated", f"{name}: ple must be replicated")
    require(dim <= PLE_MAX_DIM and dim % TILE == 0, f"{name}: invalid PLE dimension")
    if is_mul1_ring_ple_format_name(fmt):
        k, offload = parse_mul1_ring_ple_format_name(fmt)
        return pqx_ngram_bytes(rows, dim, k, streamed=streamed or offload)
    return pqx_embedding_bytes(rows, dim, mode="streamed" if host or streamed else "resident")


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
    if lo > hi or not math.isfinite(lo):
        return Fp16Balance(False, None, "bf16")
    raw = math.sqrt(v_max) / math.sqrt(u_max)
    alpha = min(max(raw, lo), hi)
    if not math.isfinite(alpha) or alpha <= 0:
        alpha = lo
    return Fp16Balance(True, alpha, "fp16")

def compute_hint_for(k, leaf) -> dict[str, str]:
    _wire_ok(type(k) in (int, float) and math.isfinite(k) and type(leaf) is str and leaf, "compute_hint inputs")
    lm_head = leaf.rsplit(".", 1)[-1] == "lm_head"
    return {"prefill_activation": "int8" if k <= INT8_PREFILL_MAX_K and not lm_head else "fp16"}

def validate_compute_hint(hint, *, strict_values=False) -> dict[str, str]:
    allowed = {"prefill_activation": ("auto", "int8", "fp16", "fp8", "bf16"),
               "decode_activation": ("auto", "int8", "fp16"), "out_dtype": ("auto", "fp16", "bf16", "fp32")}
    valid = {k: v for k, v in hint.items() if v in allowed.get(k, ())}
    _wire_ok(not strict_values or valid == hint, "compute_hint")
    return valid

def _rotation(default, override, *, trellis=False):
    _wire_ok(isinstance(override, Mapping), "rotation")
    rot = {**default, **override}
    kind, size = rot["kind"], rot["block_size"]
    _wire_ok(rot.keys() == default.keys() and kind in ("none", "hadamard", "orthogonal", "dct")
             and type(size) is int and size in ((0,) if kind == "none" else (64, 128, 256, 512))
             and rot["sides"] in ("none", "in_only", "out_only", "in_out")
             and (kind == "none") == (rot["sides"] == "none")
             and rot["scale_dtype"] in ("none", "fp16", "bf16")
             and (not trellis or rot["scale_dtype"] != "none"), "rotation")
    return rot

def _normalize_rotation_items(rotation, *, scale_dtype=None) -> tuple[tuple[str, object], ...]:
    if rotation is None:
        rotation = {}
    elif isinstance(rotation, (tuple, list)):
        _wire_ok(all(isinstance(p, (tuple, list)) and len(p) == 2 and type(p[0]) is str for p in rotation),
                 "rotation items")
        items = dict(rotation)
        _wire_ok(len(items) == len(rotation), "duplicate rotation field")
        rotation = items
    rot = _rotation(DEFAULT_EXL3_ROTATION, rotation, trellis=True)
    if scale_dtype is not None:
        _wire_ok(scale_dtype in ("fp16", "bf16") and rotation.get("scale_dtype", scale_dtype) == scale_dtype,
                 "rotation scale_dtype")
        rot["scale_dtype"] = scale_dtype
    return tuple(sorted(rot.items()))

def _trellis_rotation_default(defaults) -> tuple[dict, str]:
    key = "trellis" if "trellis" in defaults else "exl3"
    default = _rotation(DEFAULT_EXL3_ROTATION, defaults.get(key, {}), trellis=True)
    if key == "trellis" and "exl3" in defaults:
        _wire_ok(default == _rotation(DEFAULT_EXL3_ROTATION, defaults["exl3"], trellis=True),
                 "conflicting rotation_defaults")
    return default, key

def canonical_period16_mask(rate) -> int:
    return resolve_extended_rate(rate).mask

def trellis_tensor_suffix(quant_format, *, mixed_cohort=False) -> str:
    _wire_ok(type(mixed_cohort) is bool, "mixed_cohort")
    _wire_ok(quant_format in (*STRICT_FORMATS, EXTENDED_FORMAT), f"quant_format {quant_format!r}")
    return EXT_TRELLIS_SUFFIX if quant_format == EXTENDED_FORMAT or mixed_cohort else TRELLIS_SUFFIX

def validate_trellis_leaf_name(leaf):
    _wire_ok(type(leaf) is str and leaf and leaf != "ext" and not leaf.startswith(PAD_TENSOR_PREFIX),
             f"reserved leaf {leaf!r}")
    _wire_ok(not leaf.endswith(".ext"), f"{leaf} cannot end with .ext")


@dataclass(frozen=True)
class ExtendedEncodeDescriptor:
    quant_format: str
    ka: int
    period16_mask: int
    rotation: tuple[tuple[str, object], ...]
    scale_dtype: str

    def __post_init__(self):
        _wire_ok(self.quant_format in (*STRICT_FORMATS, EXTENDED_FORMAT), "quant_format")
        _wire_ok(self.scale_dtype in ("fp16", "bf16"), "scale_dtype")
        rate = self.resolved
        object.__setattr__(self, "rotation", _normalize_rotation_items(self.rotation, scale_dtype=self.scale_dtype))
        _wire_ok(self.quant_format == EXTENDED_FORMAT or self.is_strict, f"rate {rate.k} or rotation needs {EXTENDED_FORMAT}")

    @classmethod
    def from_params(cls, rate, *, quant_format=CODEBOOK, period16_mask=None, ka=None, rotation=None,
                    scale_dtype=None) -> "ExtendedEncodeDescriptor":
        r = resolve_extended_rate(rate, period16_mask, ka=ka)
        items = _normalize_rotation_items(rotation, scale_dtype=scale_dtype)
        return cls(quant_format, r.ka, r.mask, items, dict(items)["scale_dtype"])

    def check_fields(self, fields):
        """Check explicit encoder or allocation fields against this descriptor."""
        for name in ("quant_format", "rate", "bits_per_weight", "ka", "period16_mask", "tile_words", "scale_dtype"):
            if name in fields:
                want = self.rate if name == "bits_per_weight" else getattr(self, name)
                _wire_ok(type(fields[name]) is type(want) and fields[name] == want, f"descriptor {name}")
        if "rotation" in fields:
            rot = fields["rotation"]
            _wire_ok(rot is not None, "descriptor rotation")
            if isinstance(rot, Mapping):
                rot = _rotation(self.rotation_dict, rot, trellis=True)
            _wire_ok(_normalize_rotation_items(rot) == self.rotation, "descriptor rotation")

    @property
    def resolved(self) -> ResolvedRate:
        return ResolvedRate(self.ka, self.period16_mask)

    @property
    def tile_words(self) -> int:
        return self.resolved.words

    @property
    def rate(self) -> int | float:
        return self.resolved.k

    @property
    def rotation_dict(self) -> dict:
        return dict(self.rotation)

    @property
    def is_strict(self) -> bool:
        return self.resolved.strict and self.rotation_dict == DEFAULT_EXL3_ROTATION and self.scale_dtype == "fp16"

    @property
    def suffix(self) -> str:
        return trellis_tensor_suffix(self.quant_format)


def extended_leaf_tokens(fmt, k, mask=None, rotation=None, *, ka=None) -> frozenset[str]:
    r = resolve_extended_rate(k, mask, ka=ka)
    rot = _rotation(DEFAULT_EXL3_ROTATION, {} if rotation is None else rotation, trellis=True)
    if fmt in STRICT_FORMATS:
        _wire_ok(r.strict and rot == DEFAULT_EXL3_ROTATION, f"{fmt} leaf requires quant_format {EXTENDED_FORMAT!r}")
        return frozenset()
    _wire_ok(fmt == EXTENDED_FORMAT, f"quant_format {fmt!r}")
    tokens = set()
    if r.mask == HALF_MASK and r.k in EXTENDED_HALF_RATES:
        tokens.add("extended_half_rates")
    elif not r.strict:
        tokens.add("period16_mask")
    if rot != DEFAULT_EXL3_ROTATION:
        tokens.add("custom_rotation")
    if rot["scale_dtype"] == "bf16":
        tokens.add("bf16_scales")
    return frozenset(tokens)

def _leaf_rate(meta):
    r = resolve_extended_rate(meta["bits_per_weight"], meta.get("period16_mask"), ka=meta.get("ka"))
    if "tile_words" in meta:
        _wire_ok(type(meta["tile_words"]) is int and meta["tile_words"] == r.words, "tile_words")
    return r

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
    from_leaf = role is None
    if from_leaf:
        if match is None:
            return None
        role = match.groups()
    _wire_ok(isinstance(role, (tuple, list)) and len(role) == 3, f"{leaf} moe_role")
    layer, expert, proj_raw = role
    _wire_ok(type(layer) is str and layer, f"{leaf} moe_role")
    aliases = _MOE_LEAF_PROJ_ALIAS if from_leaf else _MOE_PROJ_ALIAS
    proj = aliases.get(proj_raw) if type(proj_raw) is str else None
    _wire_ok(proj is not None, f"{leaf} unrecognized MoE projection {proj_raw!r}")
    return layer, _canonical_expert_id(expert), proj

def resolve_cohort_capabilities(compat_profile, must_understand=(), *,
                                allow_per_expert_mixed=None, allow_split_gate_up=None) -> tuple[bool, bool]:
    _wire_ok(type(compat_profile) is str and compat_profile in VALID_COMPAT_PROFILES, "compat_profile")
    validate_must_understand(must_understand, (), supported=RESERVED_MUST_UNDERSTAND_TOKENS | {URTQ1_QUARTER_RATES_TOKEN, MXL1_TOKEN})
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
    if gated and any("gate" in r and "up" in r and r["gate"] != r["up"] for r in experts.values()):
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
    tokens_in = frozenset(must_understand)
    ext_half_ok = "extended_half_rates" in tokens_in
    period16_ok = "period16_mask" in tokens_in
    for k in assignments.values():
        if period16_ok:
            _wire_ok(type(k) is int and 1 <= k <= 8 or allow_half_bits and type(k) is float
                     and math.isfinite(k) and 1 < k < 8 and k != int(k) and (TILE * k).is_integer(), f"rate {k!r}")
        else:
            validate_exl3_rate(k, allow_half_bits=allow_half_bits, allow_extended=ext_half_ok)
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
    default_rot, _ = _trellis_rotation_default(defaults)
    tokens, assignments, trellis_leaves = set(), {}, []
    _wire_ok(type(pad_tensors) is bool and type(gated) is bool, "pad_tensors or gated")
    if pad_tensors or any(key.startswith(PAD_TENSOR_PREFIX) for key in tensor_keys):
        tokens.add("pad_tensors")
    for leaf, meta in tensor_storage.items():
        fmt = meta.get("quant_format")
        if fmt in (None, "fp16", "bf16", MUL1_RING_FORMAT):
            continue
        if fmt in _NATIVE:
            default = _rotation(DEFAULT_NATIVE_ROTATION, defaults.get("native", {}))
            rot = _rotation(default, meta.get("rotation", {}))
            if rot != DEFAULT_NATIVE_ROTATION:
                tokens.add("custom_rotation")
            if rot["scale_dtype"] == "bf16":
                tokens.add("bf16_scales")
            tokens.add("native_fp8_fp4")
            continue
        _wire_ok(fmt in (*STRICT_FORMATS, EXTENDED_FORMAT), f"{leaf} quant_format")
        validate_trellis_leaf_name(leaf)
        rot = _rotation(default_rot, meta.get("rotation", {}), trellis=True)
        r = _leaf_rate(meta)
        tokens |= extended_leaf_tokens(fmt, r.k, r.mask, rot, ka=r.ka)
        role = resolve_moe_expert_role(leaf, expected_leaves.get(leaf) if expected_leaves else None)
        if role is not None:
            _wire_ok(role not in assignments, f"{leaf} duplicate MoE projection")
            assignments[role] = r.k
        trellis_leaves.append((leaf, meta, fmt, r.k, rot, r.mask, role))
    cohort_tokens, _, mixed_cohorts = moe_cohort_tokens(assignments, gated)
    tokens.update(cohort_tokens)
    for leaf, meta, fmt, _, _, _, role in trellis_leaves:
        in_mixed = role is not None and (role[0], role[2]) in mixed_cohorts
        suffix = trellis_tensor_suffix(fmt, mixed_cohort=in_mixed)
        if "stored_tensors" in meta:
            present = {leaf + TRELLIS_SUFFIX, leaf + EXT_TRELLIS_SUFFIX, leaf + LEGACY_EXT_TRELLIS_SUFFIX}
            _wire_ok(present & meta["stored_tensors"].keys() == {leaf + suffix}, leaf + suffix)
    return frozenset(tokens)

def validate_must_understand(declared, required, *, supported=RESERVED_MUST_UNDERSTAND_TOKENS):
    _wire_ok(isinstance(declared, (list, tuple, set, frozenset)) and all(type(t) is str for t in declared)
             and set(required) <= set(declared) <= supported, f"must_understand {declared!r}, required {sorted(required)}")


class MalformedPqxCheckpointError(ValueError):
    """The checkpoint cannot represent a valid strict or extended model."""

def owning_leaf(key, leaves):
    """Match an exact tensor leaf or the longest enclosing module path."""
    spec = leaves.get(key) if isinstance(leaves, dict) else None
    if isinstance(spec, dict) and spec.get("kind") == "tensor":
        return key
    head = key
    while "." in head:
        head = head.rpartition(".")[0]
        if head in leaves:
            cand = leaves[head] if isinstance(leaves, dict) else None
            if not (isinstance(cand, dict) and cand.get("kind") == "tensor"):
                return head
    return None

def _physical(shards, index):
    tensors, files, pads, total = {}, {}, set(), 0
    for file, shard in shards.items():
        length, size, ring = shard["header_len"], shard["data_size"], is_ring_sidecar(file)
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
                _wire_ok(not ring and dtype == "U8" and len(shape) == 1, key)
                pads.add(key)
            if not ring:
                files[key] = file
        _wire_ok(cursor == size, f"{file} data size")
        total += 0 if ring else size
    _wire_ok(files and (index is not None or (set(shards) == {"model.safetensors"} and not pads)), "model index")
    if index is not None:
        n = index["metadata"]["total_size"]
        _wire_ok(type(n) is int and n == total and index["weight_map"] == files, "model index")
    return tensors, files, pads

def _ple_shapes(leaf, spec, shard):
    """A ``mul1_ring`` table is a PLE ring without the PLE head and layer tensors."""
    md, rows, dim = shard["__metadata__"], spec["rows"], spec["dim"]
    bits, chunk = int(md["K"]), int(md["shard_rows"])
    _wire_dims(chunk)
    price = pqx_ngram_bytes(rows, dim, bits)
    required = dict(format="exl3_ngram_trellis", version=NGRAM_FORMAT_VERSION, codebook=CODEBOOK,
                    K=str(bits), rows=str(rows), row_dim=str(dim), shard_rows=str(chunk), source="")
    _wire_ok(required.items() <= md.items(), "PLE metadata")
    shapes = {}
    if spec["kind"] == "ple":
        heads, layers = spec["heads"], spec["layers"]
        _wire_dims(heads, layers)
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

def unit_allows_half_bits(unit, name, *, native=False, require=_wire_ok):
    """Whether a unit takes packed half rates or, with ``native``, the half rates of URTQ1. The first implies the second, and
    ``q_half_bits: false`` forbids both."""
    q, a, n = unit.get("q_half_bits", True), unit.get("allow_half_bits", True), unit.get("native_half_bits", False)
    require(type(q) is bool and type(a) is bool and type(n) is bool, f"{name}: invalid PQX half-bit flag")
    require("q_half_bits" not in unit or "allow_half_bits" not in unit or q == a,
            f"{name}: allow_half_bits disagrees with q_half_bits")
    return q and (a or native and n)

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
    if spec.get("kind") in ("ple", "mul1_ring"):
        _wire_ok(fmt is None, f"{leaf} quant_format")
        sidecar = spec.get("sidecar", _SIDECAR)
        _wire_ok(is_ring_sidecar(sidecar), f"{leaf} sidecar")
        if spec["kind"] != "ple" or sidecar != _SIDECAR:
            errors.append(f"{leaf}: {spec['kind']} table in {sidecar}")
        return _ple_shapes(leaf, spec, shards[sidecar])
    if fmt in (None, MUL1_RING_FORMAT) and spec.get("kind") == "embed_tokens":
        v, h = spec["vocab_size"], spec["hidden_size"]
        if fmt == MUL1_RING_FORMAT:
            _wire_ok(entries.keys() == {"trellis", "signs"}, f"{leaf} mul1_ring tensor set")
            return ring_embedding_shapes(leaf, meta, v, h)
        if "trellis" not in entries:
            return {"weight": (None, [v, h])}
        bits = (entries["trellis"]["shape"][1] // -(-h // EMBED_GROUP_DIM) - 1) // TILE
        _wire_ok(type(meta.get("bits_per_weight", bits)) is int and meta.get("bits_per_weight", bits) == bits, leaf)
        price = pqx_embedding_bytes(v, h, mode="trellis", bits=bits)
        return {"trellis": ("I16", list(price.trellis_shape)), "signs": ("F16", list(price.signs_shape))}
    if fmt in _NATIVE:
        return _native_shapes(spec, meta, entries, defaults)
    if fmt not in (*STRICT_FORMATS, EXTENDED_FORMAT):
        if fmt:
            errors.append(f"{leaf}: quant_format {fmt}")
        shape = spec["shape"] if "shape" in spec else [spec["out_f"], spec["in_f"]]
        tag = {"fp16": "F16", "bf16": "BF16", None: None}[fmt]
        return {"weight": (tag, shape)} | ({"bias": (tag, [shape[0]])} if spec.get("has_bias") else {})
    r = _leaf_rate(meta)
    i, o = spec["in_f"], spec["out_f"]
    logical = meta.get("logical_shape", [i, o])
    _wire_ok(logical == [i, o] and all(type(d) is int for d in logical), f"{leaf} logical_shape")
    i, o = _padded(i, o)
    half = unit_allows_half_bits(spec, leaf)
    if (spec.get("is_dsv4_attn") or not half) and r.mask:
        errors.append(f"{leaf}: DSV4 attention or q_half_bits=False requires integer K")
    marker = markers[leaf + ".mul1"]
    _wire_ok(type(meta["mul1_multiplier"]) is int and meta["mul1_multiplier"] == MUL1_MULTIPLIER
             and type(marker) is bytes and marker == MUL1_MULTIPLIER.to_bytes(4, "little"), leaf + ".mul1")
    suffix = "ext.trellis" if "ext.trellis" in entries else "trellis"
    shapes = {suffix: ("I16", [i // TILE, o // TILE, r.words]), "mul1": ("I32", [])}
    default_rot, _ = _trellis_rotation_default(defaults)
    scale = _rotation(default_rot, meta.get("rotation", {}), trellis=True)["scale_dtype"]
    for name, d in (("su", i), ("sv", o)):
        if name in entries:
            _wire_ok(fmt != EXTENDED_FORMAT and scale != "bf16", f"{leaf} packed {name}")
            shapes[name] = "I16", [d // TILE]
        else:
            shapes[name + "h"] = ("BF16" if scale == "bf16" else "F16"), [d]
    if spec.get("has_bias"):
        if fmt == EXTENDED_FORMAT and "bias" in entries:
            bias = entries["bias"]
            dtype = TORCH_TO_WIRE_DTYPE.get(bias["dtype"], bias["dtype"])
            _wire_ok(dtype in ("F16", "BF16") and bias["shape"] in ([o], [spec["out_f"]]), f"{leaf} bias")
            shapes["bias"] = dtype, bias["shape"]
        else:
            shapes["bias"] = "F16", [o]
    return shapes

def _native_shapes(spec, meta, entries, defaults):
    i, o = spec["in_f"], spec["out_f"]
    _wire_dims(i, o)
    rot = {**DEFAULT_NATIVE_ROTATION, **defaults.get("native", {}), **meta.get("rotation", {})}
    is_rot = rot["kind"] != "none"
    shapes = {"ext.weight" if is_rot else "weight": ("F8_E4M3", [o, i])}
    if meta["scale_strategy"] == "channel":
        shapes["weight_scale"] = "F32", [o, 1]
    else:
        _wire_ok(meta["scale_strategy"] == "block" and meta["block_structure"] == [128, 128], "FP8 block")
        _wire_ok("weight_scale" not in entries, "FP8 block forbids weight_scale")
        shapes["weight_scale_inv"] = "F32", [-(-o // 128), -(-i // 128)]
    if is_rot:
        dtype = {"fp16": "F16", "bf16": "BF16"}[rot["scale_dtype"]]
        if rot["sides"] in ("in_only", "in_out"):
            shapes["suh"] = (dtype, [i])
        if rot["sides"] in ("out_only", "in_out"):
            shapes["svh"] = (dtype, [o])
    if "bias" in entries:
        bias_dtype = entries["bias"]["dtype"]
        _wire_ok(bias_dtype in ("F16", "BF16", "F32"), "native bias dtype")
        shapes["bias"] = (bias_dtype, [o])
    return shapes

#: PACT names of the native PQX leaves that the pinned runtime serves, and their wire metadata. BF16 is a plain weight.
NATIVE_LEAF_FORMATS = MappingProxyType({
    "BF16": None,
    "FP8_E4M3": ("fp8_e4m3", {"scale_strategy": "channel"}),
    "FP8_E4M3_BLOCK": ("fp8_e4m3", {"scale_strategy": "block", "block_structure": [128, 128]}),
})


def native_linear_bytes(fmt, in_features, out_features, *, has_bias=False) -> LinearBytes:
    """Bytes of one native or BF16 leaf, summed from the tensor shapes that the validator requires."""
    _wire_ok(fmt in NATIVE_LEAF_FORMATS and type(has_bias) is bool, f"native format {fmt!r}")
    _wire_dims(in_features, out_features)
    if NATIVE_LEAF_FORMATS[fmt] is None:
        shapes = {"weight": ("BF16", [out_features, in_features])}
    else:
        shapes = _native_shapes(dict(in_f=in_features, out_f=out_features), NATIVE_LEAF_FORMATS[fmt][1], {}, {})
    size = sum(_WIDTH[dtype] * math.prod(shape) for dtype, shape in shapes.values())
    bias = 2 * out_features if has_bias else 0
    return LinearBytes(in_features, out_features, (), size, 0, 0, bias, size + bias, size + bias, 0)


def _typed_setting(value):
    """Count and compare unordered JSON objects without equating true, 1 and 1.0."""
    if isinstance(value, dict):
        return dict, frozenset((key, _typed_setting(v)) for key, v in value.items())
    if isinstance(value, list):
        return list, tuple(map(_typed_setting, value))
    _wire_ok(value is None or type(value) in (bool, str, int) or type(value) is float and math.isfinite(value),
             "JSON config value")
    return type(value), value

def _leaf_mapping(data):
    return isinstance(data, dict) and all(isinstance(v, dict) for v in data.values())

def expand_leaf_storage(leaf_defaults, leaf_overrides, leaf_names) -> dict:
    """Expand one independent record per leaf. A format change replaces the entire record."""
    _wire_ok(isinstance(leaf_defaults, dict) and not _PER_LEAF_FIELDS & leaf_defaults.keys(), "leaf_defaults")
    _wire_ok(_leaf_mapping(leaf_overrides), "leaf_overrides")
    _wire_ok(isinstance(leaf_names, Iterable) and not isinstance(leaf_names, str), "leaf names")
    fmt = _typed_setting(leaf_defaults.get("quant_format"))
    storage = {}
    for leaf in leaf_names:
        validate_trellis_leaf_name(leaf)
        override = leaf_overrides.get(leaf, {})
        if "quant_format" in override and _typed_setting(override["quant_format"]) != fmt:
            merged = override
        else:
            merged = leaf_defaults | override
            for key in _MERGED_LEAF_FIELDS:
                if isinstance(leaf_defaults.get(key), dict) and isinstance(override.get(key), dict):
                    merged[key] = leaf_defaults[key] | override[key]
        storage[leaf] = copy.deepcopy(merged)
    _wire_ok(storage and leaf_overrides.keys() <= storage.keys(), "leaf inventory or unknown leaf_overrides")
    return storage

def _modal_setting(values, *, prefer_format=False):
    counts, choices = Counter(), {}
    for value in values:
        key = _typed_setting(value)
        counts[key] += 1
        choices[key] = value

    def rank(key):
        value = choices[key]
        order = json.dumps(value, sort_keys=isinstance(value, (dict, list)))
        return -counts[key], prefer_format and value is None, order

    return choices[min(counts, key=rank)]

def _leaf_defaults(rows, *, nested=False):
    # An override cannot delete a default, so only common fields can move here.
    common = set(rows[0])
    for row in rows:
        common.intersection_update(row)
    if not nested:
        common -= _PER_LEAF_FIELDS
    defaults = {}
    for key in sorted(common):
        values = [row[key] for row in rows]
        if not nested and key in _MERGED_LEAF_FIELDS:
            if all(isinstance(v, dict) for v in values) and (fields := _leaf_defaults(values, nested=True)):
                defaults[key] = fields
        else:
            defaults[key] = _modal_setting(values)
    return defaults

def _leaf_diff(meta, defaults, *, nested=False):
    diff = {}
    for key, value in meta.items():
        if (not nested and key in _MERGED_LEAF_FIELDS and isinstance(value, dict)
                and isinstance(defaults.get(key), dict)):
            if fields := _leaf_diff(value, defaults[key], nested=True):
                diff[key] = fields
        elif key not in defaults or _typed_setting(value) != _typed_setting(defaults[key]):
            diff[key] = value
    return diff

def compact_leaf_storage(storage, *, omit_stored_tensors=True) -> dict:
    """Factor shared fields of the most frequent format into extended sidecar defaults."""
    _wire_ok(_leaf_mapping(storage) and storage, "tensor_storage")
    _wire_ok(type(omit_stored_tensors) is bool, "omit_stored_tensors")
    cleaned = {}
    for leaf, meta in storage.items():
        validate_trellis_leaf_name(leaf)
        cleaned[leaf] = copy.deepcopy({k: v for k, v in meta.items() if not omit_stored_tensors or k != "stored_tensors"})
    mode = _modal_setting((m.get("quant_format") for m in cleaned.values()), prefer_format=True)
    fmt = _typed_setting(mode)
    defaults = _leaf_defaults([m for m in cleaned.values() if _typed_setting(m.get("quant_format")) == fmt])
    overrides = {}
    for leaf in sorted(cleaned):
        meta = cleaned[leaf]
        if _typed_setting(meta.get("quant_format")) != fmt:
            overrides[leaf] = {"quant_format": meta.get("quant_format")} | meta
        elif diff := _leaf_diff(meta, defaults):
            overrides[leaf] = diff
    return dict(leaf_defaults=defaults, leaf_overrides=overrides)

def _pqx_summary(config):
    data = dict(config)
    if "avg_bits" in data:
        _wire_ok("bits" not in data, "duplicate bits")
        data["bits"] = data.pop("avg_bits")
    for key in data.keys() & {"bits", "head_bits", "mtp_bits"}:
        _wire_ok(type(data[key]) in (float, int) and data[key] > 0, key)
    return _typed_setting(data)

def _resolve_stored_tensors(storage, expected, tensors, pads, profile):
    """Derive only omitted inventories. Explicit descriptors must pass all physical checks."""
    owned = {leaf: {} for leaf, meta in storage.items() if "stored_tensors" not in meta}
    if owned:
        _wire_ok(profile == COMPAT_EXTENDED, "strict profile requires stored_tensors")
        for key, (dtype, shape, count) in tensors.items():
            if key not in pads and (leaf := owning_leaf(key, expected)) in owned:
                owned[leaf][key] = dict(dtype=dtype, shape=list(shape), n_bytes=count)
    resolved = dict(storage)
    for leaf, meta in storage.items():
        stored = owned.get(leaf, meta.get("stored_tensors"))
        _wire_ok(_leaf_mapping(stored) and stored, f"{leaf} stored_tensors")
        if leaf in owned:
            resolved[leaf] = meta | {"stored_tensors": stored}
    return resolved

def validate_strict_exllamav3_1_7(cfg, qcfg, shard_headers, marker_bytes_map, arch_info, *,
                                  allow_missing_config_qcfg=False) -> list[str]:
    """Return strict violations. Reject structural errors before classification.

    ``pqx_checkpoint.read_checkpoint_headers`` reads shard files. Supply {filename: {header_len, data_size, tensors,
    __metadata__?}} from physical headers and file sizes, and each .mul1 payload
    as four bytes. arch_info supplies the parsed index, expected_leaves by path
    (in_f, out_f, has_bias, is_dsv4_attn, shape or ring dimensions), fused_groups,
    gated and has_separate_lm_head. No tensor payload other than markers is read.
    With ``allow_missing_config_qcfg`` a cfg without ``quantization_config`` skips the parity check.
    """
    try:
        _wire_ok(isinstance(cfg, dict) and isinstance(qcfg, dict), "config objects")
        if "quantization_config" in cfg:
            config = cfg["quantization_config"]
            _wire_ok(isinstance(config, dict) and not SIDECAR_ONLY_KEYS & config.keys(), "config.json quantization_config")
        summary = dict(qcfg)
        has_ts, has_ld, has_lo = "tensor_storage" in summary, "leaf_defaults" in summary, "leaf_overrides" in summary
        _wire_ok(has_ts != has_ld and not (has_ts and has_lo), "leaf metadata form")
        raw_ts = summary.pop("tensor_storage", None)
        raw_ld = summary.pop("leaf_defaults", None)
        raw_lo = summary.pop("leaf_overrides", {})
        own = _pqx_summary(summary)
        _wire_ok(type(allow_missing_config_qcfg) is bool and (allow_missing_config_qcfg and "quantization_config" not in cfg
                 or _pqx_summary(cfg["quantization_config"]) == own), "config parity")
        _wire_ok(qcfg["format_version"] == FORMAT_VERSION and qcfg["compat_profile"] in VALID_COMPAT_PROFILES
                 and qcfg["quant_method"] == LEGACY_QUANT_METHOD and qcfg["codebook"] == CODEBOOK, "format or profile")
        profile, expected = qcfg["compat_profile"], arch_info["expected_leaves"]
        if has_ld:
            _wire_ok(profile == COMPAT_EXTENDED, "leaf_defaults requires extended profile")
            storage = expand_leaf_storage(raw_ld, raw_lo, expected.keys())
        else:
            _wire_ok(_leaf_mapping(raw_ts) and raw_ts, "tensor_storage")
            storage = raw_ts
        _wire_ok(storage.keys() == expected.keys(), "leaf inventory")
        tensors, indexed, pads = _physical(shard_headers, arch_info.get("index"))
        resolved_storage = _resolve_stored_tensors(storage, expected, tensors, pads, profile)
        defaults = qcfg.get("rotation_defaults", {})
        pad = qcfg.get("shard_alignment", {}).get("pad_tensors", False)
        required = derive_required_must_understand(resolved_storage, rotation_defaults=defaults, tensor_keys=tensors,
                                                  pad_tensors=pad, gated=arch_info.get("gated", True), expected_leaves=expected)
        declared = qcfg["must_understand"]
        _wire_ok(type(declared) is list and (not pads or pad), "extension metadata")
        validate_must_understand(declared, required)
        errors = [f"must_understand: {token}" for token in sorted(declared)]
        default_rot, default_key = _trellis_rotation_default(defaults)
        if default_rot != DEFAULT_EXL3_ROTATION:
            errors.append(f"non-default rotation_defaults.{default_key}")
        ring = any(expected[name].get("kind") == "embed_tokens" and
                   (meta.get("quant_format") == MUL1_RING_FORMAT or name + TRELLIS_SUFFIX in meta["stored_tensors"])
                   for name, meta in resolved_storage.items())
        if (ring or arch_info.get("has_separate_lm_head")) and any(
                scope.get("tie_word_embeddings") is not False for scope in embedding_scopes(cfg)):
            errors.append("tie_word_embeddings must be false")
        for group in arch_info.get("fused_groups", ()):
            _wire_ok(len({resolved_storage[leaf].get("quant_format") for leaf in group}) == 1, "fused codebook")
        used_rings = set()
        for leaf, meta in resolved_storage.items():
            _wire_ok(meta.get("codebook", CODEBOOK) == CODEBOOK, f"{leaf} codebook")
            spec = expected[leaf]
            shapes = _leaf_shapes(leaf, meta, spec, shard_headers, marker_bytes_map, errors, defaults)
            stored = meta["stored_tensors"]
            _wire_ok(stored.keys() == {f"{leaf}.{s}" if s else leaf for s in shapes}, f"{leaf} suffixes")
            if spec.get("kind") in ("ple", "mul1_ring"):
                sidecar = spec.get("sidecar", _SIDECAR)
                _wire_ok(sidecar not in used_rings and shard_headers[sidecar]["tensors"].keys() == stored.keys(),
                         f"{leaf} sidecar {sidecar}")
                used_rings.add(sidecar)
            for suffix, (tag, dims) in shapes.items():
                key = f"{leaf}.{suffix}" if suffix else leaf
                dtype, shape, count = tensors.pop(key)
                desc = stored[key]
                _wire_dims(*desc["shape"], desc["n_bytes"])
                wire = TORCH_TO_WIRE_DTYPE.get(desc["dtype"], desc["dtype"])
                _wire_ok((key in indexed) == (spec.get("kind") not in ("ple", "mul1_ring")) and dtype == wire and tag in (None, dtype)
                         and shape == dims == desc["shape"] and count == desc["n_bytes"], key)
                if dtype not in STRICT_DTYPES:
                    errors.append(f"{key}: {dtype}")
        _wire_ok(tensors.keys() == pads and used_rings == {f for f in shard_headers if is_ring_sidecar(f)},
                 "unclaimed tensors or ring sidecars")
        if not errors:
            if any(m.get("quant_format") == EXTENDED_FORMAT for m in storage.values()):
                errors.append(f"quant_format: {EXTENDED_FORMAT}")
            elif has_ld:
                errors.append("leaf_defaults: extended sidecar")
            elif any("stored_tensors" not in m for m in storage.values()):
                errors.append("stored_tensors: omitted in extended sidecar")
        return errors
    except (KeyError, IndexError, TypeError, AttributeError, ValueError, ArithmeticError) as exc:
        raise MalformedPqxCheckpointError(str(exc)) from exc



FIXED_TABLE_TIERS = ("resident", "local_nvme", "remote_rdma", "host_pinned")
_TABLE_FIELDS = {"raw": ({"disk_bytes"}, set()), "embedding": ({"vocab_size", "hidden_size"}, {"mode", "bits"}),
                 "ngram": ({"rows", "dim", "bits"}, {"streamed"})}


def pqx_declared_ranks(entry, where, *, require=_wire_ok):
    """Check an owner declaration before the schedule supplies its degree."""
    require(not {"rank", "ranks"} <= entry.keys(), f"{where} degree or owners")
    if "rank" not in entry and "ranks" not in entry:
        return None
    ranks = [entry["rank"]] if "rank" in entry else entry["ranks"]
    require(isinstance(ranks, (list, tuple)) and ranks and all(type(r) is int and r >= 0 for r in ranks)
            and len(set(ranks)) == len(ranks), f"{where} owner ranks")
    return tuple(ranks)


def pqx_owner_ranks(entry, degree, where, *, require=_wire_ok):
    """The declared owner ranks of a unit or table, or None. Refuse ranks outside the degree."""
    require(type(degree) is int and degree > 0, f"{where} degree or owners")
    ranks = pqx_declared_ranks(entry, where, require=require)
    require(ranks is None or max(ranks) < degree, f"{where} owner ranks")
    return ranks


def pqx_stage_owners(partition, count=None, head=None, *, require=_wire_ok):
    """Check a stage partition. Return its stages, the stage of each decoder layer and the head stage or None."""
    stages = partition.get("stages") if isinstance(partition, Mapping) and partition.keys() == {"stages"} else None
    require(type(stages) is list and stages, "partition")
    owner, heads = {}, []
    for s, stage in enumerate(stages):
        require(isinstance(stage, Mapping) and stage.keys() <= {"layers", "lm_head", "fixed"} and type(stage.get("layers")) is list
                and stage["layers"] and type(stage.get("lm_head", False)) is bool and type(stage.get("fixed", [])) is list
                and all(type(k) is str for k in stage.get("fixed", [])), f"partition stage {s}")
        for n in stage["layers"]:
            require(type(n) is int and n >= 0 and (count is None or n < count) and n not in owner, f"partition stage layer {n!r}")
            owner[n] = s
        heads += [s] * stage.get("lm_head", False)
    require(count is None or len(owner) == count, "partition: a decoder layer has no stage")
    require(len(heads) <= 1 and (head is None or head == bool(heads)), "partition: the output head needs one stage")
    return stages, owner, heads[0] if heads else None


def pqx_check_partition(partition, units, degree, *, require=_wire_ok):
    """Place the input on stage zero, each layer on its stage and a global PLE on its declared stage."""
    stages, owner, head = pqx_stage_owners(partition, require=require)
    require(len(stages) == degree, "partition degree")
    for name, unit in units.items():
        layer = re.search(r"(?:^|\.)layers\.(\d+)\.", name)
        stage = head if layer is None else owner.get(int(layer[1]))
        if unit.get("structure") == "embed_tokens":
            stage = 0
        elif unit.get("structure") == "ple" and layer is None:
            stage = unit.get("rank")
            require(type(stage) is int and 0 <= stage < degree, f"{name} partition rank")
        require(stage is not None and "ranks" not in unit and type(unit.get("rank")) is int and unit["rank"] == stage,
                f"{name} partition rank")


def _pqx_fixed_table(entry, slot, degree, unified_memory, require):
    """Price one table as (disk bytes, local bytes, owner ranks). A legacy slot without a tier keeps all ranks."""
    require(isinstance(entry, Mapping), f"{slot} table")
    kind, tier = entry.get("kind", slot), entry.get("tier")
    owners = pqx_owner_ranks(entry, degree, f"{kind} table", require=require)
    args = {k: v for k, v in entry.items() if k not in ("kind", "tier", "rank", "ranks", "tensor")}
    require(type(kind) is str and kind in ((slot,) if slot else _TABLE_FIELDS) and type(t := entry.get("tensor", kind)) is str
            and t and (tier in FIXED_TABLE_TIERS or tier is None and slot is not None), f"{kind} table kind or tier")
    need, extra = _TABLE_FIELDS[kind]
    require(need <= args.keys() <= need | extra, f"{kind} table fields")
    if tier is None:
        table = (pqx_embedding_bytes if kind == "embedding" else pqx_ngram_bytes)(**args)
        return table.disk_bytes, table.resident_bytes, owners or range(degree)
    local = tier == "resident"
    # Host spill frees no device bytes on unified memory, so an unknown memory model refuses it.
    require(local == (owners is not None) and (tier != "host_pinned" or unified_memory is False),
            f"{kind} table placement {tier}")
    if kind == "raw":
        require(type(args["disk_bytes"]) is int and args["disk_bytes"] > 0, "raw table bytes")
        return args["disk_bytes"], args["disk_bytes"] if local else 0, owners or ()
    if kind == "embedding":
        mode = "resident" if local else "streamed"
        require(args.get("mode", mode) in (mode, "trellis"), f"embedding mode for {tier}")
        table = pqx_embedding_bytes(**{"mode": mode, **args})
    else:
        require(args.get("streamed", not local) is (not local), f"ngram streaming for {tier}")
        table = pqx_ngram_bytes(**{**args, "streamed": not local})
    return table.disk_bytes, table.resident_bytes if local else 0, owners or ()


def check_lookup_ownership(units, fixed, *, require=_wire_ok):
    """A scheduled lookup cannot also contribute to the fixed payload."""
    kinds = [unit.get("structure") for unit in units.values()]
    require(kinds.count("embed_tokens") <= 1, "at most one embed_tokens unit is allowed")
    if not any(kind in LOOKUP_STRUCTURES for kind in kinds):
        return
    tables = fixed.get("tables", ())
    tensors = []
    for table in tables:
        tensor = table.get("tensor")
        require(isinstance(tensor, str) and bool(tensor),
                "duplicate fixed lookup: every fixed table needs a tensor name beside a scheduled lookup")
        tensors.append(tensor)
    tensor_set = set(tensors)
    embed_tensors = {f"{owner}.weight" for owner in EMBEDDING_LOOKUP_OWNERS} | set(EMBEDDING_LOOKUP_OWNERS)
    for name, unit in units.items():
        if unit.get("structure") == "embed_tokens":
            require("embedding" not in fixed and not any(t.get("kind") == "embedding" for t in tables)
                    and tensor_set.isdisjoint(embed_tensors)
                    and not any(t.endswith(".embed_tokens.weight") for t in tensors),
                    f"{name}: duplicate fixed embedding")
        elif unit.get("structure") == "ple":
            require("ngram" not in fixed and not any(t == name or t.startswith(f"{name}.") for t in tensors),
                    f"{name}: duplicate fixed PLE")


def pqx_fixed_bytes(spec, *, require=_wire_ok):
    """Total fixed wire bytes and device-resident bytes per rank. An offload tier adds wire bytes only."""
    wire, ranks, tables = spec.get("fixed_wire", 0), spec.get("fixed_resident", [0]), spec.get("tables", [])
    uma = spec.get("unified_memory")
    require(isinstance(ranks, (list, tuple)) and ranks and all(type(n) is int and 0 <= n < 2**63 for n in (wire, *ranks))
            and type(tables) is list and (type(uma) is bool or "unified_memory" not in spec), "fixed bytes")
    resident, entries = list(ranks), [*((spec[k], k) for k in ("embedding", "ngram") if k in spec), *((t, None) for t in tables)]
    for entry, slot in entries:
        disk, local, owners = _pqx_fixed_table(entry, slot, len(resident), uma, require)
        wire += disk
        for r in owners:
            resident[r] += local
    names = [entry["tensor"] for entry, _ in entries if "tensor" in entry]
    require(len(set(names)) == len(names) and max(wire, *resident) < 2**63, "fixed bytes total or repeated table tensor")
    return wire, tuple(resident)


def price_row_stores(stores, bits, *, streamed=True) -> dict:
    """Price each ring table. The raw total requires a byte count for every source table."""
    _wire_ok(isinstance(stores, Mapping) and stores and all(type(k) is str and k for k in stores), "row stores")
    rates = bits if isinstance(bits, Mapping) else dict.fromkeys(stores, bits)
    _wire_ok(rates.keys() == stores.keys(), "row store rates")
    tables = {}
    for name in sorted(stores):
        store = stores[name]
        _wire_ok(isinstance(store, Mapping), f"{name} row store")
        rows, dim, rate = store.get("rows"), store.get("dim"), rates[name]
        price = pqx_ngram_bytes(rows, dim, rate, streamed=streamed)
        tables[name] = dict(rows=rows, dim=dim, bits=rate, streamed=streamed, **vars(price))
        if "raw_bytes" in store:
            raw = store["raw_bytes"]
            _wire_ok(type(raw) is int and raw >= 0, f"{name} raw_bytes")
            tables[name]["raw_bytes"] = raw
    return dict(tables=tables, total_disk_bytes=sum(t["disk_bytes"] for t in tables.values()),
                total_resident_bytes=sum(t["resident_bytes"] for t in tables.values()),
                total_raw_bytes=sum(t["raw_bytes"] for t in tables.values())
                if all("raw_bytes" in t for t in tables.values()) else None)
