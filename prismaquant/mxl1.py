"""Frozen pqx-ext MXL1 wire layout. The source exponent plane is common to all rates of one matrix."""
from dataclasses import dataclass
import struct

from .digests import bytes_sha256hex
from .pqx_rates import _wire_ok, mxl1_q

PLANES = ("mxl1_trellis", "mxl1_plane")
FORMAT = "mxl1"
GAIN = 1.1 / 0.293886130554747


def _mxl_ok(ok, where):
    _wire_ok(ok, f"MXL1: {where}")


@dataclass(frozen=True)
class Layout:
    trellis_shape: tuple[int, int, int]
    plane_bytes: int

    @property
    def trellis_bytes(self):
        k, n, words = self.trellis_shape
        return 2 * k * n * words

    @property
    def disk_bytes(self):
        return self.trellis_bytes + self.plane_bytes

    resident_bytes = disk_bytes

    @property
    def routed_bytes(self):
        return self.resident_bytes + (-self.trellis_bytes % 256)


def _groups(k, n):
    _mxl_ok(all(type(d) is int and 0 < d < 2**31 for d in (k, n))
            and not (n % 16 or k % 32) and n * k // 256 < 2**31, "matrix shape")
    return n * k // 512


def linear_bytes(k, n, rate, *, span, exceptions):
    q = mxl1_q(rate)
    count = _groups(k, n)
    _mxl_ok(type(span) is int and 1 <= span <= 27 and type(exceptions) is int and 0 <= exceptions <= count
            and (span > 2 or exceptions == 0), "exponent span or exceptions")
    return Layout((k // 16, n // 16, 4 * q), 16 + 4 * span + 72 * ((count + 31) // 32) + 16 * exceptions)


def unpack_plane(raw, k, n):
    """Validate the canonical plane. Return source E8M0 bytes [N,K/32], FP32 stretches and exact size fields."""
    import numpy as np

    count = _groups(k, n)
    _mxl_ok(len(raw) >= 16, "short plane")
    magic, lo, span, a, b, rows, cols = struct.unpack_from("<4s4BII", raw)
    hi, pages = lo + span - 1, (count + 31) // 32
    offset = 16 + 4 * span
    fixed = offset + 72 * pages
    _mxl_ok(magic == b"MXL1" and (rows, cols) == (n, k) and 114 <= lo <= hi <= 140
            and fixed <= len(raw) <= fixed + count * 16, "header or length")
    table = np.frombuffer(raw, "<f4", span, 16)
    page = np.frombuffer(raw, [("prefix", "<u4"), ("mask", "<u4"), ("bits", "<u2", 32)], pages, offset)
    rare = np.unpackbits(page["mask"].copy().view("u1"), bitorder="little").astype(bool)
    bits = page["bits"].ravel()
    _mxl_ok(not rare[count:].any() and not bits[count:].any() and not bits[rare].any()
            and (a != b or not bits.any()), "noncanonical selector or padding")
    counts = rare.reshape(-1, 32).sum(1)
    exceptions = int(counts.sum())
    _mxl_ok((page["prefix"] == counts.cumsum() - counts).all() and len(raw) == fixed + exceptions * 16,
            "exception prefix or length")
    extra = np.frombuffer(raw, "u1", offset=fixed).reshape(-1, 16)
    _mxl_ok(((extra != a) & (extra != b)).any(1).all(), "redundant exception")
    selectors = np.unpackbits(bits[:count].view("u1"), bitorder="little").reshape(count, 16)
    exps = np.array([a, b], dtype="u1")[selectors]
    exps[rare[:count]] = extra
    freq = np.bincount(exps.ravel(), minlength=256)
    used = np.flatnonzero(freq)
    pair = used[np.argsort(-freq[used], kind="stable")]
    _mxl_ok((used[0], used[-1]) == (lo, hi) and (a, b) == (pair[0], pair[min(1, len(pair)-1)]),
            "exponent range or frequent pair")
    live = freq[lo:hi+1] != 0
    unit = np.exp2(np.arange(lo, hi + 1, dtype=np.float32) - 127)
    _mxl_ok(not table.view("<u4")[~live].any() and ((table[live] >= 3.53125 * unit[live])
            & (table[live] <= np.float32(6 * GAIN) * unit[live])).all(), "stretch table")
    return exps.reshape(k // 32, n).T, table, dict(span=span, exceptions=exceptions)


def plane_info(raw, k, n, *, exponents=None):
    return verified_plane(raw, k, n, exponents=exponents)[2]


class PlaneVerifier:
    """Share one decode across concurrent reads of the same bytes within a bounded read-ahead window."""

    def __init__(self, limit=64, *, metadata_only=False):
        from threading import Lock
        self.lock, self.entries, self.limit = Lock(), {}, limit
        self.metadata_only = metadata_only

    def verify(self, raw, k, n):
        from concurrent.futures import Future

        key = (bytes_sha256hex(raw), k, n)
        with self.lock:
            pending = self.entries.get(key)
            if pending is None:
                if len(self.entries) >= self.limit:
                    del self.entries[next(iter(self.entries))]
                self.entries[key] = result = Future()
        if pending is not None:
            return pending.result()
        try:
            decoded = verified_plane(raw, k, n)
            result.set_result((None, None, decoded[2]) if self.metadata_only else decoded)
        except BaseException as exc:
            result.set_exception(exc)
            raise
        return result.result()


def verified_plane(raw, k, n, *, exponents=None):
    """TP2 repacks each local exponent grid. A rank can have a different pair and span."""
    import numpy as np

    grid, table, info = unpack_plane(raw, k, n)
    if exponents is not None:
        _mxl_ok(np.array_equal(grid, exponents), "stored exponents differ from the source")
    info["sha256"] = bytes_sha256hex(raw)
    for axis, dim in (("row", 0), ("column", 1)):
        blocks = grid.T.reshape(k // 32, n // 16, 16)
        if blocks.shape[dim] % 2:
            continue
        info[axis] = []
        for part in np.split(blocks, 2, axis=dim):
            freq = np.bincount(part.ravel(), minlength=256)
            a, b = np.argsort(-freq, kind="stable")[:2]
            rare = ((part != a) & (part != b)).any(2)
            info[axis].append(dict(span=int(part.max() - part.min()) + 1, exceptions=int(rare.sum())))
    return grid, table, info


def mxl1_moe_table_bytes(local_experts, global_experts) -> int:
    """``Mxfp4MoePlan`` device tables of one layer and rank: a 64-byte entry for each matrix of a local expert, and the I64 map of the global IDs."""
    _mxl_ok(all(type(n) is int and n >= 0 for n in (local_experts, global_experts)) and local_experts <= global_experts, "MoE plan table")
    return 192 * local_experts + 8 * global_experts if local_experts else 0


def layout_for(k, n, rate, info):
    from .digests import is_sha256hex

    _mxl_ok(isinstance(info, dict) and {"span", "exceptions", "sha256"} <= info.keys()
            <= {"span", "exceptions", "sha256", "row", "column"} and is_sha256hex(info["sha256"]), "plane metadata")
    return linear_bytes(k, n, rate, span=info["span"], exceptions=info["exceptions"])


def descriptor(rate):
    mxl1_q(rate)
    return dict(quant_format=FORMAT, bits_per_weight=rate)


def check_tensors(header, rate, shape, info):
    _mxl_ok(set(header) == set(PLANES), "plane inventory")
    n, k = shape
    layout = layout_for(k, n, rate, info)
    for suffix, dims in zip(PLANES, (layout.trellis_shape, (layout.plane_bytes // 2,))):
        h = header[suffix]
        _mxl_ok(h["dtype"] == "I16" and all(type(d) is int for d in h["shape"]) and tuple(h["shape"]) == dims,
                f"{suffix} header")
    return layout


@dataclass(frozen=True)
class CheckedPlane:
    shape: tuple[int, int]
    info: dict


def inspect_plane(raw):
    _mxl_ok(len(raw) >= 16, "short plane")
    n, k = struct.unpack_from("<II", raw, 8)
    return CheckedPlane((n, k), plane_info(raw, k, n))


def read_plane(fd, start, record, verifier=None):
    import os

    a, b = record["data_offsets"]
    _mxl_ok(record["dtype"] == "I16" and record["shape"] == [(b-a)//2], "plane storage")
    header = os.pread(fd, 16, start + a)
    _mxl_ok(len(header) == 16, "short plane")
    n, k = struct.unpack_from("<II", header, 8)
    count = _groups(k, n)
    _mxl_ok(16 <= b-a <= 16 + 108 + 72*((count+31)//32) + 16*count, "plane length")
    raw = header + os.pread(fd, b-a-16, start + a + 16)
    _mxl_ok(len(raw) == b-a, "short plane")
    if verifier is None:
        return inspect_plane(raw)
    return CheckedPlane((n, k), verifier.verify(raw, k, n)[2])


def check_role(name):
    import re

    _mxl_ok(re.fullmatch(r"layers\.\d+\.(?:ffn\.(?:experts\.\d+|shared_experts)\.w[123]|"
                         r"attn\.(?:wq_a|wq_b|wkv|wo_a\.g[0-7]|wo_b)|engram\.wkv)", name), f"{name} role")


def check_experts(formats):
    """All three projections must use MXL1 together. Only URTQ1 peers can share this stack."""
    packed = {name.rpartition(".")[0] for name, fmt in formats.items() if fmt == FORMAT and ".experts." in name}
    stacks = {e.rpartition(".")[0] for e in packed}
    _mxl_ok(stacks.isdisjoint(formats), "incompatible packed expert stack")
    for e in packed:
        _mxl_ok(all(formats.get(f"{e}.w{p}") == FORMAT for p in (1, 2, 3)), f"{e}: incomplete MXL1 expert")
    for name, fmt in formats.items():
        if name.rpartition(".")[0].rpartition(".")[0] in stacks:
            _mxl_ok(fmt in (FORMAT, "urtq1"), f"{name}: incompatible MXL1 peer")
