"""EXL3 pools hold one file per linear, rate and precision.

The safetensors ``__metadata__`` binds the schema and the exact ``CacheKey``. A lookup opens each path below a
pool with ``O_NOFOLLOW`` and checks the header and file size. Header lookups read payloads only for a SHA-256 pin.
The compiler also requests a digest for each tensor. Publication stages, syncs and links each file once.

Readers check directories in descending bandwidth order. They skip unavailable pools and changed RDMA mounts.
"""
from dataclasses import asdict, dataclass
from functools import cached_property
import json
import math
import os
import stat
import threading

from .digests import DIRECT_ASCII_STRICT as codec, IncrementalSha256, bytes_sha256hex, is_sha256hex
from .exl3_backend import _exl3_decoder, exl3_device, require_exl3_version as require_exl3_version, validate_exl3_decoder
from .exl3_header import check_exl3_header as check_exl3_header, check_exl3_header_descriptor, check_exl3_header_key
from . import atgq_spec
from .exl3_spec import (CODEBOOK, DEFAULT_EXL3_ROTATION, EXTENDED_FORMAT, MAX_SAFETENSORS_HEADER_BYTES,
                        ExtendedEncodeDescriptor, format_exl3_name, validate_exl3_rate)

SCHEMA = "prismaquant.exl3_cache.v2"
PRECISIONS = frozenset({"ieee_fp32", "tf32", "fp64"})
_STRICT_FIELDS = ("unit", "rate", "codebook", "source_id", "cal_id", "exl3_version", "sigma_reg", "seed",
                  "out_scales_mode", "precision")
#: ``encoder`` is the encoder's own scale fit; ``kl_kfac_<sigma>`` is a Stage 1b fold of the same trellis bytes.
SCALE_FITS = ("encoder", "kl_kfac_out", "kl_kfac_full")
_PINNED_LOCK = threading.Lock()
_PINNED_HELD = 0


@dataclass(frozen=True)
class CacheKey:
    unit: str
    rate: int | float
    codebook: str
    source_id: str
    cal_id: str
    exl3_version: str
    sigma_reg: float
    seed: int
    out_scales_mode: str
    precision: str
    quant_format: str = CODEBOOK
    period16_mask: int | None = None
    rotation: tuple | None = None
    scale_dtype: str = "fp16"
    scale_fit: str = "encoder"

    def __post_init__(self):
        texts = (self.unit, self.codebook, self.source_id, self.cal_id, self.exl3_version, self.out_scales_mode, self.precision)
        atgq = self.quant_format == atgq_spec.QUANT_FORMAT
        if (not all(type(t) is str and t for t in texts) or self.precision not in PRECISIONS or self.unit.startswith(".")
                or self.quant_format not in (CODEBOOK, EXTENDED_FORMAT, atgq_spec.QUANT_FORMAT)
                or self.scale_dtype not in ("fp16", "bf16") or self.scale_fit not in SCALE_FITS
                or set(self.unit) & {"/", "\\", "\0"} or self.codebook != (atgq_spec.CODEBOOK if atgq else CODEBOOK)
                or type(self.seed) is not int
                or type(self.sigma_reg) is not float or not math.isfinite(self.sigma_reg) or self.sigma_reg < 0):
            raise ValueError(f"invalid EXL3 cache key {self!r}")
        if atgq:
            atgq_spec.atgq_rate(self.rate)
            if self.period16_mask is not None or self.rotation not in (None, (), []):
                raise ValueError("ATGQ1 cache key has a mask or rotation")
            object.__setattr__(self, "rotation", None)
        elif self.quant_format == CODEBOOK:
            validate_exl3_rate(self.rate)
            if self.period16_mask is not None or self.rotation not in (None, (), []) or self.scale_dtype != "fp16":
                raise ValueError("strict EXL3 cache key has extended fields")
            object.__setattr__(self, "rotation", None)
        else:
            desc = self.descriptor
            default_rot = {**DEFAULT_EXL3_ROTATION, "scale_dtype": self.scale_dtype}
            object.__setattr__(self, "period16_mask", desc.period16_mask)
            object.__setattr__(self, "rotation", None if desc.rotation_dict == default_rot else desc.rotation)
        if self.sigma_reg == 0.0:
            object.__setattr__(self, "sigma_reg", 0.0)

    @cached_property
    def descriptor(self) -> ExtendedEncodeDescriptor:
        return ExtendedEncodeDescriptor.from_params(self.rate, quant_format=self.quant_format, rotation=self.rotation,
                                                     period16_mask=self.period16_mask, scale_dtype=self.scale_dtype)

    @property
    def path(self):
        fit = "" if self.scale_fit == "encoder" else f"-{self.scale_fit}"
        if self.quant_format == atgq_spec.QUANT_FORMAT:
            return f"{self.unit}/{atgq_spec.format_atgq_name(self.rate)}_{self.scale_dtype}{fit}-{self.precision}.safetensors"
        if self.quant_format == EXTENDED_FORMAT:
            d = self.descriptor
            rot = d.rotation_dict
            name = (f"EXL3_EXT_KA{d.ka}_M{d.period16_mask:04X}_{rot['kind']}{rot['block_size']}"
                    f"_{rot['sides']}_{self.scale_dtype}")
        else:
            name = format_exl3_name(self.rate)
        return f"{self.unit}/{name}{fit}-{self.precision}.safetensors"

    def text(self):
        """An encoder fit keeps the legacy key text, so existing pools still match."""
        data = asdict(self)
        if self.scale_fit == "encoder" and self.quant_format != atgq_spec.QUANT_FORMAT:
            del data["scale_fit"]
        if self.quant_format == CODEBOOK:
            data = {k: data[k] for k in (*_STRICT_FIELDS, "scale_fit") if k in data}
        return codec.text(data)


def require_disjoint_rows(encode_rows, fit_rows):
    """H2: no B2 fit sequence may be an encoder calibration or edit row. Rows compare by token content."""
    from .on_policy_verify import TraceDisjointnessError

    seen = {tuple(row) for row in encode_rows.tolist()}
    shared = [i for i, row in enumerate(fit_rows.tolist()) if tuple(row) in seen]
    if shared:
        raise TraceDisjointnessError("rows", f"{len(shared)} B2 fit rows are encoder rows, first fit row {shared[0]}")


def _cache_entry_bytes(fd, offset, size):
    chunks = []
    while size:
        chunk = os.pread(fd, min(size, 1 << 30), offset)
        if not chunk:
            raise ValueError("EXL3 cache entry is truncated")
        chunks.append(chunk)
        offset, size = offset + len(chunk), size - len(chunk)
    return b"".join(chunks)


def _safetensors_metadata(read, size, key, where, shape=None):
    """Validate strict contiguous safetensors spans and EXL3 inventory from the header alone."""
    from .safetensors_header import safetensors_header_spans

    try:
        length = int.from_bytes(read(0, 8), "little") if size >= 8 else 0
        if not 0 < length <= MAX_SAFETENSORS_HEADER_BYTES or 8 + length > size:
            raise ValueError("header length")
        raw = read(8, length)
        safetensors_header_spans(raw, data_bytes=size - 8 - length, where=where)
        header = json.loads(raw)
        meta = header.pop("__metadata__")
        if meta["schema"] != SCHEMA or type(meta["key"]) is not str:
            raise ValueError("schema or key")
        if meta["key"] != key.text():
            return False
        check_exl3_header_key(header, key, shape)
        return meta, header
    except (KeyError, IndexError, TypeError, ValueError, AttributeError) as error:
        raise ValueError(f"corrupt EXL3 cache entry: {error}") from error


def decode_linear_tensors(tensors, in_features, out_features, rate=None, *, dtype=None, device=None, backend=None,
                          exl3_version=None, descriptor=None):
    """Reconstruct a mul1 wire in Linear layout. A rate alone selects strict decoding."""
    import torch
    from .exl3_spec import MUL1_MULTIPLIER, TORCH_TO_WIRE_DTYPE

    if descriptor is None:
        descriptor = ExtendedEncodeDescriptor.from_params(validate_exl3_rate(rate))
    elif not isinstance(descriptor, ExtendedEncodeDescriptor):
        raise ValueError("invalid EXL3 descriptor")
    elif rate is not None:
        descriptor.check_fields(dict(rate=rate))
    if not all(isinstance(t, torch.Tensor) for t in tensors.values()):
        raise ValueError("invalid EXL3 tensor")
    header = {k: dict(dtype=TORCH_TO_WIRE_DTYPE.get(str(t.dtype)), shape=list(t.shape)) for k, t in tensors.items()}
    check_exl3_header_descriptor(header, descriptor, (out_features, in_features))
    if tensors["mul1"].item() & 0xffffffff != MUL1_MULTIPLIER:
        raise ValueError("invalid EXL3 mul1 marker")
    suffix = descriptor.suffix.lstrip(".")
    target = exl3_device(tensors[suffix].device if device is None else device)
    if backend is None:
        if target.type != "cuda":
            raise ValueError("EXL3 reconstruction requires CUDA")
        backend = _exl3_decoder(exl3_version)
    validate_exl3_decoder(backend, descriptor)
    trellis, suh, svh = (tensors[k].to(target).contiguous() for k in (suffix, "suh", "svh"))
    shape = (len(suh), len(svh))
    extended = descriptor.quant_format == EXTENDED_FORMAT
    if extended and callable(getattr(backend, "decode_extended", None)):
        w = backend.decode_extended(trellis, suh, svh, descriptor)
        if not isinstance(w, torch.Tensor) or w.shape != shape or w.device != trellis.device:
            raise ValueError("invalid EXL3 decode_extended result shape or device")
    else:
        w = torch.empty(shape, dtype=torch.half, device=target)
        if extended and callable(getattr(backend, "reconstruct_extended", None)):
            backend.reconstruct_extended(w, trellis, descriptor)
        else:
            backend.reconstruct(w, trellis, descriptor.rate, False, True)
        sides = descriptor.rotation_dict["sides"]
        if sides in ("in_out", "in_only"):
            w = backend.preapply_had_l_(w, backend.had_k)
        if descriptor.scale_dtype == "bf16" or dtype == torch.float32:  # An FP32 request applies the scales in FP32.
            w = w.float()
        w *= suh.unsqueeze(1)
        if sides in ("in_out", "out_only"):
            w = backend.preapply_had_r_(w, backend.had_n)
        w *= svh.unsqueeze(0)
    return w.t()[:out_features, :in_features].to(device=target, dtype=dtype).contiguous()


def _rdma_mount_id(path):
    """Return the verified Linux mount ID for an NFS directory over RDMA."""
    from .mount_facts import require_scratch_root

    _, mount_id = require_scratch_root(path, rdma=True)
    if type(mount_id) is not int:
        raise ValueError(f"rdma pool {path} has no mount ID from its check")
    return mount_id


def _pool_mount_id(fd):
    from .mount_facts import descriptor_mount_id

    return descriptor_mount_id(fd)


def _read_into(fd, view):
    """Read into the caller's buffer. The prefetch thread releases the GIL during preadv."""
    done = 0
    while done < len(view):
        n = os.preadv(fd, [view[done:]], done)
        if not n:
            raise ValueError("EXL3 cache entry is truncated")
        done += n


def _check_sha256_pin(sha256):
    if sha256 is not None and not is_sha256hex(sha256):
        raise ValueError("invalid EXL3 sha256 pin")


def _verify_digest(fd, size, digest, expected, where):
    if os.pread(fd, 1, size):
        raise ValueError(f"{where}: file grew during verification")
    if expected is not None and digest != expected:
        raise ValueError(f"{where}: sha256 mismatch (expected {expected}, got {digest})")
    return digest


def _hash_span(fd, begin, end, file_hasher, where, tensor=None):
    while begin < end:
        block = os.pread(fd, min(1 << 22, end - begin), begin)
        if not block:
            raise ValueError(f"{where}: truncated file")
        file_hasher.update(block)
        if tensor is not None:
            tensor.update(block)
        begin += len(block)


def hash_safetensors_fd(fd, size, start, header, *, expected_sha256=None, tensor_keys=None, where=""):
    """Return the file SHA-256 and selected tensor digests in one bounded pass."""
    _check_sha256_pin(expected_sha256)
    if not 0 <= start <= size:
        raise ValueError(f"{where}: invalid data start")
    file_hasher, digests = IncrementalSha256(), {}

    _hash_span(fd, 0, start, file_hasher, where)
    cursor = 0
    for key, record in sorted(header.items(), key=lambda item: item[1]["data_offsets"]):
        begin, end = record["data_offsets"]
        if type(begin) is not int or type(end) is not int or begin != cursor or not begin <= end <= size - start:
            raise ValueError(f"{where}: invalid offsets for {key}")
        tensor = IncrementalSha256() if tensor_keys is None or key in tensor_keys else None
        _hash_span(fd, start + begin, start + end, file_hasher, where, tensor)
        if tensor is not None:
            digests[key] = tensor.hexdigest()
        cursor = end
    if start + cursor != size:
        raise ValueError(f"{where}: invalid tensor data size")
    return _verify_digest(fd, size, file_hasher.hexdigest(), expected_sha256, where), digests


def _hash_fd(fd, size, expected_sha256, where):
    file_hasher = IncrementalSha256()
    _hash_span(fd, 0, size, file_hasher, where)
    return _verify_digest(fd, size, file_hasher.hexdigest(), expected_sha256, where)


class Exl3Reader:
    def __init__(self, tiers):
        """Accept a directory or a sequence of paths and scratch tiers. Only a pinned tier enables pinned reads."""
        def path(t):
            return isinstance(t, (str, os.PathLike))
        tiers = [tiers] if path(tiers) else list(tiers)
        self.pin = any(not path(t) and t.name == "pinned" for t in tiers)
        self._host_fits = next((t.host_fits for t in tiers if not path(t) and getattr(t, "host_fits", None)), None)
        self.pools = []
        seen = set()
        for t in tiers:
            if not path(t) and t.name in ("device", "pinned"):
                continue
            tier = None if path(t) else t
            where = os.path.realpath(t if tier is None else tier.name)
            if where in seen:
                raise ValueError(f"duplicate EXL3 pool {where}")
            seen.add(where)
            expected_mount_id = None
            if getattr(tier, "rdma", False):
                try:
                    expected_mount_id = _rdma_mount_id(where)
                except (OSError, ValueError) as error:
                    print(f"[exl3-pool] skips rdma pool {where}: {error}", flush=True)
                    continue
            self.pools.append((where, tier, expected_mount_id))
        self.pools.sort(key=lambda pool: getattr(pool[1], "bytes_per_second", math.inf), reverse=True)
        self.pool = self.pools[0][0] if self.pools else None

    def _pool_fd(self, i):
        """A descriptor of pool ``i``, or ``None`` when it is absent, stale or no longer its RDMA mount."""
        where, _, expected_mount_id = self.pools[i]
        fd = None
        try:
            fd = os.open(where, os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_CLOEXEC", 0))
            if expected_mount_id is not None and _pool_mount_id(fd) != expected_mount_id:
                raise ValueError("its RDMA mount changed")
        except (OSError, ValueError) as error:
            if fd is not None:
                os.close(fd)
            print(f"[exl3-pool] skips pool {where}: {error}", flush=True)
            return None
        return fd

    @property
    def _pinned(self):
        with _PINNED_LOCK:
            return _PINNED_HELD

    def _host_buffer(self, size):
        global _PINNED_HELD
        import torch

        if not self.pin:
            return torch.empty(size, dtype=torch.uint8), 0
        # Torch's pinned allocator rounds every request up to a power of two.
        held = 1 << (size - 1).bit_length()
        with _PINNED_LOCK:
            if self._host_fits is not None and not self._host_fits(_PINNED_HELD + held):
                raise MemoryError(f"the host refuses a {held}-byte pinned EXL3 load buffer")
            _PINNED_HELD += held
        try:
            return torch.empty(size, dtype=torch.uint8, pin_memory=True), held
        except BaseException:
            self._release_pinned(held)
            raise

    def _release_pinned(self, held):
        global _PINNED_HELD
        if held:
            with _PINNED_LOCK:
                _PINNED_HELD -= held

    def _entry(self, i, key, size, payload, shape=None, *, sha256=None, digests=False):
        """Return the entry, None for a miss or False if this path holds another key."""
        _check_sha256_pin(sha256)
        pool_fd = self._pool_fd(i)
        if pool_fd is None:
            return None
        fds = [pool_fd]
        try:
            for name, flags in ((key.unit, os.O_DIRECTORY), (key.path.rpartition("/")[2], os.O_NONBLOCK)):
                fds.append(os.open(name, os.O_RDONLY | os.O_NOFOLLOW | flags, dir_fd=fds[-1]))
            fd = fds[-1]
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or size is not None and (type(size) is not int or info.st_size != size):
                raise ValueError(f"{key.path} is not a regular file of the pinned size")
            found = _safetensors_metadata(lambda offset, n: _cache_entry_bytes(fd, offset, n), info.st_size, key, key.path, shape)
            if not found:
                return found
            if digests:
                header = found[1]
                start = info.st_size - max(h["data_offsets"][1] for h in header.values())
                return hash_safetensors_fd(fd, info.st_size, start, header, expected_sha256=sha256, where=key.path)
            data = None
            if payload:
                import numpy as np

                data, held = self._host_buffer(info.st_size)
                try:
                    view = memoryview(np.asarray(data))
                    _read_into(fd, view)
                    if sha256 is not None:
                        _verify_digest(fd, info.st_size, bytes_sha256hex(view), sha256, key.path)
                finally:
                    self._release_pinned(held)  # Charge only reads in flight.
            elif sha256 is not None:
                _hash_fd(fd, info.st_size, sha256, key.path)
            return dict(path=key.path, size=info.st_size), *found, data
        except FileNotFoundError:
            return None
        except OSError as error:
            raise ValueError(f"{key.path} is not a regular path below the pool") from error
        finally:
            for fd in fds:
                os.close(fd)

    def _first_with_pool(self, key, size, payload, shape=None, *, sha256=None, digests=False):
        _check_sha256_pin(sha256)
        conflict = None
        for i, (where, _, _) in enumerate(self.pools):
            entry = self._entry(i, key, size, payload and conflict is None, shape,
                                sha256=sha256 if conflict is None else None, digests=digests and conflict is None)
            if entry is False:
                conflict = where
            elif entry:
                if conflict is not None:
                    raise ValueError(f"{key.path} holds a different EXL3 cache entry on {conflict}")
                return where, entry
        return None

    def _first(self, key, size, payload, shape=None, *, sha256=None, digests=False):
        found = self._first_with_pool(key, size, payload, shape, sha256=sha256, digests=digests)
        return found[1] if found else None

    def entry_digests(self, key, *, size=None, sha256=None):
        """Return the file and tensor SHA-256 digests, or None on a miss."""
        return self._first(key, size, False, sha256=sha256, digests=True)

    def locate_header(self, key, *, size=None, sha256=None):
        """Return the directory, pin and tensor header for the first hit."""
        found = self._first_with_pool(key, size, False, sha256=sha256)
        if found:
            where, (pin, _, header, _) = found
            return where, pin, header
        return None

    def get(self, key, *, size=None, shape=None, sha256=None):
        """The pin record ``{"path", "size"}``, or ``None`` for an absent or other entry."""
        entry = self._first(key, size, False, shape, sha256=sha256)
        return entry[0] if entry else None

    def tensor_header(self, key, *, size=None, sha256=None):
        """The pin record and ``{name: {dtype, shape, data_offsets}}``, or ``None``."""
        found = self.locate_header(key, size=size, sha256=sha256)
        return found[1:] if found else None

    def read_tensors(self, key, *, size=None, shape=None, sha256=None):
        """Return views into one buffer from one descriptor. A miss returns None."""
        entry = self._first(key, size, True, shape, sha256=sha256)
        if entry is None:
            return None
        import torch
        from .exl3_spec import TORCH_TO_WIRE_DTYPE

        pin, meta, header, data = entry
        base = pin["size"] - max((h["data_offsets"][1] for h in header.values()), default=0)
        dtypes = {wire: getattr(torch, name.rpartition(".")[2]) for name, wire in TORCH_TO_WIRE_DTYPE.items()}
        return pin, {n: data[base + h["data_offsets"][0]:base + h["data_offsets"][1]].view(dtypes[h["dtype"]])
                     .reshape(h["shape"]) for n, h in header.items()}, meta
