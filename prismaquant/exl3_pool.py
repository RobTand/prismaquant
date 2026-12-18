"""EXL3 pools hold one file per linear, rate and precision.

The safetensors ``__metadata__`` binds the schema and the exact ``CacheKey``. A lookup opens each path below a
pool with ``O_NOFOLLOW`` and reads only the header of a regular file whose size is ``8 + header_len + data end``.
A published file is complete: it is staged, synced and linked without replacement. Nothing here hashes payload
bytes; SHA-256 belongs to release publication.

Readers check directories in descending bandwidth order. They skip unavailable pools and changed RDMA mounts.
"""
from dataclasses import asdict, dataclass
import json
import math
import os
import stat
import threading

from .digests import DIRECT_ASCII_STRICT as codec
from .exl3_backend import _exl3_decoder, exl3_device, require_exl3_version as require_exl3_version
from .exl3_spec import CODEBOOK, MAX_SAFETENSORS_HEADER_BYTES, format_exl3_name, validate_exl3_rate

SCHEMA = "prismaquant.exl3_cache.v2"
PRECISIONS = frozenset({"ieee_fp32", "tf32", "fp64"})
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

    def __post_init__(self):
        validate_exl3_rate(self.rate)
        texts = (self.unit, self.codebook, self.source_id, self.cal_id, self.exl3_version, self.out_scales_mode, self.precision)
        if (not all(type(t) is str and t for t in texts) or self.precision not in PRECISIONS or self.unit.startswith(".")
                or set(self.unit) & {"/", "\\", "\0"} or self.codebook != CODEBOOK or type(self.seed) is not int
                or type(self.sigma_reg) is not float or not math.isfinite(self.sigma_reg) or self.sigma_reg < 0):
            raise ValueError(f"invalid EXL3 cache key {self!r}")
        if self.sigma_reg == 0.0:
            object.__setattr__(self, "sigma_reg", 0.0)

    @property
    def path(self):
        return f"{self.unit}/{format_exl3_name(self.rate)}-{self.precision}.safetensors"

    def text(self):
        return codec.text(asdict(self))


def _cache_entry_bytes(fd, offset, size):
    chunks = []
    while size:
        chunk = os.pread(fd, min(size, 1 << 30), offset)
        if not chunk:
            raise ValueError("EXL3 cache entry is truncated")
        chunks.append(chunk)
        offset, size = offset + len(chunk), size - len(chunk)
    return b"".join(chunks)


def check_exl3_header(header, rate, shape=None):
    from .exl3_spec import EXTENDED_HALF_RATES, PAD_TO, exl3_linear_bytes

    names = set(header)
    has_ext, has_std = "trellis_ext" in names, "trellis" in names
    if (has_ext == has_std or not {"suh", "svh", "mul1"} <= names
            or not names <= {"trellis", "trellis_ext", "suh", "svh", "mul1", "bias"}):
        raise ValueError("unexpected EXL3 tensor inventory")
    suh, svh, mul1 = header["suh"], header["svh"], header["mul1"]
    scale_dtype = suh["dtype"]
    if (scale_dtype not in ("F16", "BF16") or svh["dtype"] != scale_dtype
            or mul1["dtype"] != "I32" or mul1["shape"] != []
            or len(suh["shape"]) != 1 or len(svh["shape"]) != 1):
        raise ValueError("invalid EXL3 scale or marker header")
    in_pad, out_pad = suh["shape"][0], svh["shape"][0]
    if not in_pad or not out_pad or in_pad % PAD_TO or out_pad % PAD_TO:
        raise ValueError("unpadded EXL3 scale dimensions")
    need_ext = scale_dtype == "BF16" or rate in EXTENDED_HALF_RATES
    if has_ext != need_ext:
        raise ValueError("trellis suffix disagrees with scale dtype or rate")
    trellis = header["trellis_ext" if has_ext else "trellis"]
    layout = exl3_linear_bytes(*(reversed(shape) if shape is not None else (in_pad, out_pad)), rate)
    if shape is not None and (has_ext or (in_pad, out_pad) != (layout.in_pad, layout.out_pad)):
        raise ValueError("EXL3 requires strict FP16 scales padded to the native shape")
    if trellis["dtype"] != "I16" or trellis["shape"] != list(layout.trellis_shape):
        raise ValueError("trellis header disagrees with cache key rate or shape")
    if "bias" in header and (header["bias"]["dtype"] != "F16" or header["bias"]["shape"] != [out_pad]):
        raise ValueError("invalid EXL3 bias header")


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
        check_exl3_header(header, key.rate, shape)
        return meta, header
    except (KeyError, IndexError, TypeError, ValueError, AttributeError) as error:
        raise ValueError(f"corrupt EXL3 cache entry: {error}") from error


def decode_linear_tensors(tensors, in_features, out_features, rate, *, dtype=None, device=None, backend=None,
                          exl3_version=None):
    """Reconstruct the strict mul1 wire in Linear layout without constructing an upstream module."""
    import torch
    from .exl3_spec import MUL1_MULTIPLIER, TORCH_TO_WIRE_DTYPE

    if not all(isinstance(t, torch.Tensor) for t in tensors.values()):
        raise ValueError("invalid EXL3 tensor")
    header = {k: dict(dtype=TORCH_TO_WIRE_DTYPE.get(str(t.dtype)), shape=list(t.shape)) for k, t in tensors.items()}
    check_exl3_header(header, rate, (out_features, in_features))
    if tensors["mul1"].item() & 0xffffffff != MUL1_MULTIPLIER:
        raise ValueError("invalid EXL3 mul1 marker")
    target = exl3_device(tensors["trellis"].device if device is None else device)
    if backend is None:
        if target.type != "cuda":
            raise ValueError("EXL3 reconstruction requires CUDA")
        backend = _exl3_decoder(exl3_version)
    trellis, suh, svh = (tensors[k].to(target).contiguous() for k in ("trellis", "suh", "svh"))
    w = torch.empty((len(suh), len(svh)), dtype=torch.half, device=target)
    backend.reconstruct(w, trellis, rate, False, True)
    w = backend.preapply_had_l_(w, backend.had_k)
    w *= suh.unsqueeze(1)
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
        from .memory_management import pinned_allocation_bytes
        held = pinned_allocation_bytes(size)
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

    def _entry(self, i, key, size, payload, shape=None):
        """Return the entry, None for a miss or False if this path holds another key."""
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
            data = None
            if payload:
                import numpy as np

                data, held = self._host_buffer(info.st_size)
                try:
                    _read_into(fd, memoryview(np.asarray(data)))
                finally:
                    self._release_pinned(held)  # Charge only reads in flight.
            return dict(path=key.path, size=info.st_size), *found, data
        except FileNotFoundError:
            return None
        except OSError as error:
            raise ValueError(f"{key.path} is not a regular path below the pool") from error
        finally:
            for fd in fds:
                os.close(fd)

    def _first_with_pool(self, key, size, payload, shape=None):
        conflict = None
        for i, (where, _, _) in enumerate(self.pools):
            entry = self._entry(i, key, size, payload and conflict is None, shape)
            if entry is False:
                conflict = where
            elif entry:
                if conflict is not None:
                    raise ValueError(f"{key.path} holds a different EXL3 cache entry on {conflict}")
                return where, entry
        return None

    def _first(self, key, size, payload, shape=None):
        found = self._first_with_pool(key, size, payload, shape)
        return found[1] if found else None

    def locate_header(self, key, *, size=None):
        """Return the directory, pin and tensor header for the first hit."""
        found = self._first_with_pool(key, size, False)
        if found:
            where, (pin, _, header, _) = found
            return where, pin, header
        return None

    def get(self, key, *, size=None, shape=None):
        """The pin record ``{"path", "size"}`` from the header alone, or ``None`` for an absent or other entry."""
        entry = self._first(key, size, False, shape)
        return entry[0] if entry else None

    def tensor_header(self, key, *, size=None):
        """The pin record and ``{name: {dtype, shape, data_offsets}}`` from the header alone, or ``None``."""
        found = self.locate_header(key, size=size)
        return found[1:] if found else None

    def read_tensors(self, key, *, size=None, shape=None):
        """Return views into one buffer from one descriptor. A miss returns None."""
        import torch
        from .exl3_spec import TORCH_TO_WIRE_DTYPE

        entry = self._first(key, size, True, shape)
        if entry is None:
            return None
        pin, meta, header, data = entry
        base = pin["size"] - max((h["data_offsets"][1] for h in header.values()), default=0)
        dtypes = {wire: getattr(torch, name.rpartition(".")[2]) for name, wire in TORCH_TO_WIRE_DTYPE.items()}
        return pin, {n: data[base + h["data_offsets"][0]:base + h["data_offsets"][1]].view(dtypes[h["dtype"]])
                     .reshape(h["shape"]) for n, h in header.items()}, meta
