"""Encoded EXL3 pool: ``<pool>/<unit>/<EXL3_K...>.safetensors``, one file for each linear and rate.

The safetensors ``__metadata__`` binds the schema and the exact ``CacheKey``. A lookup opens each path below the
pool with ``O_NOFOLLOW`` and reads only the header of a regular file whose size is ``8 + header_len + data end``.
A published file is complete: it is staged, synced and linked without replacement. Nothing here hashes payload
bytes; SHA-256 belongs to release publication.
"""
from dataclasses import asdict, dataclass
import json
import math
import os
import stat

from .digests import DIRECT_ASCII_STRICT as codec
from .exl3_spec import CODEBOOK, MAX_SAFETENSORS_HEADER_BYTES, format_exl3_name, validate_exl3_rate

SCHEMA = "prismaquant.exl3_cache.v1"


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

    def __post_init__(self):
        validate_exl3_rate(self.rate)
        texts = (self.unit, self.codebook, self.source_id, self.cal_id, self.exl3_version, self.out_scales_mode)
        if (not all(type(t) is str and t for t in texts) or self.unit.startswith(".")
                or set(self.unit) & {"/", "\\", "\0"} or self.codebook != CODEBOOK or type(self.seed) is not int
                or type(self.sigma_reg) is not float or not math.isfinite(self.sigma_reg) or self.sigma_reg < 0):
            raise ValueError(f"invalid EXL3 cache key {self!r}")
        if self.sigma_reg == 0.0:
            object.__setattr__(self, "sigma_reg", 0.0)

    @property
    def path(self):
        return f"{self.unit}/{format_exl3_name(self.rate)}.safetensors"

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


def _check_exl3_header(header, rate, shape=None):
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
            return None
        _check_exl3_header(header, key.rate, shape)
        return meta, header
    except (KeyError, IndexError, TypeError, ValueError, AttributeError) as error:
        raise ValueError(f"corrupt EXL3 cache entry: {error}") from error


def exl3_device(device):
    """Resolve an unindexed CUDA device so upstream ``tensor.device == torch.device(devices[0])`` holds."""
    import torch

    if type(device) is bool:
        raise ValueError(f"EXL3 invalid device {device!r}")
    try:
        dev = torch.device(device)
        if dev.type == "cuda" and dev.index is None:
            dev = torch.device("cuda", torch.cuda.current_device())
    except (RuntimeError, TypeError, ValueError) as error:
        raise ValueError(f"EXL3 invalid device {device!r}: {error}") from error
    return dev


def require_exl3_version(expected_version, actual_version=None):
    """The installed exllamav3 version, which must equal ``expected_version`` when one is given."""
    if expected_version is None:
        return actual_version
    if actual_version is None:
        from exllamav3.version import __version__ as actual_version
    if type(expected_version) is not str or actual_version != expected_version:
        raise ValueError(f"EXL3 version mismatch: installed {actual_version!r}, expected {expected_version!r}")
    return actual_version


def _exl3_decoder(expected_version=None):
    from types import SimpleNamespace
    require_exl3_version(expected_version)
    from exllamav3.ext import exllamav3_ext as ext
    from exllamav3.modules.quant.exl3_lib.quantize import had_k, had_n, preapply_had_l_, preapply_had_r_

    return SimpleNamespace(reconstruct=ext.reconstruct, had_k=had_k, had_n=had_n,
                           preapply_had_l_=preapply_had_l_, preapply_had_r_=preapply_had_r_)


def decode_linear_tensors(tensors, in_features, out_features, rate, *, dtype=None, device=None, backend=None,
                          exl3_version=None):
    """Reconstruct the strict mul1 wire in Linear layout without constructing an upstream module."""
    import torch
    from .exl3_spec import MUL1_MULTIPLIER, TORCH_TO_WIRE_DTYPE

    if not all(isinstance(t, torch.Tensor) for t in tensors.values()):
        raise ValueError("invalid EXL3 tensor")
    header = {k: dict(dtype=TORCH_TO_WIRE_DTYPE.get(str(t.dtype)), shape=list(t.shape)) for k, t in tensors.items()}
    _check_exl3_header(header, rate, (out_features, in_features))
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


class Exl3Reader:
    def __init__(self, pool):
        self.pool = os.path.realpath(pool)  # The pool may sit behind a symlink. Nothing below it may.

    def _entry(self, key, size, payload, shape=None):
        fds = []
        try:
            fds.append(os.open(self.pool, os.O_RDONLY | os.O_DIRECTORY))
            for name, flags in ((key.unit, os.O_DIRECTORY), (key.path.rpartition("/")[2], os.O_NONBLOCK)):
                fds.append(os.open(name, os.O_RDONLY | os.O_NOFOLLOW | flags, dir_fd=fds[-1]))
            fd = fds[-1]
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or size is not None and (type(size) is not int or info.st_size != size):
                raise ValueError(f"{key.path} is not a regular file of the pinned size")
            found = _safetensors_metadata(lambda offset, n: _cache_entry_bytes(fd, offset, n), info.st_size, key, key.path, shape)
            if found is None:
                return None
            data = _cache_entry_bytes(fd, 0, info.st_size) if payload else None
            return dict(path=key.path, size=info.st_size), *found, data
        except FileNotFoundError:
            return None
        except OSError as error:
            raise ValueError(f"{key.path} is not a regular path below the pool") from error
        finally:
            for fd in fds:
                os.close(fd)

    def get(self, key, *, size=None, shape=None):
        """The pin record ``{"path", "size"}`` from the header alone, or ``None`` for an absent or other entry."""
        entry = self._entry(key, size, False, shape)
        return entry and entry[0]

    def tensor_header(self, key, *, size=None):
        """The pin record and ``{name: {dtype, shape, data_offsets}}`` from the header alone, or ``None``."""
        entry = self._entry(key, size, False)
        return entry and (entry[0], entry[2])

    def read_tensors(self, key, *, size=None, shape=None):
        """Load the pin and tensors from one descriptor. A miss returns None."""
        import torch  # noqa: F401 -- safetensors.torch imports torch at runtime.
        import numpy  # noqa: F401 -- safetensors may convert through numpy.
        from safetensors.torch import load

        entry = self._entry(key, size, True, shape)
        if entry is None:
            return None
        pin, meta, _, data = entry
        return pin, load(data), meta
