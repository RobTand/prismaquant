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


def _check_exl3_header(header, key):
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
    need_ext = scale_dtype == "BF16" or key.rate in EXTENDED_HALF_RATES
    if has_ext != need_ext:
        raise ValueError("trellis suffix disagrees with scale dtype or rate")
    trellis = header["trellis_ext" if has_ext else "trellis"]
    layout = exl3_linear_bytes(in_pad, out_pad, key.rate, allow_extended_half_rates=True)
    if trellis["dtype"] != "I16" or trellis["shape"] != list(layout.trellis_shape):
        raise ValueError("trellis header disagrees with cache key rate or shape")
    if "bias" in header and (header["bias"]["dtype"] != "F16" or header["bias"]["shape"] != [out_pad]):
        raise ValueError("invalid EXL3 bias header")


def _safetensors_metadata(read, size, key, where):
    """Validate strict contiguous safetensors spans and EXL3 inventory from the header alone."""
    from .shipcard import safetensors_header_spans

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
        _check_exl3_header(header, key)
        return meta
    except (KeyError, IndexError, TypeError, ValueError, AttributeError) as error:
        raise ValueError(f"corrupt EXL3 cache entry: {error}") from error


class Exl3Cache:
    def __init__(self, pool):
        self.pool = os.path.realpath(pool)  # The pool may sit behind a symlink. Nothing below it may.

    @staticmethod
    def metadata(key, meta=None):
        return dict(schema=SCHEMA, key=key.text()) | ({} if meta is None else {"meta": codec.text(meta)})

    def put_tensors(self, key, tensors, meta=None):
        import numpy  # noqa: F401 -- safetensors.torch.save converts each tensor through numpy.
        import torch  # noqa: F401 -- safetensors.torch imports torch at runtime.
        from safetensors.torch import save
        return self.put_bytes(key, save(tensors, metadata=self.metadata(key, meta)))

    def put_bytes(self, key, payload):
        """Publish a whole safetensors file bound to ``key`` and return its pin record.

        An entry with the same key and size is kept. Another entry at the path refuses."""
        from pathlib import Path
        from .cost_stage_checkpoint import publish_new_bytes

        if _safetensors_metadata(lambda offset, size: payload[offset:offset + size], len(payload), key, key.path) is None:
            raise ValueError("payload metadata does not bind this cache key")
        if publish_new_bytes(Path(self.pool, key.path), payload, nofollow=True):
            return dict(path=key.path, size=len(payload))
        pin = self.get(key, size=len(payload))
        if pin is None:
            raise ValueError(f"{key.path} holds a different EXL3 cache entry")
        return pin

    def _entry(self, key, size, payload):
        fds = []
        try:
            fds.append(os.open(self.pool, os.O_RDONLY | os.O_DIRECTORY))
            for name, flags in ((key.unit, os.O_DIRECTORY), (key.path.rpartition("/")[2], os.O_NONBLOCK)):
                fds.append(os.open(name, os.O_RDONLY | os.O_NOFOLLOW | flags, dir_fd=fds[-1]))
            fd = fds[-1]
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or size is not None and info.st_size != size:
                raise ValueError(f"{key.path} is not a regular file of the pinned size")
            meta = _safetensors_metadata(lambda offset, n: _cache_entry_bytes(fd, offset, n), info.st_size, key, key.path)
            if meta is None:
                return None
            return dict(path=key.path, size=info.st_size), meta, _cache_entry_bytes(fd, 0, info.st_size) if payload else None
        except FileNotFoundError:
            return None
        except OSError as error:
            raise ValueError(f"{key.path} is not a regular path below the pool") from error
        finally:
            for fd in fds:
                os.close(fd)

    def get(self, key, *, size=None):
        """The pin record ``{"path", "size"}`` from the header alone, or ``None`` for an absent or other entry."""
        entry = self._entry(key, size, False)
        return entry and entry[0]

    def load_tensors(self, key, *, size=None):
        """``(tensors, meta)`` read through one descriptor, or ``None`` for an absent or other entry."""
        import torch  # noqa: F401 -- safetensors.torch imports torch at runtime.
        from safetensors.torch import load

        entry = self._entry(key, size, True)
        if entry is None:
            return None
        _, meta, data = entry
        return load(data), json.loads(meta["meta"]) if "meta" in meta else None
