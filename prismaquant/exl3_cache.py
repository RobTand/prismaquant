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


def _safetensors_metadata(read, size):
    """The ``__metadata__`` of a safetensors file of ``size`` bytes whose tensors end at its last byte."""
    try:
        length = int.from_bytes(read(0, 8), "little") if size >= 8 else 0
        if not 0 < length <= MAX_SAFETENSORS_HEADER_BYTES or 8 + length > size:
            raise ValueError("header length")
        header = json.loads(read(8, length))
        meta = header.pop("__metadata__")
        end = max((t["data_offsets"][1] for t in header.values()), default=0)
        if type(end) is not int or 8 + length + end != size or meta["schema"] != SCHEMA or type(meta["key"]) is not str:
            raise ValueError("size, schema or key")
        return meta
    except (KeyError, TypeError, ValueError, AttributeError) as error:
        raise ValueError(f"corrupt EXL3 cache entry: {error}") from error


class Exl3Cache:
    def __init__(self, pool):
        self.pool = os.path.realpath(pool)  # The pool may sit behind a symlink. Nothing below it may.

    @staticmethod
    def metadata(key, meta=None):
        return dict(schema=SCHEMA, key=key.text()) | ({} if meta is None else {"meta": codec.text(meta)})

    def put_tensors(self, key, tensors, meta=None):
        import numpy  # noqa: F401 -- safetensors.torch.save converts each tensor through numpy.
        from safetensors.torch import save
        return self.put_bytes(key, save(tensors, metadata=self.metadata(key, meta)))

    def put_bytes(self, key, payload):
        """Publish a whole safetensors file bound to ``key`` and return its pin record.

        An entry with the same key is kept. Another entry at the path refuses."""
        from pathlib import Path
        from .cost_stage_checkpoint import publish_new_bytes

        if _safetensors_metadata(lambda offset, size: payload[offset:offset + size], len(payload))["key"] != key.text():
            raise ValueError("payload metadata does not bind this cache key")
        if publish_new_bytes(Path(self.pool, key.path), payload, nofollow=True):
            return dict(path=key.path, size=len(payload))
        pin = self.get(key)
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
            meta = _safetensors_metadata(lambda offset, n: _cache_entry_bytes(fd, offset, n), info.st_size)
            if meta["key"] != key.text():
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
        from safetensors.torch import load

        entry = self._entry(key, size, True)
        if entry is None:
            return None
        _, meta, data = entry
        return load(data), json.loads(meta["meta"]) if "meta" in meta else None
