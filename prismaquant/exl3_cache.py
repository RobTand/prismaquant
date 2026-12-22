"""Publish encoded EXL3 entries and decode them through the same read-only pools as Stage 1.

Writers reserve space on the fastest available tier. Equal bandwidth tiers share keys by path.
The I/O engine streams each entry to a temporary file. A hard link publishes the complete file.
Writers in one process share reservations and serialize publication for each relative path.
"""
from collections import deque
from contextlib import suppress
import errno
from itertools import chain, groupby
import json
import math
import mmap
import os
import queue
import threading
import weakref
import zlib

from .digests import DIRECT_ASCII_STRICT as codec
from .exl3_backend import validate_exl3_decoder
from .exl3_pool import SCHEMA, CacheKey, Exl3Reader, _safetensors_metadata, decode_linear_tensors  # noqa: F401
from .exl3_spec import TORCH_TO_WIRE_DTYPE

_SLAB = 8 << 20
# safetensors orders EXL3 tensors by descending dtype enum, then name.
_ORDER = ("I32", "BF16", "F16", "I16")


class _PoolBudget:
    def __init__(self):
        self.lock = threading.Lock()
        self.used: int | None = None
        self.held: int = 0


class _PathLock:
    def __init__(self):
        self.lock = threading.Lock()


_POOL_BUDGETS: weakref.WeakValueDictionary[str, _PoolBudget] = weakref.WeakValueDictionary()
_POOL_BUDGETS_LOCK = threading.Lock()
_PUBLISH_LOCKS: weakref.WeakValueDictionary[str, _PathLock] = weakref.WeakValueDictionary()
_PUBLISH_LOCKS_LOCK = threading.Lock()


def _budget_for(where):
    with _POOL_BUDGETS_LOCK:
        return _POOL_BUDGETS.setdefault(where, _PoolBudget())


def _publish_lock_for(rel_path):
    with _PUBLISH_LOCKS_LOCK:
        return _PUBLISH_LOCKS.setdefault(rel_path, _PathLock())


def _stream_header(tensors, metadata):
    """Frame the tensors in the same order as safetensors.torch.save."""
    rows = sorted(((n, TORCH_TO_WIRE_DTYPE[str(t.dtype)], t) for n, t in tensors.items()),
                  key=lambda r: (_ORDER.index(r[1]), r[0]))
    body, offset = dict(__metadata__=metadata), 0
    for name, dtype, t in rows:
        nbytes = t.numel() * t.element_size()
        body[name] = dict(dtype=dtype, shape=list(t.shape), data_offsets=[offset, offset + nbytes])
        offset += nbytes
    raw = json.dumps(body, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    return len(raw).to_bytes(8, "little") + raw, offset, [t for _, _, t in rows]


def _chunks(tensor):
    """Expose at most one slab per view. Copy device data to the host in slabs."""
    import numpy as np
    import torch
    flat = tensor.detach().contiguous().reshape(-1).view(torch.uint8)
    for i in range(0, flat.numel(), _SLAB):
        part = flat[i:i + _SLAB]
        yield memoryview(np.asarray(part.cpu()))


class _Sink:
    """Write aligned slabs. Pad the last block for direct I/O and truncate it to the exact length."""

    def __init__(self, fd, direct, block=4096):
        self.fd, self.direct, self.block, self.slab, self.fill, self.offset = fd, direct, block, mmap.mmap(-1, _SLAB), 0, 0

    def _flush(self, n):
        with memoryview(self.slab) as view:
            try:
                done = 0
                while done < n:
                    with view[done:n] as chunk:
                        written = os.pwrite(self.fd, chunk, self.offset + done)
                    if written <= 0:
                        raise OSError(errno.EIO, "short write")
                    done += written
                return
            except OSError as error:
                if not self.direct or error.errno != errno.EINVAL:
                    raise
        import fcntl
        fcntl.fcntl(self.fd, fcntl.F_SETFL, fcntl.fcntl(self.fd, fcntl.F_GETFL) & ~os.O_DIRECT)
        self.direct = False
        self._flush(n)

    def write(self, data):
        while data:
            n = min(len(data), _SLAB - self.fill)
            self.slab[self.fill:self.fill + n], data = data[:n], data[n:]
            self.fill += n
            if self.fill == _SLAB:
                self._flush(_SLAB)
                self.offset, self.fill = self.offset + _SLAB, 0

    def close(self):
        total, pad = self.offset + self.fill, -self.fill % self.block if self.direct else 0
        self.slab[self.fill:self.fill + pad] = bytes(pad)
        self._flush(self.fill + pad)
        if pad:  # also when the padded tail fell back to buffered I/O
            os.ftruncate(self.fd, total)
        os.fsync(self.fd)
        if not self.direct and hasattr(os, "posix_fadvise"):  # on unified memory the page cache is a second copy
            os.posix_fadvise(self.fd, 0, 0, os.POSIX_FADV_DONTNEED)
        self.slab.close()
        return total


def _publish_stream(dir_fd, name, chunks, size):
    """Sync exactly ``size`` bytes before publication. Return True only if this call created the link."""
    from .io_engine import ENGINE

    stage = f".{name}.{os.urandom(8).hex()}.tmp"  # unique across the hosts that share a pool
    flags, direct = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, getattr(os, "O_DIRECT", 0)
    try:
        fd = os.open(stage, flags | direct, 0o644, dir_fd=dir_fd)
    except OSError as error:  # tmpfs and some network file systems refuse O_DIRECT
        if not direct or error.errno != errno.EINVAL:
            raise
        fd, direct = os.open(stage, flags, 0o644, dir_fd=dir_fd), 0
    sink = None

    def drain():
        while (chunk := pending.get()) is not None:
            try:
                if not failed:
                    sink.write(chunk)
            except BaseException as error:  # the producer raises it
                failed.append(error)

    try:
        pending, failed = queue.Queue(maxsize=1), []
        sink = _Sink(fd, direct)
        writer = ENGINE.submit(drain)
        try:
            for chunk in chunks:
                if failed:
                    break
                pending.put(chunk)
        finally:
            pending.put(None)
            writer.result()
        if failed:
            raise failed[0]
        if sink.close() != size:
            raise ValueError(f"EXL3 cache stream wrote another length than its header binds ({size} bytes)")
        try:
            os.link(stage, name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd, follow_symlinks=False)
        except FileExistsError:
            return False
        os.fsync(dir_fd)
        return True
    finally:
        if sink is not None and not sink.slab.closed:
            sink.slab.close()
        os.close(fd)
        with suppress(FileNotFoundError):
            os.unlink(stage, dir_fd=dir_fd)


def _pool_bytes(fd):
    """Count regular files under each unit. A concurrent drop can remove an entry during the scan."""
    total = 0
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
    with os.scandir(fd) as units:
        for unit in units:
            with suppress(FileNotFoundError):
                if not unit.is_dir(follow_symlinks=False):
                    continue
                unit_fd = os.open(unit.name, flags, dir_fd=fd)
                try:
                    with os.scandir(unit_fd) as files:
                        for f in files:
                            with suppress(FileNotFoundError):
                                if f.is_file(follow_symlinks=False):
                                    total += f.stat(follow_symlinks=False).st_size
                finally:
                    os.close(unit_fd)
    return total


class Exl3Cache(Exl3Reader):
    def __init__(self, tiers):
        super().__init__(tiers)
        self._budgets = [_budget_for(where) for where, _, _ in self.pools]

    @staticmethod
    def metadata(key, meta=None):
        return dict(schema=SCHEMA, key=key.text()) | ({} if meta is None else {"meta": codec.text(meta)})

    def put_encoded(self, key, encoded, meta=None):
        """Check the precision and the final descriptor before publication."""
        if key.precision != encoded.precision:
            raise ValueError(f"EXL3 cache key precision {key.precision!r} differs from the encode's {encoded.precision!r}")
        if getattr(encoded, "descriptor", None) is not None and key.descriptor != encoded.descriptor:
            raise ValueError("EXL3 cache key differs from the encoded descriptor")
        if getattr(encoded, "source_id", None) not in (None, key.source_id):
            raise ValueError(f"EXL3 cache key source_id {key.source_id!r} differs from {encoded.source_id!r}")
        return self.put_tensors(key, encoded.tensors, meta)

    def put_tensors(self, key, tensors, meta=None):
        header, size, ordered = _stream_header(tensors, self.metadata(key, meta))
        return self._put(key, header, size, lambda: (c for t in ordered for c in _chunks(t)))

    def put_bytes(self, key, payload):
        """Publish a whole safetensors file bound to ``key`` and return its pin record."""
        from .safetensors_header import MAX_HEADER_BYTES, safetensors_prefix_length

        length = 8 + safetensors_prefix_length(payload[:8], len(payload), max_bytes=MAX_HEADER_BYTES,
                                                short_error="truncated EXL3 cache header",
                                                range_error="truncated or invalid EXL3 cache header")
        return self._put(key, payload[:length], len(payload) - length, lambda: (memoryview(payload)[length:],))

    def _put(self, key, header, data_bytes, chunks):
        """Keep an existing entry with the same key, size and planes. Refuse any other key or other planes at this path."""
        size = len(header) + data_bytes
        if not _safetensors_metadata(lambda offset, n: header[offset:offset + n], size, key, key.path):
            raise ValueError("payload metadata does not bind this cache key")
        path_lock = _publish_lock_for(key.path)  # Keep the weak registry entry alive through both scans.
        with path_lock.lock:
            if pin := self._settle(key, size):
                self._require_planes(key, data_bytes, chunks())
                return pin
            return self._place(key, header, data_bytes, chunks)

    def _require_planes(self, key, data_bytes, chunks, own=None):
        """Refuse an entry of ``key`` in a pool other than ``own`` when its tensor bytes differ from ``chunks``."""
        import numpy as np

        held = [e for i in range(len(self.pools)) if i != own and (e := self._entry(i, key, None, True))]
        if not held:
            return
        planes = [np.asarray(data)[pin["size"] - max(h["data_offsets"][1] for h in header.values()):] for pin, _, header, data in held]
        done = 0
        for chunk in chunks:
            if not all(np.array_equal(p[done:done + len(chunk)], np.asarray(chunk)) for p in planes):
                break
            done += len(chunk)
        if done != data_bytes or any(len(p) != data_bytes for p in planes):
            raise ValueError(f"{key.path} holds other planes for the same EXL3 cache key")

    def _place(self, key, header, data_bytes, chunks):
        name, size = key.path.rpartition("/")[2], len(header) + data_bytes
        for i in self._placement(key):
            if self.pools[i][1] is None:
                os.makedirs(self.pools[i][0], exist_ok=True)  # Create only explicit paths.
            if not self._reserve(i, size):
                continue
            made = False
            try:
                pool_fd = self._pool_fd(i)
                if pool_fd is None:
                    continue
                try:
                    with suppress(FileExistsError):
                        os.mkdir(key.unit, 0o755, dir_fd=pool_fd)
                    unit_fd = os.open(key.unit, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=pool_fd)
                finally:
                    os.close(pool_fd)
                try:
                    made = _publish_stream(unit_fd, name, chain((header,), chunks()), size)
                finally:
                    os.close(unit_fd)
            finally:
                self._release(i, size, made)
            own = i if made else None
            try:  # Another process can publish this key between the first scan and this link.
                self._require_planes(key, data_bytes, chunks(), own)
            except ValueError:
                if made:
                    self._drop(i, key)
                raise
            pin = self._settle(key, size, own=own)
            if pin is None:
                raise FileNotFoundError(key.path)
            return pin
        raise OSError(errno.ENOSPC, f"no EXL3 cache pool admits {size} bytes for {key.path}")

    def _settle(self, key, size, own=None):
        """Check all pools before removing duplicates. On conflict undo only this writer's link."""
        winner, conflict_pool, duplicates = None, None, []
        for i, (where, _, _) in enumerate(self.pools):
            entry = self._entry(i, key, None, False)
            if entry is False:
                conflict_pool = where
            elif entry:
                if winner is None:
                    winner = entry[0]
                else:
                    duplicates.append(i)
        if conflict_pool is not None:
            if own is not None:
                self._drop(own, key)
            raise ValueError(f"{key.path} holds a different EXL3 cache entry on {conflict_pool}")
        if own is None and winner is not None and winner["size"] != size:
            raise ValueError(f"{key.path} is not a regular file of the pinned size")
        if own is not None and winner is None:
            raise FileNotFoundError(key.path)
        for dup in duplicates:
            self._drop(dup, key)
        return winner

    def _drop(self, i, key):
        budget = self._budgets[i]
        pool_fd = self._pool_fd(i)
        if pool_fd is not None:
            try:
                with budget.lock:
                    with suppress(FileNotFoundError):
                        os.unlink(key.path, dir_fd=pool_fd)
                    budget.used = None
            finally:
                os.close(pool_fd)

    def _placement(self, key):
        """Rotate equal bandwidth pools by path. Keep faster pools first."""
        path_hash = zlib.crc32(key.path.encode())
        for _, group in groupby(range(len(self.pools)), lambda i: getattr(self.pools[i][1], "bytes_per_second", math.inf)):
            indices = list(group)
            start = path_hash % len(indices)
            yield from indices[start:] + indices[:start]

    def _reserve(self, i, size):
        """Charge stored entries and all writes in flight in this process against the pool cap."""
        where, tier, _ = self.pools[i]
        budget = self._budgets[i]
        with budget.lock:
            try:
                if budget.used is None:
                    pool_fd = self._pool_fd(i)
                    if pool_fd is None:
                        return False
                    try:
                        budget.used = _pool_bytes(pool_fd)
                    finally:
                        os.close(pool_fd)
                new_held = budget.held + size
                if budget.used + new_held > getattr(tier, "max_bytes", math.inf):
                    return False
                if tier is not None and not tier.admits(new_held):
                    return False
            except OSError as error:
                if error.errno not in (errno.ENOENT, errno.ESTALE):
                    raise
                budget.used = None
                print(f"[exl3-cache] skips pool {where}: {error}", flush=True)
                return False
            budget.held = new_held
            return True

    def _release(self, i, size, made):
        budget = self._budgets[i]
        with budget.lock:
            budget.held -= size
            if made and budget.used is not None:
                budget.used += size

    def load_tensors(self, key, *, size=None, shape=None):
        entry = self.read_tensors(key, size=size, shape=shape)
        if entry is None:
            return None
        _, tensors, meta = entry
        return tensors, json.loads(meta["meta"]) if "meta" in meta else None

    def prefetch(self, keys, ahead=1):
        """Yield ``load_tensors(key)`` for each key in order, with the next ``ahead`` loads queued on the I/O engine."""
        from .io_engine import ENGINE

        if type(ahead) is not int or ahead < 0:
            raise ValueError("EXL3 prefetch depth must be a nonnegative integer")
        pending = deque()
        try:
            for key in keys:
                pending.append(ENGINE.submit(self.load_tensors, key))
                if len(pending) > ahead:
                    yield pending.popleft().result()
            while pending:
                yield pending.popleft().result()
        finally:
            for future in pending:
                future.cancel()

    def decode_linear(self, key, in_features, out_features, *, size=None, dtype=None, device=None, backend=None):
        descriptor = key.descriptor
        if backend is not None:
            validate_exl3_decoder(backend, descriptor)
        entry = self.load_tensors(key, size=size, shape=(out_features, in_features))
        if entry is None:
            raise FileNotFoundError(key.path)
        return decode_linear_tensors(entry[0], in_features, out_features, key.rate, dtype=dtype, device=device,
                                     backend=backend, exl3_version=key.exl3_version, descriptor=descriptor)
